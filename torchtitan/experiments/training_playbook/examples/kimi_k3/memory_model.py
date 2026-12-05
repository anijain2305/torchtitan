# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Per-layer, per-PP-rank memory model for Kimi K3 on GB300, calibrated on the
512-GB300 climb.

Peak PyTorch-managed memory on PP rank r:

    weights(r)                               weight_footprint over r's units
  + sum over r's live chunk-microbatches     simulated Interleaved 1F1B order
        sum over the chunk's layers          each layer's kept regions
            kept bytes per token x local tokens
  + Dist-MoE saved state (live layer-microbatches, unless offloaded)
  + Dist-MoE fixed buffers                   scale with local tokens
  + backward working set                     one layer's full stash
  + logits / loss                            last rank only
  + slack

Device memory in use = that peak + non-PyTorch memory (``non_pytorch_bytes``:
CUDA context + NCCL buffers).

Region sizes (bytes per token per layer, bf16) come from the playbook's
activation inventory at 8K (``memory.activations``; linear in tokens, checked
against the 32K inventory). The few coefficients the inventory cannot give
(Dist-MoE terms, working set, slack) are fit on the climb's measured peaks
(``calibrate_memory.py``).
"""

import functools
from collections import Counter
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Literal

from torchtitan.experiments.training_playbook.examples.kimi_k3.check_weights import (
    kimi_k3_inventory,
)
from torchtitan.experiments.training_playbook.memory.params import DTYPE_BYTES
from torchtitan.experiments.training_playbook.memory.weights import (
    Dtypes,
    MeshShape,
    weight_footprint,
)

GIB = 2**30
NUM_LAYERS = 93
# Layer types: layer 0 is KDA with a dense FFN; every 4th layer from 3 is MLA.
MLA_LAYERS = frozenset(range(3, NUM_LAYERS, 4))
DTYPES = Dtypes(master=DTYPE_BYTES["float32"], reduce=DTYPE_BYTES["float32"])

# Saved bytes per token per layer-microbatch of each region a policy can keep,
# measured in the climb (doc lines in brackets):
# - "core": the attention kernel's saved state. KDA ~2,325 MiB per layer at 8K
#   tokens (1888; ~21 GB at 64K tokens, 996). MLA with Ulysses CP: FA4 kernel
#   region 195 MiB + all-to-all in/out 672 + 192 MiB at 8K tokens (1888-1890;
#   4.3-4.7 GiB per layer at 32K tokens, 1153, 1159). MLA without CP (cuDNN SDPA):
#   the activation inventory's 148.9 KB.
# - "proj": `attention.*.linear` saves. KDA ~2.15 GiB, MLA ~2.0 GiB per layer at
#   16K tokens (16K PP1 offload, 2093-era table; summary line 433).
# - "ffn": `feed_forward.*.linear` saves (shared experts + latent projections +
#   router), 437 MiB per layer at 8K tokens (2018); layer 0's dense FFN from the
#   activation inventory (217 KB).
REGIONS_BPT = {
    "kda": {"core": 297_600, "proj": 141_000, "ffn": 55_900},
    "mla": {"core": 148_900, "core_ulysses": 135_500, "proj": 131_000, "ffn": 55_900},
    "l0": {"core": 297_600, "proj": 141_000, "ffn": 217_088},
}
# What every layer keeps under any selective policy: the block input and the
# attention residual partials (8K / 32K remat_policy_*_full inventories:
# 189.8 MB / 8192 tokens). Unlisted regions (norms, router, ...) recompute.
BLOCK_BPT = 23_175
# Logits for the loss, last rank only (vocab 163,840 x bf16, plus the loss's
# saved log-softmax; inventory "<loss>").
LOSS_BPT = 327_696

Where = Literal["gpu", "host", "recompute"]


@dataclass(frozen=True)
class LayerKeep:
    """Where one layer's saved regions live: kept on GPU, offloaded to host, or
    recomputed. The block input is always kept; the default is full remat.
    ``moe``: Dist-MoE's mandatory saved state (autograd-saved, so the offloader
    can move it; it can't be recomputed)."""

    core: Where = "recompute"
    proj: Where = "recompute"
    ffn: Where = "recompute"
    moe: Literal["gpu", "host"] = "gpu"


FULL = LayerKeep()


@dataclass(frozen=True)
class MemConfig:
    """One run's layout and policy, as the memory model needs it."""

    seq_len: int
    global_tokens: int
    pp: int = 1
    v: int = 1
    cp: int = 1
    tp: int = 1
    ep: int = 64
    rows: int = 1
    num_gpus: int = 512
    # Per layer (93 entries); None: every layer full remat.
    layers: tuple[LayerKeep, ...] | None = None
    # Chunk sizes in layers (pp * v entries); None: even split.
    layer_split: tuple[int, ...] | None = None
    # Offloaded regions of each chunk's last layer stay on GPU (its reload
    # can't be prefetched); False: they are offloaded too (the climb before
    # its "chunk-last blocks on GPU" fix).
    chunk_last_gpu: bool = False
    moe_path: Literal["dist_moe", "a2a"] = "dist_moe"
    # Dist-MoE routing-pointer tables sized by receive capacity (a pending fix),
    # as the post assumes (its Dist-MoE inputs are the latent token input
    # alone); False: sized for the topology worst case, as the climb ran.
    moe_capacity_ptrs: bool = True
    moe_scratch_factor: float = 1.0
    dense_mxfp8: bool = True
    cuda_graphs: bool = True
    # Ulysses CP for MLA (its all-to-all buffers are saved with core attention).
    ulysses: bool = True

    @property
    def stage_gpus(self) -> int:
        return self.num_gpus // self.pp

    @property
    def dp(self) -> int:
        return self.stage_gpus // (self.cp * self.tp)

    @property
    def num_microbatches(self) -> int:
        return self.global_tokens // (self.rows * self.seq_len) // self.dp

    @property
    def local_tokens(self) -> float:
        return self.rows * self.seq_len / (self.cp * self.tp)

    def keep(self, i: int) -> LayerKeep:
        return FULL if self.layers is None else self.layers[i]


@dataclass
class Coeffs:
    """Coefficients the inventory can't give. Defaults: least-squares fit on 79
    per-rank peaks of 23 real climb runs, 4K-1M (``calibrate_memory.py``; mean
    abs error 3.3 GiB, max 11.5; leaving one context out: 1.0-7.1 GiB mean abs
    for 4K-256K, but 1M needs the 1M runs, which alone pin ``work_layers``)."""

    # Dist-MoE saved state per MoE layer per token on GPU (the probe's routing
    # tables + latent input are 28.7 KB, doc line 444; the fit adds what the
    # default activation slot keeps).
    moe_state_bpt: float = 40_873.0
    # Dist-MoE fixed device buffers per local token (activation-slot minimum +
    # scratch).
    moe_buf_bpt: float = 241_503.0
    # Backward working set, in multiples of one layer's full stash (recompute
    # output + its gradients).
    work_layers: float = 2.19
    # Allocator slack and everything else, bytes (fit to 0).
    const: float = 0.0
    # Extra memory per byte of unsharded weights + gradients (gradient
    # reduction buffers and the like); what makes PP4 stages ~10 GiB heavier
    # than the weights alone.
    weights_working_mult: float = 0.223


# ---------------------------------------------------------------- PP schedule
def _ops(pp: int, v: int, nmb: int, rank: int):
    """PyTorch's Interleaved 1F1B order for one rank (private API: the
    schedule's own op list, without building stages)."""
    from torch.distributed.pipelining import schedules as S

    me = SimpleNamespace(n_local_stages=v, microbatches_per_round=pp,
                         pp_group_size=pp, _n_microbatches=nmb)  # fmt: skip
    return S.ScheduleInterleaved1F1B._calculate_single_rank_operations(me, rank)


@functools.cache
def live_sets(
    pp: int, v: int, nmb: int, rank: int
) -> tuple[tuple[tuple[int, int], ...], ...]:
    """Every distinct set of live chunk-microbatches rank ``rank`` passes
    through in the schedule, as ((virtual stage, count), ...) tuples (virtual
    stage index s = local index * pp + rank)."""
    if pp == 1:
        return (((0, 1),),)
    if v == 1:
        return (((rank, min(pp - rank, nmb)),),)
    from torch.distributed.pipelining.schedules import _ComputationType

    live: dict[tuple[int, int], None] = {}
    seen: dict[tuple[tuple[int, int], ...], None] = {}
    for a in _ops(pp, v, nmb, rank):
        if a is None:
            continue
        key = (a.stage_index, a.microbatch_index)
        if a.computation_type == _ComputationType.FORWARD:
            live[key] = None
        else:
            live.pop(key, None)
        seen[tuple(sorted(Counter(s for s, _ in live).items()))] = None
    # drop sets another set dominates (no more of any chunk), keep the rest
    sets = list(seen)
    dom = lambda a, b: a != b and all(dict(b).get(s, 0) >= n for s, n in a)
    return tuple(x for x in sets if not any(dom(x, y) for y in sets))


def live_at_peak(pp: int, v: int, nmb: int, rank: int, weights: tuple[float, ...]):
    """Chunk -> live microbatches at the moment rank ``rank`` holds the most
    bytes, ``weights[s]`` being chunk s's bytes per microbatch."""
    best = max(live_sets(pp, v, nmb, rank),
               key=lambda m: sum(n * weights[s] for s, n in m))  # fmt: skip
    return dict(best)


def chunks(c: MemConfig) -> list[list[int]]:
    """Layers of each virtual stage (pp * v of them)."""
    q = c.pp * c.v
    if c.layer_split is not None:
        sizes = list(c.layer_split)
        assert len(sizes) == q and sum(sizes) == NUM_LAYERS, sizes
    else:
        # TorchTitan's default split counts the embedding as one unit and the
        # final norm + LM head as two: (93 + 3) / q units per chunk (the climb's
        # 11/12/.../10 at 8 chunks, 23/24/24/22 at 4, 5/6/.../4 at 16).
        units = NUM_LAYERS + 3
        base, extra = divmod(units, q)
        sizes = [base + (1 if i < extra else 0) for i in range(q)]
        sizes[0] -= 1
        sizes[-1] -= 2
        if min(sizes) < 1:
            raise ValueError(f"{q} chunks leave a chunk without layers")
    out, start = [], 0
    for n in sizes:
        out.append(list(range(start, start + n)))
        start += n
    return out


# ---------------------------------------------------------------- per layer
def _kind(i: int) -> str:
    return "l0" if i == 0 else ("mla" if i in MLA_LAYERS else "kda")


def _region_sizes(c: MemConfig, i: int) -> dict[str, float]:
    r = dict(REGIONS_BPT[_kind(i)])
    if "core_ulysses" in r:
        core_u = r.pop("core_ulysses")
        if c.ulysses and c.cp > 1:
            r["core"] = core_u
    return r


def layer_bpt(c: MemConfig, i: int, *, last_in_chunk: bool) -> tuple[float, float]:
    """(GPU, host) bytes per token layer ``i`` keeps for one microbatch (MoE
    state excluded)."""
    keep = c.keep(i)
    gpu, host = float(BLOCK_BPT), 0.0
    for name, size in _region_sizes(c, i).items():
        where = getattr(keep, name)
        if where == "gpu" or (where == "host" and last_in_chunk and c.chunk_last_gpu):
            gpu += size
        elif where == "host":
            host += size
    return gpu, host


# Dist-MoE saves three int64 routing-pointer tables per MoE layer. Sized for the
# topology worst case they hold EP x local experts = 896 entries per token
# (doc line 2147: 3 x 224 MiB at 32K tokens); sized by receive capacity
# (a pending Dist-MoE fix), top_k x scratch factor entries.
_PTR_TABLES_WORST_BPT = 3 * 896 * 8
TOP_K = 16


def _moe_state_bpt(c: MemConfig, k: Coeffs) -> float:
    if not c.moe_capacity_ptrs:
        return k.moe_state_bpt
    return (
        k.moe_state_bpt - _PTR_TABLES_WORST_BPT + 3 * TOP_K * c.moe_scratch_factor * 8
    )


def chunk_bytes(c: MemConfig, layers: list[int], k: Coeffs) -> tuple[float, float]:
    """(GPU, host) bytes one microbatch of this chunk keeps."""
    t = c.local_tokens
    gpu = host = 0.0
    for j, i in enumerate(layers):
        last = j == len(layers) - 1
        g, h = layer_bpt(c, i, last_in_chunk=last)
        gpu += g * t
        host += h * t
        # Dist-MoE saves its inputs through autograd and opts out of block
        # recompute; the all-to-all path's routed experts follow the layer's
        # remat (full remat in every a2a run of the climb).
        moe = 0 if i == 0 or c.moe_path != "dist_moe" else _moe_state_bpt(c, k) * t
        if c.keep(i).moe == "gpu":
            gpu += moe
        else:
            host += moe
    return gpu, host


# ---------------------------------------------------------------- weights
@functools.cache
def _params(dense_mxfp8: bool):
    params = kimi_k3_inventory()
    if not dense_mxfp8:
        return params
    # Dense MXFP8: FSDP keeps only the MXFP8 operands of the decoder's dense
    # linear weights (1 byte + a scale per 32), not their bf16 copy.
    return [replace(p, compute_bytes=1 + 1 / 32)
            if not p.is_expert and len(p.shape) == 2 and 0 <= p.unit < NUM_LAYERS
            else p for p in params]  # fmt: skip


def _units(c: MemConfig, rank: int) -> list[int]:
    ch = chunks(c)
    units = [u for s in range(rank, c.pp * c.v, c.pp) for u in ch[s]]
    if rank == 0:
        units.insert(0, -1)  # embedding
    if (c.pp * c.v - 1) % c.pp == rank:
        units.append(NUM_LAYERS)  # norm + LM head
    return units


@functools.cache
def weights(c: MemConfig, rank: int):
    mesh = MeshShape(c.num_gpus, pp=c.pp, tp=c.tp, cp=c.cp, ep=c.ep)
    units = None if c.pp == 1 else tuple(_units(c, rank))
    return weight_footprint(_params(c.dense_mxfp8), mesh, zero=1 if c.pp > 1 else 3,
                            dtypes=DTYPES, units=units)  # fmt: skip


# ---------------------------------------------------------------- the peak
def rank_peak(c: MemConfig, rank: int, k: Coeffs) -> dict[str, float]:
    """PyTorch-managed peak on PP rank ``rank``, by part (bytes), plus host
    bytes per GPU for offload."""
    ch = chunks(c)
    q = c.pp * c.v
    per = [chunk_bytes(c, ch[s], k) for s in range(q)]
    live = live_at_peak(c.pp, c.v, c.num_microbatches, rank,
                        tuple(round(g) for g, _ in per))  # fmt: skip
    act = sum(n * per[s][0] for s, n in live.items())
    host = sum(n * per[s][1] for s, n in live.items())
    t = c.local_tokens
    my_layers = [i for s in range(rank, q, c.pp) for i in ch[s]]
    biggest = max(sum(_region_sizes(c, i).values()) for i in my_layers)
    parts = {
        "weights": (w := weights(c, rank)).total,
        "weights_extra": k.weights_working_mult * w.working,
        "activations": act,
        "moe_buffers": k.moe_buf_bpt * t if c.moe_path == "dist_moe" else 0.0,
        "working": k.work_layers * biggest * t,
        "loss": LOSS_BPT * t if (q - 1) % c.pp == rank else 0.0,
        "const": k.const,
    }
    parts["total"] = sum(parts.values())
    parts["host"] = host
    parts["weights_working"] = w.working
    return parts


# ---------------------------------------------------------------- non-PyTorch
# Measured on one GB300 node (memory study, nccl_memory probes): CUDA context,
# ring/tree buffers per NCCL communicator, and P2P buffers per NVLink
# all-to-all peer (32 channels per NVLink peer on GB300).
# CUDA context (0.68 GiB) + 8 communicators' ring/tree buffers (1.0 GiB each:
# FSDP, EP, CP, PP, the optimizer's groups) measure 9.3 GB; rounded up to stay
# conservative.
CUDA_AND_NCCL_RINGS = 10e9
PER_NVLINK_A2A_PEER = 0.38 * GIB


# Dist-MoE's communication buffers live in symmetric memory (``symm_mem.empty``
# + ``rendezvous``, so EP peers write into them over NVLink), outside PyTorch's
# caching allocator. One set per rank, sized at init for the largest local
# microbatch: dispatch and combine, each [tokens, top_k, latent] bf16, plus an
# int16 routing table [tokens, top_k] (dist_moe ``_CommunicationBuffers``).
# 32K local tokens: 7.0 GiB, as the 64K TP2 fake-PG dry run found.
MOE_LATENT = 3584
MOE_TOP_K = 16


def dist_moe_symmetric_bytes(c: MemConfig) -> float:
    if c.moe_path != "dist_moe":
        return 0.0
    return c.local_tokens * MOE_TOP_K * (2 * MOE_LATENT * 2 + 2)


# What the climb's Dist-MoE runs hold outside PyTorch beyond CUDA context, NCCL
# and the symmetric buffers: ~29 GiB measured at 4K PP8 vs ~9 GiB of NCCL and
# ~1 GiB of symmetric buffers. Not attributed yet (the runs without Dist-MoE
# don't show it), so it is a fitted constant.
# TODO: attribute it with one real-PG run (NCCL allocation log + symm_mem dump).
DIST_MOE_UNATTRIBUTED = 17 * GIB


def non_pytorch_bytes(c: MemConfig) -> float:
    """CUDA context + NCCL buffers (ring/tree buffers per communicator, plus
    P2P buffers per NVLink peer of every NCCL all-to-all: EP on the a2a path,
    Ulysses CP) + Dist-MoE's symmetric buffers and the unattributed rest.
    1M D2 (a2a EP 64 + Ulysses CP 32): 44 GiB vs ~48 measured."""
    peers = 0
    if c.moe_path == "a2a":
        peers += c.ep - 1
    if c.ulysses and c.cp > 1:
        peers += c.cp - 1
    rest = DIST_MOE_UNATTRIBUTED if c.moe_path == "dist_moe" else 0.0
    return (CUDA_AND_NCCL_RINGS + PER_NVLINK_A2A_PEER * peers + dist_moe_symmetric_bytes(c) + rest)  # fmt: skip


USABLE_HBM = 276.6 * GIB  # per GB300, as the climb measured


def fits(c: MemConfig, k: Coeffs | None = None) -> tuple[bool, float]:
    """(fits, worst rank's device bytes) against the usable HBM."""
    k = k or Coeffs()
    worst = max(rank_peak(c, r, k)["total"] for r in range(c.pp))
    dev = worst + non_pytorch_bytes(c)
    return dev <= USABLE_HBM, dev
