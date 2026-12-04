# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Step time per parallelism config (playbook step 3).

Per layer and microbatch on one GPU, forward and backward separately:

- compute: from the model's cost plug-in (``ModelCosts``): per-layer
  forward / backward times measured at the config's shapes, the memory-bound
  work, and what remat and offload add;
- communication, from generic formulas over the parameter inventory and the
  cluster file:
    FSDP: each layer's dense parameters (TP-sharded ones at 1 / tp) gathered
      in the param dtype and reduce-scattered in the reduce dtype over the
      stage's ``stage_gpus / tp`` GPUs; each EP rank's experts over
      ``stage_gpus / ep``; every microbatch under ZeRO-3, once per step under
      ZeRO-1 (PP);
    EP: the MoE kernel's dispatch + combine, ``local tokens x top-k x dispatch
      width x 2 B`` one way per pass, at NVLink's peak (over the NICs for the
      part of the EP group outside the NVLink domain), minus the HBM time the
      fake-PG compute already spent moving them;
    TP (sequence parallel): an all-gather and a reduce-scatter of
      ``tokens x dim x 2 B`` around attention and around the feed-forward;
    CP and PP hop payloads: model hooks;
- overlap: a collective and the compute it hides behind slow each other down
  (``pipeline.overlap``): FSDP behind the neighbouring layer; TP with async TP
  linears behind the dense GEMMs (one of four collectives exposed); CP, and
  TP without async TP, exposed; EP inside the MoE kernel;
- PP: ``pipeline.simulate_pipeline`` over the virtual stages' times and hops;
  a hop slows the sender's and receiver's compute.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from torchtitan.experiments.training_playbook.latency.cluster import Cluster, Slowdown
from torchtitan.experiments.training_playbook.latency.pipeline import (
    overlap,
    simulate_pipeline,
)
from torchtitan.experiments.training_playbook.memory.params import ParamRecord

Remat = Literal["full", "attn", "dense", "none"]


@dataclass(frozen=True)
class LayerPolicy:
    """What one layer saves, recomputes and offloads (see StepConfig)."""

    remat: Remat
    dense_keep: float = 1.0
    offload: bool = False
    # Bytes per token the layer offloads (None: the cost model's default).
    offload_bpt: float | None = None


@dataclass(frozen=True)
class StepConfig:
    """One parallelism config and its remat / offload setting.

    Attributes:
        num_gpus: GPUs in the job.
        seq_len: Tokens per sequence.
        global_tokens: Tokens per optimizer step.
        pp: Pipeline stages; v: virtual stages per rank (interleaved if > 1).
        cp, tp, ep: Parallel degrees (EP carved from the stage's GPUs).
        transport: PP hop transport, a model-hook label (None: the model's
            default for the schedule).
        rows: Sequences per microbatch.
        expert_precision: Routed experts' GEMMs.
        prefetch: FSDP prefetches the next layer's all-gather in backward.
        remat: "full", "attn" (only attention replays), "dense" (only the
            dense linears replay: core attention saved) or "none".
        moe_keep: Share of MoE layers whose MoE kernel keeps its
            intermediates (the rest recompute them).
        dense_keep: Without full remat, the share of the dense layers'
            replay that saved activations avoid (1.0: every dense linear's
            input saved; e.g. saving only the feed-forward linears saves
            their share and replays the attention projections).
        offload: Activations offloaded to host memory (every layer but the
            last of each pipeline chunk, whose reload nothing could hide,
            unless ``offload_last``).
        offload_last: Offload the chunk's last layer too.
        offload_bpt: Bytes per token one layer offloads (None: the cost
            model's default for the attention projections + feed-forward).
        offload_prefetch: When reloads start: "layer" (TorchTitan: behind
            the next layer's backward in the same chunk, so the chunk's last
            layer cannot hide its reload) or "microbatch" (behind the other
            microbatches' compute; a PP schedule feature that does not exist
            yet).
        layer_policy: Per-layer remat / dense_keep / offload (num_layers
            entries); overrides remat, dense_keep, offload and offload_last.
        zero1: ZeRO-1 without PP (gather / reduce-scatter once per step).
        async_tp: TorchTitan's async TP linears.
        compute_scale: Multiplies every compute and memory-bound time.
        layer_split: Layers per virtual stage (pp * v entries), e.g. a split
            that balances expensive layers; None: as even as possible.
    """

    num_gpus: int
    seq_len: int
    global_tokens: int
    pp: int = 1
    v: int = 1
    cp: int = 1
    tp: int = 1
    ep: int = 1
    transport: str | None = None
    rows: int = 1
    expert_precision: str = "mxfp8"
    prefetch: bool = True
    remat: Remat = "full"
    moe_keep: float = 0.0
    dense_keep: float = 1.0
    offload: bool = False
    offload_last: bool = False
    offload_bpt: float | None = None
    offload_prefetch: Literal["layer", "microbatch"] = "layer"
    layer_policy: tuple[LayerPolicy, ...] | None = None
    zero1: bool = False
    async_tp: bool = False
    compute_scale: float = 1.0
    layer_split: tuple[int, ...] | None = None
    # derived
    stage_gpus: int = field(init=False)
    dp: int = field(init=False)
    gemm_tokens: int = field(init=False)
    local_tokens: int = field(init=False)
    num_microbatches: int = field(init=False)

    def __post_init__(self):
        if self.num_gpus % self.pp or (self.num_gpus // self.pp) % (self.cp * self.tp):
            raise ValueError(f"invalid mesh: {self}")
        if (self.num_gpus // self.pp) % self.ep:
            raise ValueError(f"ep {self.ep} does not divide the stage")
        if self.seq_len % (self.cp * self.tp):
            raise ValueError("cp * tp must divide seq_len")
        stage = self.num_gpus // self.pp
        dp = stage // (self.cp * self.tp)
        set_ = object.__setattr__
        set_(self, "stage_gpus", stage)
        set_(self, "dp", dp)
        set_(
            self, "gemm_tokens", self.rows * self.seq_len // self.cp
        )  # after SP gather
        set_(self, "local_tokens", self.rows * self.seq_len // (self.cp * self.tp))
        set_(
            self,
            "num_microbatches",
            int(self.global_tokens // (self.rows * self.seq_len) // dp),
        )
        set_(self, "async_tp", self.async_tp and self.tp > 1)
        if self.num_microbatches < 1:
            raise ValueError(f"fewer than one microbatch per pipeline: {self}")
        if self.layer_split is not None and len(self.layer_split) != self.pp * self.v:
            raise ValueError(f"layer_split needs pp * v = {self.pp * self.v} entries")
        if self.remat not in ("full", "attn", "dense", "none"):
            raise ValueError(f"unknown remat {self.remat!r}")
        if self.offload_prefetch not in ("layer", "microbatch"):
            raise ValueError(f"unknown offload_prefetch {self.offload_prefetch!r}")


def virtual_stages(
    num_layers: int, pp: int, v: int, sizes: Sequence[int] | None = None
) -> list[list[int]]:
    """``pp * v`` virtual stages of ``sizes`` layers (default: the first
    ``num_layers % (pp v)`` one layer longer); rank r runs virtual stages r,
    r + pp, ..."""
    if sizes is None:
        base, extra = divmod(num_layers, pp * v)
        sizes = [base + (1 if i < extra else 0) for i in range(pp * v)]
    elif sum(sizes) != num_layers:
        raise ValueError(f"layer split {sizes} does not sum to {num_layers}")
    starts = [sum(sizes[:i]) for i in range(pp * v)]
    return [list(range(s, s + n)) for s, n in zip(starts, sizes)]


class ModelCosts(Protocol):
    """What the latency model needs from a model (see examples/kimi_k3)."""

    num_layers: int
    dim: int  # hidden size (TP's gathered activations)
    ep_bytes_per_token: float  # top-k x dispatch width x bf16 bytes, one way
    # the forward dispatch moves MXFP8 (1 + 1 / 32 bytes per element) when the
    # experts run in MXFP8; combine and the backward stay bf16
    ep_fp8_dispatch: bool
    default_transport: dict[int, str]  # v == 1 / v > 1 -> transport label

    def layer_compute(self, c: StepConfig, i: int) -> dict[str, float]:
        """Seconds for one microbatch of layer i on one GPU. Keys: fwd, bwd
        (remat replay included), dense_fwd, dense_bwd (the TP GEMMs' window),
        recompute, offload."""
        ...

    def offload_bytes(self, c: StepConfig, i: int) -> float:
        """Bytes layer i moves to host memory (and back) per microbatch when
        offloaded."""
        ...

    def memory_bound(self, c: StepConfig) -> tuple[float, float, float]:
        """(memory-bound seconds per layer per microbatch, seconds once per
        step (ZeRO-1's weight copies), the share that prepares weights)."""
        ...

    def cp_comm(self, c: StepConfig, i: int, cluster: Cluster) -> float:
        """Seconds of CP communication of layer i per pass."""
        ...

    def hop_bytes(self, c: StepConfig, vstages: list[list[int]], q: int) -> float:
        """Bytes of the PP hop into virtual stage q."""
        ...

    def stage_extras(self, c: StepConfig, layers: Sequence[int]) -> dict[str, float]:
        """Per microbatch: compute / memory seconds of what runs outside the
        decoder layers on this stage (embedding, LM head)."""
        ...

    def optimizer_seconds(self, c: StepConfig) -> float:
        ...


_PARTS = (
    "compute", "memory", "exposed_fsdp", "exposed_ep", "exposed_tp", "exposed_cp",
    "exposed_offload",
    "penalty_fsdp", "penalty_fsdp_comm", "penalty_tpcp", "recompute", "offload",
)  # fmt: skip


class StepModel:
    """Step time of a config from a model's costs, its parameters and a cluster.

    Args:
        costs: The model's cost plug-in.
        params: The parameter inventory (FSDP bytes per layer).
        cluster: The cluster file.
        param_bytes: Bytes per element FSDP gathers (param dtype).
        reduce_bytes: Bytes per element FSDP reduce-scatters.
        chunk_overhead_s: Exposed seconds per microbatch per pipeline chunk
            (forward + backward) that the event simulation does not see:
            the PP send / receive kernels' launches and waits, measured on
            real runs (the cluster file's ``pp_chunk_overhead_s``). 0 keeps
            the ideal simulation (the post's model).
    """

    def __init__(
        self,
        costs: ModelCosts,
        params: Sequence[ParamRecord],
        cluster: Cluster,
        *,
        param_bytes: int = 2,
        reduce_bytes: int = 4,
        chunk_overhead_s: float = 0.0,
    ):
        self.costs, self.cluster = costs, cluster
        self.chunk_overhead_s = chunk_overhead_s
        self._layer_cfg_cache: dict = {}
        self.param_bytes, self.reduce_bytes = param_bytes, reduce_bytes
        L = costs.num_layers
        self._dense_sharded = [0] * L  # TP-sharded dense elements per layer
        self._dense_whole = [0] * L
        self._experts = [0] * L
        for p in params:
            if 0 <= p.unit < L:
                if p.is_expert:
                    self._experts[p.unit] += p.numel
                elif p.tp_dim is None:
                    self._dense_whole[p.unit] += p.numel
                else:
                    self._dense_sharded[p.unit] += p.numel

    # ------------------------------------------------------------ communication
    def layer_comm(self, c: StepConfig, i: int) -> dict[str, float]:
        """Seconds of each collective of layer i for one microbatch."""
        cl = self.cluster
        n_dense = c.stage_gpus // c.tp
        edp = c.stage_gpus // c.ep
        spans = c.stage_gpus > cl.nvlink_domain
        link = "ib_ring" if spans else "nvlink"
        domains = max(1, c.stage_gpus // cl.nvlink_domain)
        nd = self._dense_sharded[i] / c.tp + self._dense_whole[i]
        ag = cl.collective_time(
            "allgather", self.param_bytes * nd, n_dense, link, domains=domains
        )
        rs = cl.collective_time(
            "reducescatter", self.reduce_bytes * nd, n_dense, link, domains=domains
        )
        ag_e = rs_e = 0.0
        if self._experts[i] and edp > 1:
            shard = self._experts[i] / c.ep
            ag_e = cl.collective_time(
                "allgather", self.param_bytes * shard, edp, link, domains=domains
            )
            rs_e = cl.collective_time(
                "reducescatter", self.reduce_bytes * shard, edp, link, domains=domains
            )
            ag += ag_e
            rs += rs_e
        ep = 0.0
        if self._experts[i]:
            # The MoE kernel moves dispatch / combine with its own loads and
            # stores; the fake-PG compute moved the same bytes in local HBM.
            one_way = c.local_tokens * self.costs.ep_bytes_per_token
            nv = one_way * (min(c.ep, cl.nvlink_domain) - 1) / c.ep
            ib = one_way * max(0, c.ep - cl.nvlink_domain) / c.ep
            per_dir = (
                nv / cl.nvlink_bw
                + ib / (cl.nic_bw * cl.ib_p2p_eff)
                - (nv + ib) / cl.hbm_bw
            )
            # dispatch + combine in the forward, the MoE recompute and the
            # backward, relative to bf16
            disp = (
                (1 + 1 / 32) / 2
                if self.costs.ep_fp8_dispatch and c.expert_precision == "mxfp8"
                else 1.0
            )
            ep = per_dir * ((disp + 1) * (2 - c.moe_keep) + 2)
        tp = 0.0
        if c.tp > 1:
            x = c.gemm_tokens * self.costs.dim * 2
            tp = 2 * (
                cl.collective_time("allgather", x, c.tp, "nvlink")
                + cl.collective_time("reducescatter", x, c.tp, "nvlink")
            )
        cp = self.costs.cp_comm(c, i, cl) if c.cp > 1 else 0.0
        return {"fsdp_ag": ag, "fsdp_rs": rs, "fsdp_ag_experts": ag_e,
                "fsdp_rs_experts": rs_e, "ep": ep, "tp": tp, "cp": cp}  # fmt: skip

    def layer_configs(self, c: StepConfig, layers: Sequence[int]) -> list[StepConfig]:
        """Each layer's config with its own remat / dense_keep / offload (the
        layers of one pipeline chunk, or the whole model without PP)."""
        out, cache = [], self._layer_cfg_cache
        for j, i in enumerate(layers):
            if c.layer_policy is not None:
                pol = c.layer_policy[i]
            else:
                last = j == len(layers) - 1 and not c.offload_last
                pol = LayerPolicy(c.remat, c.dense_keep, c.offload and not last)
            key = (c, pol)
            if key not in cache:
                if len(cache) > 4096:
                    cache.clear()
                cache[key] = _replace(c, remat=pol.remat, dense_keep=pol.dense_keep,
                                      offload=pol.offload, offload_last=True,
                                      offload_bpt=pol.offload_bpt,
                                      layer_policy=None)  # fmt: skip
            out.append(cache[key])
        return out

    # ------------------------------------------------------------ one stage
    def stage_period(self, c: StepConfig, layers: Sequence[int]) -> dict[str, float]:
        """Per microbatch on one GPU of the stage (the whole model without
        PP): seconds by part."""
        cl = self.cluster
        mem_per, _, _ = self.costs.memory_bound(c)
        out = dict.fromkeys(_PARTS, 0.0)
        cfgs = self.layer_configs(c, layers)
        lcs = [self.costs.layer_compute(ci, i) for ci, i in zip(cfgs, layers)]
        spans = c.stage_gpus > cl.nvlink_domain
        for j, i in enumerate(layers):
            lc, ci = lcs[j], cfgs[j]
            cm = self.layer_comm(ci, i)
            if ci.offload:
                # the copy out hides behind the next layer's forward (the
                # chunk's last layer: behind whatever the rank runs next);
                # the reload behind the next layer's backward
                t = self.costs.offload_bytes(ci, i) / cl.host_link_bw
                last = j == len(layers) - 1
                fwd_win = float("inf") if last else lcs[j + 1]["fwd"]
                bwd_win = (
                    lcs[j + 1]["bwd"]
                    if not last
                    else (float("inf") if c.offload_prefetch == "microbatch" else 0.0)
                )
                out["exposed_offload"] += max(0.0, t - fwd_win) + max(0.0, t - bwd_win)
            out["compute"] += lc["fwd"] + lc["bwd"] - lc["recompute"] - lc["offload"]
            out["recompute"] += lc["recompute"]
            out["offload"] += lc["offload"]
            out["memory"] += mem_per
            if c.pp == 1 and not c.zero1:  # ZeRO-3: every microbatch

                def mix(total, experts):
                    # the expert part runs on one NIC (its own slowdowns);
                    # weight both by their share of the time
                    if not spans:
                        return cl.overlap_nvlink
                    if total <= 0:
                        return cl.overlap_ib
                    f = experts / total
                    return Slowdown(
                        cl.overlap_ib.compute * (1 - f)
                        + cl.overlap_one_nic.compute * f,
                        cl.overlap_ib.comm * (1 - f) + cl.overlap_one_nic.comm * f,
                    )

                e1, p1, q1 = overlap(
                    cm["fsdp_ag"],
                    lc["fwd"] + mem_per / 4,
                    mix(cm["fsdp_ag"], cm["fsdp_ag_experts"]),
                )
                if c.prefetch:
                    bwd_c = cm["fsdp_ag"] + cm["fsdp_rs"]
                    e2, p2, q2 = overlap(
                        bwd_c,
                        lc["bwd"] + 3 * mem_per / 4,
                        mix(bwd_c, cm["fsdp_ag_experts"] + cm["fsdp_rs_experts"]),
                    )
                else:
                    # backward, reduce-scatter and all-gather run in sequence
                    e2, p2, q2 = cm["fsdp_ag"] + cm["fsdp_rs"], 0.0, 0.0
                out["exposed_fsdp"] += e1 + e2
                out["penalty_fsdp"] += p1 + p2
                out["penalty_fsdp_comm"] += q1 + q2
            out["exposed_ep"] += cm["ep"]
            # TP's collectives sit in the dense layers (replayed under full
            # remat), CP's around attention (replayed whenever attention is)
            n_tp = 3 if ci.remat in ("full", "dense") else 2
            n_cp = 2 if ci.remat in ("none", "dense") else 3
            if c.async_tp:
                # four equal collectives per pass; async TP overlaps three with
                # their GEMMs, the gather before attention stays exposed
                q = cm["tp"] / 4
                e, p, x = overlap(
                    n_tp * 3 * q + q,
                    lc["dense_fwd"] + lc["dense_bwd"],
                    cl.overlap_nvlink,
                )
                # the attention input's gather is recomputed instead of kept,
                # unless full remat replays the layer anyway
                regather = q if ci.remat not in ("full", "dense") else 0.0
                out["exposed_tp"] += n_tp * q + regather + e
                out["penalty_tpcp"] += p + x
            else:
                out["exposed_tp"] += n_tp * cm["tp"]
            out["exposed_cp"] += n_cp * cm["cp"]
        for k, x in self.costs.stage_extras(c, layers).items():
            out[k] += x
        return out

    # ------------------------------------------------------------ step
    def step(self, c: StepConfig) -> dict:
        """Forward + backward (or the pipeline), then the optimizer step."""
        res = self._fwd_bwd(c)
        opt = self.costs.optimizer_seconds(c)
        res["detail"]["optimizer"] = opt
        res["split"]["optimizer"] = opt
        res["step"] += opt
        return res

    def _fsdp_once(self, c: StepConfig, layers: Sequence[int]) -> float:
        return sum(
            self.layer_comm(c, i)["fsdp_ag"] + self.layer_comm(c, i)["fsdp_rs"]
            for i in layers
        )

    def _fwd_bwd(self, c: StepConfig) -> dict:
        L, M = self.costs.num_layers, c.num_microbatches
        res = {"M": M}
        _, once_mem, wfrac = self.costs.memory_bound(c)
        if c.pp == 1:
            per = self.stage_period(c, list(range(L)))
            pa = {k: x * M for k, x in per.items()}
            res["step"] = sum(pa.values())
            z1 = once = 0.0
            if (
                c.zero1
            ):  # gather before the first forward, reduce-scatter after the last backward
                once = once_mem
                z1 = self._fsdp_once(c, range(L))
                res["step"] += z1 + once
            res["detail"] = dict(
                pa,
                pp_overhead=0.0,
                memory=pa["memory"] * (1 - wfrac),
                weight_prep=pa["memory"] * wfrac + once,
                penalty_hop=0.0,
                bubble=0.0,
                hops=0.0,
                zero1=z1,
            )
            res["split"] = _split(res["detail"])
            return res

        cl = self.cluster
        P, v = c.pp, c.v
        Q = P * v
        vst = virtual_stages(L, P, v, c.layer_split)
        if c.transport is None:
            c = _replace(c, transport=self.costs.default_transport[min(v, 2)])
        hop_pen = 1 - 1 / cl.overlap_pp_hop.compute
        hop = [
            cl.collective_time("sendrecv", self.costs.hop_bytes(c, vst, q + 1), 2, "ib")
            for q in range(Q - 1)
        ]
        vstage = []  # per virtual stage: [seconds per microbatch, forward share, parts]
        for q in range(Q):
            per = self.stage_period(c, vst[q])
            per["pp_overhead"] = self.chunk_overhead_s
            lcs = [self.costs.layer_compute(ci, i)
                   for ci, i in zip(self.layer_configs(c, vst[q]), vst[q])]  # fmt: skip
            fwd = sum(x["fwd"] for x in lcs)
            share = fwd / max(fwd + sum(x["bwd"] for x in lcs), 1e-12)
            vstage.append([sum(per.values()), share, per])
        ranks = []
        for r in range(P):
            qs = list(range(r, Q, P))
            t = sum(vstage[q][0] for q in qs)
            parts: dict[str, float] = {}
            for q in qs:
                for k, x in vstage[q][2].items():
                    parts[k] = parts.get(k, 0.0) + x
            # a hop slows whatever the rank computes meanwhile; per chunk the
            # rank takes part in four hops (forward and backward, in and out)
            hops_r = sum(
                (hop[q - 1] if q > 0 else 0.0) + (hop[q] if q < Q - 1 else 0.0)
                for q in qs
            )
            pen = 2 * hops_r * hop_pen
            for q in qs:
                vstage[q][0] *= 1 + pen / max(t, 1e-12)
            ranks.append(
                {"rank": r, "period": t + pen, "hop_penalty": pen, "parts": parts}
            )
        worst = max(ranks, key=lambda p: p["period"])
        fwd_t = [x[0] * x[1] for x in vstage]
        bwd_t = [x[0] * (1 - x[1]) for x in vstage]
        t_hops = simulate_pipeline(P, v, M, fwd_t, bwd_t, hop)
        t_none = simulate_pipeline(P, v, M, fwd_t, bwd_t, [0.0] * (Q - 1))
        stage0 = [i for q in range(0, Q, P) for i in vst[q]]
        z1 = self._fsdp_once(c, stage0)
        res["period"] = worst
        res["step"] = t_hops + z1 + once_mem
        wp = worst["parts"]
        res["detail"] = {k: M * x for k, x in wp.items()}
        res["detail"].update(
            memory=M * wp["memory"] * (1 - wfrac),
            weight_prep=M * wp["memory"] * wfrac + once_mem,
            penalty_hop=M * worst["hop_penalty"],
            bubble=max(0.0, t_none - M * worst["period"]),
            hops=t_hops - t_none,
            zero1=z1,
        )
        res["split"] = _split(res["detail"])
        return res


def _replace(c: StepConfig, **kw) -> StepConfig:
    fields = {k: getattr(c, k) for k in StepConfig.__dataclass_fields__
              if StepConfig.__dataclass_fields__[k].init}  # fmt: skip
    return StepConfig(**{**fields, **kw})


def _split(d: dict) -> dict:
    """The detail summed into the ranking's columns."""
    return {
        "compute": d["compute"]
        + d["memory"]
        + d["weight_prep"]
        + d["recompute"]
        + d["offload"],
        "exposed": d["exposed_fsdp"]
        + d["exposed_ep"]
        + d["exposed_tp"]
        + d["exposed_cp"]
        + d["exposed_offload"],
        "penalty": d["penalty_fsdp"]
        + d["penalty_fsdp_comm"]
        + d["penalty_hop"]
        + d["penalty_tpcp"],
        "pipeline": d["bubble"] + d["hops"] + d["zero1"] + d["pp_overhead"],
    }
