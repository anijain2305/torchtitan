# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Per-layer, per-PP-rank remat / offload search for Kimi K3 (playbook step 2).

Each layer decides, per region, where its saved state lives:

    core attention, attention projections, FFN linears:  GPU | host | recompute
    Dist-MoE's saved state:                               GPU | host

Each PP rank (the whole model without PP) is searched on its own, against its
own budget (usable HBM - non-PyTorch memory - a margin for the memory model's
error, and a host budget):

1. Start with everything on GPU.
2. While the rank's peak is over budget, take the move with the least added
   time per byte of peak freed. A byte kept in a layer costs its chunk's live
   microbatches on that rank at the peak (``memory_model.live_at_peak``), so
   late chunks are cheap to keep and early ones expensive.
3. Buy back: while it still fits, undo the moves that save the most time per
   byte (this removes the overshoot of the last big moves).
4. Check the plan with the exact per-rank peak; if the peak moment moved,
   search that rank again with the new live counts.

Prices per microbatch (``KimiK3Costs``' calibrated terms): recomputing core
attention costs the attention forward + its per-token rest; recomputing the
projections or the FFN costs the dense replay times that region's share of
the layer's dense forward GEMMs (measured per GEMM). Offloading costs the
calibrated slowdown per byte plus the copy time not hidden behind the next
layer's forward (copy out) and backward (reload).

Offload rules: without PP the model's last layer is never offloaded (backward
needs it first). With PP, each chunk's last layer either stays on GPU
(``offload_prefetch="layer"``, TorchTitan's offloader) or is offloaded with its
reload overlapping other microbatches' compute (``"microbatch"``, a PP
schedule feature that does not exist yet).

    python -m torchtitan.experiments.training_playbook.examples.kimi_k3.layer_greedy
"""

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from torchtitan.experiments.training_playbook.examples.kimi_k3 import memory_model as M
from torchtitan.experiments.training_playbook.examples.kimi_k3.costs import (
    OFFLOAD_BYTES_PER_TOKEN,
)
from torchtitan.experiments.training_playbook.examples.kimi_k3.memory_model import (
    Coeffs,
    GIB,
    LayerKeep,
    MemConfig,
)
from torchtitan.experiments.training_playbook.latency.step import (
    LayerPolicy,
    StepConfig,
)

REGIONS = ("core", "proj", "ffn", "moe")
_BENCH = Path(__file__).resolve().parent / "bench"


@dataclass(frozen=True)
class GreedyConfig:
    # The memory model's largest error on the climb's peaks (11.5 GiB).
    hbm_margin: float = 10 * GIB
    # Offloaded bytes per GPU at the peak; the climb's host rule (a 4-GPU host's
    # 768 GiB less a 128 GiB baseline, per GPU). Dry-run host RSS sits above
    # the offloaded bytes (process baseline, pinned-block rounding).
    host_budget: float = 160 * GIB
    offload_prefetch: Literal["layer", "microbatch"] = "layer"


@dataclass
class Plan:
    mem: MemConfig  # with the per-layer policy
    layer_policy: tuple[LayerPolicy, ...]
    fits: bool
    ranks: list[dict]  # per PP rank: peak, budget, host, added time


# ---------------------------------------------------------------- prices
def _gemm_shares() -> dict[str, tuple[float, float]]:
    """(projections, FFN) shares of a layer's dense forward GEMM time, per
    layer type, from the measured per-GEMM times (8K rows, TP 1)."""
    d = json.loads((_BENCH / "shapes_GB300.json").read_text())["dense"]["data"][
        "m8192_tp1"
    ]
    ffn_names = {"shared_w13", "shared_w2", "router", "routed_down", "routed_up"}
    out = {}
    for scope in ("kda_layer", "mla_layer"):
        g = d[scope]["gemms"]
        tot = sum(x["fwd"] for x in g)
        ffn = sum(x["fwd"] for x in g if x["name"] in ffn_names)
        out[scope] = ((tot - ffn) / tot, ffn / tot)
    return out


class _Prices:
    """Per-layer, per-microbatch seconds of each choice for one layout."""

    def __init__(self, costs, sc: StepConfig, mem: MemConfig):
        full = replace(sc, remat="full", layer_policy=None, offload=False)
        lcs = [costs.layer_compute(full, i, raw=True) for i in range(M.NUM_LAYERS)]
        scale = sc.compute_scale
        shares = _gemm_shares()
        t = sc.local_tokens
        kda_dense = lcs[1]["dense_fwd"]
        self.rec = []
        for i, lc in enumerate(lcs):
            r_dense = costs.k_dense * lc["dense_fwd"]
            r_attn = lc["attn_fwd"] + costs.attn_rest_per_tok * t
            if i == 0:  # dense FFN: everything beyond a KDA layer's GEMMs
                proj = costs.k_dense * kda_dense * shares["kda_layer"][0]
                ffn = r_dense - proj
            else:
                ps, fs = shares["mla_layer" if i in M.MLA_LAYERS else "kda_layer"]
                proj, ffn = r_dense * ps, r_dense * fs
            self.rec.append({"core": r_attn * scale, "proj": proj * scale,
                             "ffn": ffn * scale, "moe": float("inf")})  # fmt: skip
        self.fwd = [lc["fwd"] * scale for lc in lcs]
        self.bwd = [lc["bwd"] * scale for lc in lcs]
        self.t = t
        self.link = costs.cluster.host_link_bw
        self.slow_per_byte = costs.offload_per_tok * scale / OFFLOAD_BYTES_PER_TOKEN

    def offload(
        self, i: int, nxt: int | None, host_bpt: float, *, hidden: bool
    ) -> float:
        """Seconds per microbatch for layer i offloading ``host_bpt`` bytes per
        token; ``nxt`` is the layer after it in its chunk (None: chunk-last)."""
        if host_bpt <= 0:
            return 0.0
        copy = host_bpt * self.t / self.link
        slow = self.slow_per_byte * host_bpt * self.t
        if hidden or nxt is None:
            return slow
        return slow + max(0.0, copy - self.fwd[nxt]) + max(0.0, copy - self.bwd[nxt])


# ---------------------------------------------------------------- per rank
def _sizes(c: MemConfig, i: int, k: Coeffs) -> dict[str, float]:
    """Bytes per token of each region of layer i."""
    r = M._region_sizes(c, i)
    r["moe"] = 0.0 if i == 0 or c.moe_path != "dist_moe" else M._moe_state_bpt(c, k)
    return r


def _search_rank(c, rank, prices, k, g, budget, state):
    """Greedy on one rank's layers; ``state[(i, region)]`` is updated in place.
    The rank's activation peak is the max over the schedule's live sets."""
    q = c.pp * c.v
    ch = M.chunks(c)
    mine = [s for s in range(rank, q, c.pp)]
    chunk_of = {i: s for s in mine for i in ch[s]}
    nxt = {}
    for s in mine:
        for j, i in enumerate(ch[s]):
            nxt[i] = ch[s][j + 1] if j + 1 < len(ch[s]) else None
    sizes = {i: _sizes(c, i, k) for i in chunk_of}
    t = c.local_tokens
    moments = [dict(m) for m in M.live_sets(c.pp, c.v, c.num_microbatches, rank)]
    may_offload_last = c.pp > 1 and g.offload_prefetch == "microbatch"

    def host_bpt(i):
        return sum(sizes[i][r] for r in REGIONS if state[(i, r)] == "host")

    def gpu_bpt(i):
        return M.BLOCK_BPT + sum(sizes[i][r] for r in REGIONS if state[(i, r)] == "gpu")

    def layer_time(i):
        rec = sum(prices.rec[i][r] for r in REGIONS if state[(i, r)] == "recompute")
        hidden = nxt[i] is None and may_offload_last
        return rec + prices.offload(i, nxt[i], host_bpt(i), hidden=hidden)

    def peak(per_layer):
        """(max over live sets of the rank's bytes, the argmax live set)."""
        per_chunk = {s: sum(per_layer(i) for i in ch[s]) * t for s in mine}
        return max(((sum(n * per_chunk[s] for s, n in m.items()), m) for m in moments),
                   key=lambda x: x[0])  # fmt: skip

    def options(i, r, toward_gpu):
        cur = state[(i, r)]
        if toward_gpu:
            return [w for w in ("gpu", "host") if (w == "gpu" and cur != "gpu")
                    or (w == "host" and cur == "recompute")]  # fmt: skip
        out = []
        if cur == "gpu":
            if r != "moe":
                out.append("recompute")
            if nxt[i] is not None or may_offload_last:
                out.append("host")
        return out

    def try_move(i, r, w):
        old = state[(i, r)]
        base = layer_time(i)
        state[(i, r)] = w
        dt = layer_time(i) - base
        state[(i, r)] = old
        return dt

    def evictions(need):
        """Cheapest host items to recompute to free ``need`` host bytes at the
        host peak: (added seconds, moves) or None."""
        _, hm = peak(host_bpt)
        items = []
        for i in chunk_of:
            for r in REGIONS:
                if state[(i, r)] == "host" and r != "moe" and hm.get(chunk_of[i], 0):
                    freed = hm[chunk_of[i]] * t * sizes[i][r]
                    items.append((try_move(i, r, "recompute") / freed, freed, i, r))
        items.sort()
        cost, moves, got = 0.0, [], 0.0
        for rate, freed, i, r in items:
            if got >= need:
                break
            cost += rate * freed
            got += freed
            moves.append((i, r))
        return (cost, moves) if got >= need else None

    act, am = peak(gpu_bpt)
    host, _ = peak(host_bpt)
    # 2. free memory until the rank fits
    while act > budget:
        best = None
        for i in chunk_of:
            ni = am.get(chunk_of[i], 0)
            if ni == 0:
                continue
            for r in REGIONS:
                if sizes[i][r] <= 0:
                    continue
                for w in options(i, r, toward_gpu=False):
                    dt, ev = try_move(i, r, w), []
                    if w == "host" and host + ni * t * sizes[i][r] > g.host_budget:
                        e = evictions(host + ni * t * sizes[i][r] - g.host_budget)
                        if e is None:
                            continue
                        dt += e[0]
                        ev = e[1]
                    score = dt / (ni * t * sizes[i][r])
                    if best is None or score < best[0]:
                        best = (score, i, r, w, ev)
        if best is None:
            break
        _, i, r, w, ev = best
        for ei, er in ev:
            state[(ei, er)] = "recompute"
        state[(i, r)] = w
        act, am = peak(gpu_bpt)
        host, _ = peak(host_bpt)
    # 3. buy back what still fits, best time saved per byte first
    while act <= budget:
        best = None
        for i in chunk_of:
            for r in REGIONS:
                if sizes[i][r] <= 0:
                    continue
                for w in options(i, r, toward_gpu=True):
                    saved = -try_move(i, r, w)
                    if saved <= 0:
                        continue
                    old = state[(i, r)]
                    state[(i, r)] = w
                    new_act, _ = peak(gpu_bpt)
                    new_host, _ = peak(host_bpt)
                    state[(i, r)] = old
                    if new_act > budget or new_host > g.host_budget:
                        continue
                    score = saved / max(new_act - act, 1.0)
                    if best is None or score > best[0]:
                        best = (score, i, r, w)
        if best is None:
            break
        _, i, r, w = best
        state[(i, r)] = w
        act, am = peak(gpu_bpt)
        host, _ = peak(host_bpt)
    return act, host


def _to_mem(c: MemConfig, state) -> MemConfig:
    layers = tuple(
        LayerKeep(
            core=state[(i, "core")],
            proj=state[(i, "proj")],
            ffn=state[(i, "ffn")],
            moe=state[(i, "moe")],
        )  # fmt: skip
        for i in range(M.NUM_LAYERS)
    )
    return replace(c, layers=layers, chunk_last_gpu=False)


def _to_layer_policy(
    c: MemConfig, state, k: Coeffs, prices: _Prices
) -> tuple[LayerPolicy, ...]:
    """The step model's per-layer policy: core kept -> remat "none" (else
    "attn"), the kept projections / FFN as the dense replay share avoided, the
    offloaded bytes per token."""
    out = []
    for i in range(M.NUM_LAYERS):
        rec = prices.rec[i]
        ps = rec["proj"] / (rec["proj"] + rec["ffn"])
        fs = 1 - ps
        kept = (ps * (state[(i, "proj")] != "recompute")
                + fs * (state[(i, "ffn")] != "recompute"))  # fmt: skip
        core_kept = state[(i, "core")] != "recompute"
        sz = _sizes(c, i, k)
        host = sum(sz[r] for r in REGIONS if state[(i, r)] == "host")
        if not core_kept and kept == 0:
            out.append(LayerPolicy("full", 1.0, host > 0, host or None))
        else:
            out.append(LayerPolicy("none" if core_kept else "attn", kept, host > 0,
                                   host or None))  # fmt: skip
    return tuple(out)


def plan(costs, sc: StepConfig, mem: MemConfig, g: GreedyConfig = GreedyConfig(),
         k: Coeffs | None = None) -> Plan:  # fmt: skip
    """Search every PP rank's per-layer policy for one layout."""
    k = k or Coeffs()
    prices = _Prices(costs, sc, mem)
    state = {(i, r): "gpu" for i in range(M.NUM_LAYERS) for r in REGIONS}
    budget_dev = M.USABLE_HBM - M.non_pytorch_bytes(mem) - g.hbm_margin
    for rank in range(mem.pp):
        p = M.rank_peak(_to_mem(mem, state), rank, k)
        fixed = p["total"] - p["activations"]  # weights, buffers, working set, loss
        _search_rank(mem, rank, prices, k, g, budget_dev - fixed, state)
    final = _to_mem(mem, state)
    out = []
    fits = True
    for rank in range(mem.pp):
        p = M.rank_peak(final, rank, k)
        ok = p["total"] <= budget_dev and p["host"] <= g.host_budget
        fits &= ok
        out.append({"rank": rank, "peak": p["total"], "budget": budget_dev,
                    "host": p["host"], "fits": ok})  # fmt: skip
    return Plan(final, _to_layer_policy(mem, state, k, prices), fits, out)


def evaluate(costs, sc: StepConfig, mem: MemConfig, g: GreedyConfig = GreedyConfig(),
             k: Coeffs | None = None) -> Plan:  # fmt: skip
    """A given per-layer policy (``mem.layers``) as a Plan, for comparison."""
    k = k or Coeffs()
    prices = _Prices(costs, sc, mem)
    state = {
        (i, r): getattr(mem.keep(i), r) for i in range(M.NUM_LAYERS) for r in REGIONS
    }
    budget_dev = M.USABLE_HBM - M.non_pytorch_bytes(mem) - g.hbm_margin
    out, fits = [], True
    for rank in range(mem.pp):
        p = M.rank_peak(mem, rank, k)
        ok = p["total"] <= budget_dev and p["host"] <= g.host_budget
        fits &= ok
        out.append({"rank": rank, "peak": p["total"], "budget": budget_dev,
                    "host": p["host"], "fits": ok})  # fmt: skip
    return Plan(mem, _to_layer_policy(mem, state, k, prices), fits, out)


def summarize(p: Plan) -> str:
    """Counts of each choice per region and layer type."""
    from collections import Counter

    cnt = Counter()
    for i, lk in enumerate(p.mem.layers):
        kind = "MLA" if i in M.MLA_LAYERS else "KDA"
        for r in REGIONS:
            if r == "moe" and i == 0:
                continue
            cnt[(r, kind, getattr(lk, r))] += 1
    parts = []
    for r in REGIONS:
        for kind in ("KDA", "MLA"):
            d = {
                w: cnt[(r, kind, w)]
                for w in ("gpu", "host", "recompute")
                if cnt[(r, kind, w)]
            }
            if d:
                parts.append(
                    f"{r}[{kind}] " + " ".join(f"{w}:{v}" for w, v in d.items())
                )
    return "; ".join(parts)
