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


def _search_rank(c, rank, prices, k, g, budget, state, trace=None):
    """Greedy on one rank's layers; ``state[(i, region)]`` is updated in place.
    The rank's activation peak is the max over the schedule's live sets.
    ``trace``, if given, collects (activation peak, host peak, added seconds
    per update on this rank) after every move."""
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

    def record():
        if trace is not None:
            added = sum(layer_time(i) for i in chunk_of) * c.num_microbatches
            trace.append((act, host, added))

    act, am = peak(gpu_bpt)
    host, _ = peak(host_bpt)
    record()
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
        record()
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
        record()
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
         k: Coeffs | None = None, traces: list | None = None) -> Plan:  # fmt: skip
    """Search every PP rank's per-layer policy for one layout. ``traces``, if
    given, gets one list of (activation peak, host peak, added seconds) per
    PP rank, one entry per greedy move."""
    k = k or Coeffs()
    prices = _Prices(costs, sc, mem)
    state = {(i, r): "gpu" for i in range(M.NUM_LAYERS) for r in REGIONS}
    budget_dev = M.USABLE_HBM - M.non_pytorch_bytes(mem) - g.hbm_margin
    for rank in range(mem.pp):
        p = M.rank_peak(_to_mem(mem, state), rank, k)
        fixed = p["total"] - p["activations"]  # weights, buffers, working set, loss
        tr = None if traces is None else []
        _search_rank(mem, rank, prices, k, g, budget_dev - fixed, state, tr)
        if traces is not None:
            traces.append({"fixed": fixed, "budget": budget_dev, "moves": tr})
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


def best_plan(costs, model, sc: StepConfig, mem: MemConfig,
              g: GreedyConfig = GreedyConfig(), traces: list | None = None):  # fmt: skip
    """The faster of the greedy with offload and without it (remat only), by
    the step model: ``(plan, step dict or None)``.

    The greedy orders moves by seconds per byte freed, which is not optimal:
    at 8K PP 8 v = 2 it offloads its way to a slower pick than remat alone.
    TODO: make the greedy's offload price match the step model's and drop
    this second search."""
    best = None
    for gg in (g, replace(g, host_budget=0.0)):
        tr = None if traces is None else []
        p = plan(costs, sc, mem, gg, traces=tr)
        st = (model.step(replace(sc, layer_policy=p.layer_policy,
                                 offload_prefetch=gg.offload_prefetch))
              if p.fits else None)  # fmt: skip
        key = (p.fits, -st["step"] if st else 0.0)
        if best is None or key > best[0]:
            best = (key, p, st, tr)
    _, p, st, tr = best
    if traces is not None:
        traces.extend(tr)
    return p, st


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


# ---------------------------------------------------------------- search
_RK = None


def _ranking():
    global _RK
    if _RK is None:
        from torchtitan.experiments.training_playbook.examples.kimi_k3.costs import (
            KimiK3Costs,
        )
        from torchtitan.experiments.training_playbook.examples.kimi_k3.rank import (
            KimiK3Ranking,
        )
        from torchtitan.experiments.training_playbook.latency.step import StepModel

        rk = KimiK3Ranking("gb300")
        rk.costs = KimiK3Costs(rk.fit.params, rk.cluster, dense_precision="mxfp8",
                               climb_traces=True)  # fmt: skip
        rk.model = StepModel(rk.costs, rk.fit.params, rk.cluster,
                             chunk_overhead_s=rk.cluster.pp_chunk_overhead_s)  # fmt: skip
        _RK = rk
    return _RK


def configs(mem: MemConfig) -> StepConfig:
    """The step model's config for a memory-model layout (same layer split)."""
    from torchtitan.experiments.training_playbook.examples.kimi_k3.explore import (
        nearest_context,
    )

    rk = _ranking()
    sizes = tuple(len(x) for x in M.chunks(mem))
    return StepConfig(
        num_gpus=mem.num_gpus, seq_len=mem.seq_len, global_tokens=mem.global_tokens,
        pp=mem.pp, v=mem.v, cp=mem.cp, tp=mem.tp, ep=mem.ep, rows=mem.rows, async_tp=True,
        compute_scale=rk.compute_scale(nearest_context(mem.seq_len), mem.cp, mem.tp, mem.rows),
        layer_split=sizes if mem.pp > 1 else None,
    )  # fmt: skip


def run_layout(args) -> dict | None:
    """Greedy + step time for one layout (a worker task)."""
    mem, g = args
    rk = _ranking()
    try:
        sc = configs(mem)
        p, st = best_plan(rk.costs, rk.model, sc, mem, g)
    except (ValueError, AssertionError, KeyError):
        return None
    out = {"pp": mem.pp, "v": mem.v, "cp": mem.cp, "tp": mem.tp, "ep": mem.ep,
           "rows": mem.rows, "fits": p.fits,
           "worst": max(r["peak"] for r in p.ranks) / GIB,
           "host": max(r["host"] for r in p.ranks) / GIB}  # fmt: skip
    if p.fits:
        out["step"] = st["step"]
        out["tok_s_gpu"] = mem.global_tokens / mem.num_gpus / st["step"]
        out["policy"] = summarize(p)
    return out


def search_layouts(seq_len: int, global_tokens: int, g: GreedyConfig, *,
                   max_tp: int = 2, workers: int = 8) -> list[dict]:  # fmt: skip
    """Every enumerated layout (TP <= ``max_tp``: TP 4 / 8 need DistMuon's
    unmerged TP layouts, and MXFP8 rejects KDA's TP-sharded beta projection
    at TP 4), searched in parallel; fitting layouts ranked by step time."""
    from multiprocessing import get_context

    from torchtitan.experiments.training_playbook.search import enumerate_candidates

    cands = enumerate_candidates(
        num_gpus=512, seq_len=seq_len, global_tokens=global_tokens, num_layers=93,
        num_experts=896, nvlink_domain=64, cp_degrees=(1, 2, 4, 8, 16, 32), max_split=32,
    )  # fmt: skip
    mems = [MemConfig(seq_len=seq_len, global_tokens=global_tokens, pp=x.pp, v=x.v,
                      cp=x.cp, tp=x.tp, ep=x.ep, rows=x.rows)
            for x in cands if x.tp <= max_tp]  # fmt: skip
    with get_context("spawn").Pool(workers) as pool:
        res = pool.map(run_layout, [(m, g) for m in mems], chunksize=1)
    res = [r for r in res if r is not None]
    return sorted(res, key=lambda r: (not r["fits"], -r.get("tok_s_gpu", 0.0)))


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--global-tokens", type=int, default=32 * 2**20)
    ap.add_argument(
        "--offload-prefetch", choices=["layer", "microbatch"], default="layer"
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--json", help="write every layout's result to this file")
    a = ap.parse_args()
    g = GreedyConfig(offload_prefetch=a.offload_prefetch)
    res = search_layouts(a.seq_len, a.global_tokens, g, workers=a.workers)
    fit = [r for r in res if r["fits"]]
    print(f"{len(res)} layouts, {len(fit)} fit")
    for r in fit[: a.top]:
        name = (f"PP{r['pp']}" + (f" v{r['v']}" if r["v"] > 1 else "")
                + f" CP{r['cp']} TP{r['tp']} EP{r['ep']}" + (f" rows{r['rows']}" if r["rows"] > 1 else ""))  # fmt: skip
        print(
            f"{r['tok_s_gpu']:6.0f} tok/s/GPU  {r['step']:6.1f} s  {name:28s} "
            f"worst {r['worst']:.0f} GiB host {r['host']:.0f}  | {r['policy']}"
        )
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
