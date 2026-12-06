# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Export the memory numbers behind the Kimi K3 post's sections 2 and 3.

The post's figures read this JSON instead of recomputing memory themselves,
so the post and the playbook share one memory model:

- ``budget``: device memory outside PyTorch per layout, by part, and the
  PyTorch budget left (``memory_model.non_pytorch_bytes``).
- ``frontier``: the per-layer greedy's path (activation peak vs added
  seconds) for FSDP + EP 64 at each context, with and without offload, plus
  the no-remat and full-remat points.
- ``fits``: the greedy's pick for each layout the post's fit tables show.
- ``pp_ranks``: the greedy's decisions per PP rank at 8K.
- ``fsdp_contexts``: FSDP + EP 64's memory at each context after the greedy.

Run (writes the JSON next to the post's figures):

    PYTHONPATH=. python -m torchtitan.experiments.training_playbook.examples.kimi_k3.blog_export \\
        --out ~/local/torchtitan/scripts/memory_study/playbook_memory.json
"""

import argparse
import json
from collections import Counter
from dataclasses import replace
from multiprocessing import get_context

from torchtitan.experiments.training_playbook.examples.kimi_k3 import (
    layer_greedy as LG,
    memory_model as M,
)

# (label, seq_len, global tokens per update): 33.55M at both, the climb's
# setting at 4K and 64K (16.78M would leave 256 64K sequences for 512 GPUs,
# so FSDP without CP or TP could not run).
CONTEXTS = {"8K": (8192, 32 * 2**20), "64K": (65536, 32 * 2**20)}

# Layouts of the fit tables: (pp, v, cp, tp, rows).
FIT_LAYOUTS = {
    "8K": {
        "fsdp": [(1, 1, 1, 1, 1), (1, 1, 1, 1, 2), (1, 1, 2, 1, 1), (1, 1, 1, 2, 1),
                 (1, 1, 4, 1, 1)],
        "pp": [(p, v, 1, 1, 1) for p in (4, 8, 16) for v in (1, 2, 4)]
        + [(8, 2, 1, 1, 2), (8, 2, 2, 1, 1), (8, 2, 1, 2, 1)],
    },
    "64K": {
        "fsdp": [(1, 1, 1, 1, 1), (1, 1, 2, 1, 1), (1, 1, 4, 1, 1), (1, 1, 8, 1, 1),
                 (1, 1, 1, 2, 1), (1, 1, 2, 2, 1)],
        "pp": [(p, v, cp, 1, 1) for p in (4, 8) for v in (1, 2, 4) for cp in (4, 8, 16)]
        + [(8, 1, 2, 1, 1), (8, 2, 2, 1, 1), (16, 1, 8, 1, 1), (16, 2, 8, 1, 1),
           (4, 2, 8, 2, 1), (8, 2, 8, 2, 1)],
    },
}  # fmt: skip

# Layouts whose non-PyTorch memory the budget table breaks down.
BUDGET_LAYOUTS = [
    ("FSDP + EP 64, Dist-MoE", dict(pp=1, cp=1)),
    ("PP 8, CP 8, Dist-MoE, Ulysses MLA", dict(pp=8, v=2, cp=8)),
    ("FSDP + EP 64, NCCL all-to-all, CP 32 Ulysses", dict(pp=1, cp=32, moe_path="a2a")),
]


def _mem(ctx: str, pp: int, v: int, cp: int, tp: int, rows: int, **kw) -> M.MemConfig:
    seq, tokens = CONTEXTS[ctx]
    kw.setdefault("ep", min(64, 512 // pp))  # EP within one stage
    return M.MemConfig(seq_len=seq, global_tokens=tokens, pp=pp, v=v, cp=cp, tp=tp,
                       rows=rows, **kw)  # fmt: skip


def pp_inflight(ctx: str = "8K") -> list[dict]:
    """Layer-microbatches alive at each PP rank's peak (equal bytes per layer),
    as a share of one microbatch through all 93 layers (no PP)."""
    out = []
    for pp in (4, 8, 16):
        for v in (1, 2, 4):
            c = _mem(ctx, pp, v, 1, 1, 1)
            try:
                ch = M.chunks(c)
            except ValueError:
                continue
            sizes = tuple(len(x) for x in ch)
            share = []
            for rank in range(pp):
                live = M.live_at_peak(pp, v, c.num_microbatches, rank, sizes)
                share.append(sum(n * sizes[s] for s, n in live.items()) / M.NUM_LAYERS)
            out.append(
                {"pp": pp, "v": v, "microbatches": c.num_microbatches, "share": share}
            )
    return out


def budget_rows() -> list[dict]:
    out = []
    for label, kw in BUDGET_LAYOUTS:
        c = _mem("64K", kw.pop("pp"), kw.pop("v", 1), kw.pop("cp"), 1, 1, **kw)
        peers = (c.ep - 1 if c.moe_path == "a2a" else 0) + (c.cp - 1 if c.cp > 1 else 0)
        parts = {
            "cuda_nccl_rings": M.CUDA_AND_NCCL_RINGS,
            "nccl_a2a": M.PER_NVLINK_A2A_PEER * peers,
            "dist_moe_symmetric": M.dist_moe_symmetric_bytes(c),
        }
        total = M.non_pytorch_bytes(c)
        assert abs(total - sum(parts.values())) < 1e3
        out.append({"label": label, "a2a_peers": peers,
                    "local_tokens": c.local_tokens, "parts": parts, "total": total,
                    "usable": M.USABLE_HBM, "pytorch_budget": M.USABLE_HBM - total})  # fmt: skip
    return out


def _shares(p: LG.Plan, rank: int) -> dict:
    """Bytes per token of each choice over the rank's layers (per region)."""
    c = p.mem
    k = M.Coeffs()
    mine = [i for s in range(rank, c.pp * c.v, c.pp) for i in M.chunks(c)[s]]
    cnt = Counter()
    for i in mine:
        sz = LG._sizes(c, i, k)
        for r in LG.REGIONS:
            cnt[(r, getattr(c.keep(i), r))] += sz[r]
    return {f"{r}:{w}": v for (r, w), v in cnt.items() if v}


def fit_row(args) -> dict:
    ctx, kind, (pp, v, cp, tp, rows) = args
    mem = _mem(ctx, pp, v, cp, tp, rows)
    rk = LG._ranking()
    row = {"ctx": ctx, "kind": kind, "pp": pp, "v": v, "cp": cp, "tp": tp, "rows": rows,
           "microbatches": mem.num_microbatches, "non_pytorch": M.non_pytorch_bytes(mem)}  # fmt: skip
    try:
        sc = LG.configs(mem)
        traces = []
        p, st = LG.plan_and_step(
            rk.costs, rk.model, sc, mem, LG.GreedyConfig(), traces=traces
        )
    except (ValueError, AssertionError, KeyError) as e:
        row["error"] = str(e)
        return row
    worst = max(range(pp), key=lambda r: p.ranks[r]["peak"])
    row.update(fits=p.fits, budget=p.ranks[0]["budget"],
               peaks=[r["peak"] for r in p.ranks], hosts=[r["host"] for r in p.ranks],
               worst_rank=worst, added=traces[worst]["moves"][-1][2],
               shares=_shares(p, worst), policy=LG.summarize(p))  # fmt: skip
    row["offload"] = any(h > 0 for h in row["hosts"])
    if p.fits:
        row["detail"] = st["detail"]
        row["M"] = st["M"]
        row["step"] = st["step"]
        row["tok_s_gpu"] = mem.global_tokens / mem.num_gpus / st["step"]
    return row


# PP layouts of the no-blocks what-if (8K): Kimi K3's 12-layer attention-
# residual blocks vs block size 1, each with its greedy pick.
NO_BLOCKS = [(8, 1), (8, 2), (8, 4), (16, 1), (16, 2)]


def no_blocks() -> list[dict]:
    from torchtitan.experiments.training_playbook.examples.kimi_k3.costs import (
        KimiK3Costs,
    )
    from torchtitan.experiments.training_playbook.latency.step import StepModel

    rk = LG._ranking()
    costs1 = KimiK3Costs(rk.fit.params, rk.cluster, dense_precision="mxfp8",
                         climb_traces=True, attn_res_block=1)  # fmt: skip
    model1 = StepModel(costs1, rk.fit.params, rk.cluster,
                       chunk_overhead_s=rk.cluster.pp_chunk_overhead_s)  # fmt: skip
    out = []
    for pp, v in NO_BLOCKS:
        mem = _mem("8K", pp, v, 1, 1, 1)
        sc = LG.configs(mem)
        p, st = LG.plan_and_step(rk.costs, rk.model, sc, mem)
        if st is None:
            continue
        st1 = model1.step(replace(sc, layer_policy=p.layer_policy))
        hop = lambda d: d["hops"] + d["penalty_hop"]
        out.append({"pp": pp, "v": v, "step": st["step"], "hops": hop(st["detail"]),
                    "step_no_blocks": st1["step"], "hops_no_blocks": hop(st1["detail"])})  # fmt: skip
    return out


def buyback() -> dict:
    """The greedy's buy-back on one rank: 8K PP 16 v = 2, third rank, remat
    only. Its last freeing move overshoots the budget, and buy-back undoes
    earlier moves. (activation peak, host peak, added seconds, move) after
    every move (move: layer, region, from, to; None for the start), the
    activation budget, the index of the first move that fits (the buy-back
    moves come after it)."""
    rk = LG._ranking()
    mem = _mem("8K", 16, 2, 1, 1, 1)
    traces = []
    LG.plan(
        rk.costs, LG.configs(mem), mem, LG.GreedyConfig(host_budget=0.0), traces=traces
    )
    rank = 2
    t = traces[rank]
    act_budget = t["budget"] - t["fixed"]
    first = next(i for i, m in enumerate(t["moves"]) if m[0] <= act_budget)
    return {"pp": 16, "v": 2, "rank": rank, "act_budget": act_budget,
            "first_fit": first, "moves": t["moves"]}  # fmt: skip


def pp_ranks(args) -> dict:
    """The greedy's decisions per PP rank for one 8K layout: peak before
    (nothing recomputed or offloaded) and after, host bytes, added seconds,
    and for each of the rank's chunks its layers, the microbatches alive at
    the final peak, and the share of its activation bytes per token kept on
    the GPU, offloaded and recomputed."""
    pp, v = args
    mem = _mem("8K", pp, v, 1, 1, 1)
    rk = LG._ranking()
    k = M.Coeffs()
    traces = []
    p, st = LG.plan_and_step(rk.costs, rk.model, LG.configs(mem), mem,
                             LG.GreedyConfig(), traces=traces)  # fmt: skip
    c = p.mem
    ch = M.chunks(c)
    q = pp * v
    per = [M.chunk_bytes(c, ch[s], k) for s in range(q)]
    ranks = []
    for rank in range(pp):
        t = traces[rank]
        live = M.live_at_peak(pp, v, c.num_microbatches, rank,
                              tuple(round(g) for g, _ in per))  # fmt: skip
        chunks = []
        for s in range(rank, q, pp):
            cnt = Counter()
            for i in ch[s]:
                for r, b in LG._sizes(c, i, k).items():
                    cnt[getattr(c.keep(i), r)] += b
            tot = sum(cnt.values())
            chunks.append({"layers": [ch[s][0], ch[s][-1]], "live": live.get(s, 0),
                           **{w: cnt[w] / tot for w in ("gpu", "host", "recompute")}})  # fmt: skip
        ranks.append({"fixed": t["fixed"], "before": t["fixed"] + t["moves"][0][0],
                      "after": p.ranks[rank]["peak"], "host": p.ranks[rank]["host"],
                      "added": t["moves"][-1][2], "chunks": chunks})  # fmt: skip
    return {"pp": pp, "v": v, "budget": p.ranks[0]["budget"], "fits": p.fits,
            "step": st["step"] if st else None, "ranks": ranks}  # fmt: skip


def fsdp_contexts() -> dict:
    """FSDP + EP 64 without CP or TP at each context: memory outside
    PyTorch, the fixed part (weights, working set, buffers), the layer inputs
    every recompute starts from, and the greedy's activation and host peaks
    (it stops when nothing more can move)."""
    rk = LG._ranking()
    out = {}
    for ctx in CONTEXTS:
        mem = _mem(ctx, 1, 1, 1, 1, 1)
        traces = []
        p = LG.plan(rk.costs, LG.configs(mem), mem, LG.GreedyConfig(), traces=traces)
        t = traces[0]
        act, host, added, _ = t["moves"][-1]
        out[ctx] = {"non_pytorch": M.non_pytorch_bytes(mem), "fixed": t["fixed"],
                    "inputs": M.BLOCK_BPT * mem.local_tokens * M.NUM_LAYERS,
                    "activations": act, "host": host, "added": added, "fits": p.fits}  # fmt: skip
    return out


# PP layouts of the per-rank decision table (8K).
PP_RANKS = [(p, v) for p in (4, 8, 16) for v in (1, 2, 4) if (p, v) != (16, 4)]


def frontier(ctx: str) -> dict:
    """FSDP + EP 64 without CP: the greedy's path with offload, without it
    (remat only), and the no-remat / full-remat end points."""
    rk = LG._ranking()
    mem = _mem(ctx, 1, 1, 1, 1, 1)
    sc = LG.configs(mem)
    out = {"microbatches": mem.num_microbatches}
    for name, g in (("greedy", LG.GreedyConfig()),
                    ("remat_only", LG.GreedyConfig(host_budget=0.0))):  # fmt: skip
        traces = []
        LG.plan(rk.costs, sc, mem, g, traces=traces)
        t = traces[0]
        out[name] = [(t["fixed"] + a, h, s) for a, h, s, _ in t["moves"]]
        out["budget"] = t["budget"]
        out["fixed"] = t["fixed"]
    full = replace(mem, layers=(M.FULL,) * M.NUM_LAYERS)
    prices = LG._Prices(rk.costs, sc, mem)
    rec = sum(
        prices.rec[i][r] for i in range(M.NUM_LAYERS) for r in ("core", "proj", "ffn")
    )
    out["full_remat"] = (M.rank_peak(full, 0, M.Coeffs())["total"], 0.0,
                         rec * mem.num_microbatches)  # fmt: skip
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    tasks = [(ctx, kind, lay) for ctx, fams in FIT_LAYOUTS.items()
             for kind, lays in fams.items() for lay in lays]  # fmt: skip
    with get_context("spawn").Pool(a.workers) as pool:
        fits = pool.map(fit_row, tasks, chunksize=1)
        fr = pool.map(frontier, list(CONTEXTS))
        ranks = pool.map(pp_ranks, PP_RANKS, chunksize=1)
    data = {
        "contexts": {
            k: {"seq_len": s, "global_tokens": g} for k, (s, g) in CONTEXTS.items()
        },
        "usable_hbm": M.USABLE_HBM,
        "hbm_margin": LG.GreedyConfig().hbm_margin,
        "host_budget": LG.GreedyConfig().host_budget,
        "budget": budget_rows(),
        "frontier": dict(zip(CONTEXTS, fr)),
        "fits": fits,
        "pp_inflight": pp_inflight("8K"),
        "no_blocks": no_blocks(),
        "buyback": buyback(),
        "pp_ranks": ranks,
        "fsdp_contexts": fsdp_contexts(),
    }
    with open(a.out, "w") as f:
        json.dump(data, f, indent=1)
    print(f"wrote {a.out}: {len(fits)} layouts, "
          f"{sum(1 for r in fits if r.get('fits'))} fit")  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
