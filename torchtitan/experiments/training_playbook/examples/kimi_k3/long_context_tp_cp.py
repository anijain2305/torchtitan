# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""TP vs CP for Kimi K3 at 1M context on 512 GB300s (33.55M tokens/update).

For each split of a 1M sequence (CP, TP x CP, TP alone): whether it can run at
all, the per-layer greedy's pick (worst PyTorch-managed peak, host bytes) and
the step model's throughput. Structural limits come first:

- Data parallelism: 33.55M tokens are 32 sequences of 1M, so DP <= 32 and
  TP x CP >= 16 (512 / 32).
- Ulysses CP for MLA spreads its 96 heads over TP x CP ranks, so TP x CP must
  divide 96: 16 and 32 work, 64 and 128 do not. Beyond that, CP needs
  all-gathered K/V (whole-context K/V on every GPU) or a latent ring.
- TP 4 and 8 need DistMuon TP support and must keep KDA's `beta` projection
  in bf16 (MXFP8's 32 x 32 blocks do not divide 96 / 4 = 24 rows). The step
  model does not price either.

Run:

    PYTHONPATH=. python -m torchtitan.experiments.training_playbook.examples.kimi_k3.long_context_tp_cp
"""

import argparse
import json

from torchtitan.experiments.training_playbook.examples.kimi_k3 import (
    layer_greedy as LG,
    memory_model as M,
)

SEQ = 2**20
TOKENS = 32 * 2**20
MLA_HEADS = 96

# (label, pp, cp, tp, moe_path)
LAYOUTS = [
    ("CP 32", 1, 32, 1, "dist_moe"),
    ("CP 32, all-to-all MoE", 1, 32, 1, "a2a"),
    ("TP 2 x CP 16", 1, 16, 2, "dist_moe"),
    ("TP 2 x CP 16, all-to-all MoE", 1, 16, 2, "a2a"),
    ("CP 16", 1, 16, 1, "dist_moe"),
    ("TP 4 x CP 8", 1, 8, 4, "dist_moe"),
    ("TP 8 x CP 4", 1, 4, 8, "dist_moe"),
    ("TP 8 x CP 2", 1, 2, 8, "dist_moe"),
    ("TP 8", 1, 1, 8, "dist_moe"),
    ("TP 4", 1, 1, 4, "dist_moe"),
    ("CP 64", 1, 64, 1, "dist_moe"),
    ("TP 2 x CP 32", 1, 32, 2, "dist_moe"),
]


def blockers(cp: int, tp: int) -> list[str]:
    out = []
    dp = 512 // (cp * tp)
    if dp > TOKENS // SEQ:
        out.append(f"DP {dp} > {TOKENS // SEQ} sequences per update")
    if cp > 1 and MLA_HEADS % (cp * tp):
        out.append(f"Ulysses: {MLA_HEADS} MLA heads do not split over {cp * tp} ranks")
    return out


def evaluate(label: str, pp: int, cp: int, tp: int, moe_path: str) -> dict:
    row = {"label": label, "pp": pp, "cp": cp, "tp": tp, "moe_path": moe_path,
           "local_tokens": SEQ / (cp * tp), "blockers": blockers(cp, tp)}  # fmt: skip
    # Memory even when the batch can't feed every DP rank: give each DP rank
    # one sequence, so the per-GPU picture is still shown.
    dp = 512 // (pp * cp * tp)
    tokens = max(TOKENS, dp * SEQ)
    mem = M.MemConfig(
        seq_len=SEQ, global_tokens=tokens, pp=pp, cp=cp, tp=tp, moe_path=moe_path
    )
    row["block_inputs"] = M.BLOCK_BPT * mem.local_tokens * M.NUM_LAYERS
    row["non_pytorch"] = M.non_pytorch_bytes(mem)
    rk = LG._ranking()
    try:
        sc = LG.configs(mem)
        traces = []
        p, st = LG.plan_and_step(
            rk.costs, rk.model, sc, mem, LG.GreedyConfig(), traces=traces
        )
    except (ValueError, AssertionError, KeyError) as e:
        row["error"] = repr(e)
        return row
    row.update(fits=p.fits, peak=max(r["peak"] for r in p.ranks),
               host=max(r["host"] for r in p.ranks), budget=p.ranks[0]["budget"],
               fixed=traces[0]["fixed"], policy=LG.summarize(p))  # fmt: skip
    if p.fits and not row["blockers"]:
        row["tok_s_gpu"] = tokens / 512 / st["step"]
    return row


def table() -> list[dict]:
    return [evaluate(*lay) for lay in LAYOUTS]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", help="write the rows to this file")
    a = ap.parse_args()
    rows = table()
    G = M.GIB
    print(f"{'layout':30s} {'tok/GPU':>8s} {'fits':>5s} {'peak':>6s} {'budget':>6s} "
          f"{'fixed':>6s} {'host':>5s} {'blkin':>6s} {'tok/s':>6s}  blockers")  # fmt: skip
    for r in rows:
        if "error" in r:
            print(f"{r['label']:30s} error {r['error']}")
            continue
        tok = f"{r['tok_s_gpu']:6.0f}" if r.get("tok_s_gpu") else "     -"
        print(f"{r['label']:30s} {r['local_tokens']:8.0f} {str(r['fits']):>5s} "
              f"{r['peak'] / G:6.1f} {r['budget'] / G:6.1f} {r['fixed'] / G:6.1f} "
              f"{r['host'] / G:5.0f} {r['block_inputs'] / G:6.1f} {tok}  "
              f"{'; '.join(r['blockers'])}")  # fmt: skip
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
