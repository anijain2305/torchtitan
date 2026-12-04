# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Step 4 for Kimi K3 on 512 GB300s: the post's ranking (section "Ranking"),
every config that fits with its greedy remat / offload pick, ranked by the
latency model's step time.

    python -m torchtitan.experiments.training_playbook.examples.kimi_k3.rank
"""

import json

from torchtitan.experiments.training_playbook.examples.kimi_k3.costs import KimiK3Costs
from torchtitan.experiments.training_playbook.examples.kimi_k3.fit_tables import (
    BENCH,
    HERE,
    KimiK3Fit,
    SEQ,
)
from torchtitan.experiments.training_playbook.latency.cluster import Cluster
from torchtitan.experiments.training_playbook.latency.step import StepConfig, StepModel
from torchtitan.experiments.training_playbook.memory.fit import FitResult

GLOBAL_TOKENS = 16 * 1024 * 1024
NUM_GPUS = 512


def remat_policy(g: FitResult) -> dict:
    """The step model's remat settings of a greedy pick."""
    remat = {
        "nothing": "none",
        "off": "none",
        "dm": "none",
        "attn": "attn",
        "full": "full",
    }[g.pick]
    keep = 1.0 if g.pick in ("nothing", "off") else g.buyback
    return {"remat": remat, "moe_keep": keep, "offload": g.offload}


def pick_label(g: FitResult) -> str:
    lab = {"nothing": "no remat", "off": "offload", "dm": "offload + DistMoE recomputes",
           "attn": "recompute attention", "full": "full remat"}[g.pick]  # fmt: skip
    if g.pick in ("dm", "attn") and not g.offload:
        lab = lab.replace("offload + ", "")
    elif g.pick == "attn":
        lab = "offload + " + lab
    elif g.pick == "full" and g.offload:
        lab += " + block offload"
    if g.buyback:
        lab += f", +{g.buyback:.0%} DistMoE buffer"
    return lab


class KimiK3Ranking:
    def __init__(self, cluster: str = "gb300"):
        self.fit = KimiK3Fit()
        self.cluster = Cluster.load(cluster)
        self.costs = KimiK3Costs(self.fit.params, self.cluster)
        self.model = StepModel(self.costs, self.fit.params, self.cluster)
        # the fake-PG runs behind compute_scale ran bf16 dense GEMMs: compare
        # them with this bf16 model even when self.model changes
        self._calibration_model = self.model
        self._scales: dict[tuple, float] = {}

    def compute_scale(self, ctx: str, cp: int, tp: int, mb: int = 1) -> float:
        key = (ctx, cp, tp, mb)
        if key not in self._scales:
            self._scales[key] = self._compute_scale(*key)
        return self._scales[key]

    def _compute_scale(self, ctx: str, cp: int, tp: int, mb: int) -> float:
        """Measured over modeled compute (forward + backward GPU time) of the
        FSDP 512 + EP 64 config with this split at its greedy pick
        (bench/pick_sweep, fake-PG steps). Splits without a run borrow the
        same split at the other context, then (for CP) a CP run, then the
        no-split run."""
        tp_run = 4 if tp == 8 else tp
        other = "32K" if ctx == "8K" else "8K"
        tries = [(ctx, cp, tp_run, mb), (ctx, cp, tp_run, 1), (other, cp, tp_run, 1)]
        if cp > 1:
            tries += [(c, k, 1, 1) for c in (ctx, other) for k in (2, 4)]
        tries.append((ctx, 1, 1, 1))
        for c, k, t, m in tries:
            path = (
                BENCH
                / "pick_sweep"
                / (
                    f"pick_{c.lower()}_cp{k}_tp{t}"
                    + ("_mb2" if m > 1 else "")
                    + ".json"
                )
            )
            if path.exists():
                measured = json.loads(path.read_text())["fwd_bwd_busy_s"]
                g = self.fit.fit_row(c, k, t, 1, mb=m)
                d = self._calibration_model.step(
                    self.config(c, 1, 1, k, t, m, False, g)
                )["detail"]
                return measured / (d["compute"] + d["recompute"] + d["offload"]
                                   + d["memory"] + d["weight_prep"])  # fmt: skip
        return 1.0

    def config(self, ctx, pp, v, cp, tp, rows, zero1, g, scale=1.0) -> StepConfig:
        ep = NUM_GPUS // pp if pp > 1 else 128 if zero1 else 64
        return StepConfig(
            num_gpus=NUM_GPUS, seq_len=SEQ[ctx], global_tokens=GLOBAL_TOKENS, pp=pp, v=v,
            cp=cp, tp=tp, ep=ep, rows=rows, zero1=zero1, async_tp=True,
            compute_scale=scale, offload_last=True, **remat_policy(g),
        )  # fmt: skip

    def ranked(self, ctx: str) -> list[dict]:
        rows = []
        for r in self.fit.rank_configs(ctx):
            g = r["fit"]
            scale = self.compute_scale(ctx, r["cp"], r["tp"], r["rows"])
            c = self.config(
                ctx, r["pp"], r["v"], r["cp"], r["tp"], r["rows"], r["zero1"], g, scale
            )
            res = self.model.step(c)
            split = ", ".join(x for x in (f"CP {r['cp']}" if r["cp"] > 1 else "",
                                          f"TP {r['tp']}" if r["tp"] > 1 else "") if x)  # fmt: skip
            rows.append(dict(name=r["label"] + (f", {split}" if split else ""), pp=r["pp"], v=r["v"],
                             cp=r["cp"], tp=r["tp"], rows=r["rows"], pick=pick_label(g),
                             step_s=res["step"], M=res["M"], split=res["split"],
                             detail=res["detail"]))  # fmt: skip
        return sorted(rows, key=lambda x: x["step_s"])


def main() -> int:
    rk = KimiK3Ranking()
    expected = json.loads((HERE / "expected" / "ranking.json").read_text())["rows"]
    fails = 0
    for ctx in ("8K", "32K"):
        want = {(e["name"], e["pick"]): e for e in expected if e["context"] == ctx}
        got = rk.ranked(ctx)
        print(
            f"\n{ctx}: {'rank':>4} {'config':<50} {'step s':>7} {'tok/s/GPU':>9}   post"
        )
        exp_order = [
            e["name"] for e in sorted(want.values(), key=lambda e: e["step_s"])
        ]
        for i, r in enumerate(got):
            e = want.get((r["name"], r["pick"]))
            tok = GLOBAL_TOKENS / NUM_GPUS / r["step_s"]
            # FSDP + TP: FSDP gathers the TP-replicated dense parameters (about
            # 10% of them) whole every microbatch; the post divided all dense
            # parameters by TP, so its FSDP + TP steps are up to 1.3% faster.
            tol = 0.013 * r["step_s"] if r["pp"] == 1 and r["tp"] > 1 else 0.05
            ok = e is not None and abs(e["step_s"] - r["step_s"]) < tol
            ok &= e is not None and exp_order.index(r["name"]) == i
            fails += not ok
            post = (
                f"{e['step_s']:.2f} s, rank {exp_order.index(r['name']) + 1}"
                if e
                else "missing"
            )
            print(
                f"     {i + 1:>4} {r['name']:<50} {r['step_s']:7.2f} {tok:9.0f}   {'ok' if ok else 'FAIL'} ({post})"
            )
    print("\nranking matches the post" if not fails else f"\n{fails} rows differ")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
