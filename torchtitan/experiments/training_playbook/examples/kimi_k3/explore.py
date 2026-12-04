# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Run the playbook for Kimi K3 at any GPU count, sequence length and batch:
enumerate the configs, fit each one (measured anchors where the study ran
the exact config, estimates otherwise), rank by predicted step time.

    python -m torchtitan.experiments.training_playbook.examples.kimi_k3.explore \\
        --gpus 1024 --seq-len 16384 --global-tokens 16777216 --top 15

Outside the measured range (8K / 32K, 512 GPUs) the kernel tables are
interpolated over log sequence length and clamped; see README.md. Unlike
``rank`` (the post's model), the pipeline pays the cluster's measured
per-chunk PP overhead (``pp_chunk_overhead_s``), which the 512-GB300
runs' traces showed.
"""

import argparse
import math

from torchtitan.experiments.training_playbook.examples.kimi_k3.costs import KimiK3Costs
from torchtitan.experiments.training_playbook.examples.kimi_k3.fit_tables import SEQ
from torchtitan.experiments.training_playbook.examples.kimi_k3.rank import (
    KimiK3Ranking,
    pick_label,
    remat_policy,
)
from torchtitan.experiments.training_playbook.latency.step import StepConfig, StepModel
from torchtitan.experiments.training_playbook.search import (
    Candidate,
    enumerate_candidates,
    report,
    search,
    to_json,
)


def nearest_context(seq_len: int) -> str:
    """The measured context whose compute calibration a sequence length uses."""
    return min(SEQ, key=lambda k: abs(math.log(SEQ[k] / seq_len)))


def explore(gpus, seq_len, global_tokens, *, cluster="gb300", estimate_only=False,
            dense_precision="bf16", rk=None):  # fmt: skip
    rk = rk or KimiK3Ranking(cluster)
    rk.costs = KimiK3Costs(rk.fit.params, rk.cluster, dense_precision=dense_precision,
                           climb_traces=True)  # fmt: skip
    rk.model = StepModel(rk.costs, rk.fit.params, rk.cluster,
                         chunk_overhead_s=rk.cluster.pp_chunk_overhead_s)  # fmt: skip
    budget = rk.cluster.hbm_bytes

    def fit(c: Candidate):
        if estimate_only:
            return rk.fit.estimate_fit(c, budget=budget)
        return rk.fit.fit_candidate(c, budget=budget)

    def step(c: Candidate, g):
        scale = rk.compute_scale(nearest_context(c.seq_len), c.cp, c.tp, c.rows)
        sc = StepConfig(
            num_gpus=c.num_gpus, seq_len=c.seq_len, global_tokens=c.global_tokens, pp=c.pp,
            v=c.v, cp=c.cp, tp=c.tp, ep=c.ep, rows=c.rows, async_tp=True,
            compute_scale=scale, **remat_policy(g),
        )  # fmt: skip
        return rk.model.step(sc)

    cands = enumerate_candidates(
        num_gpus=gpus,
        seq_len=seq_len,
        global_tokens=global_tokens,
        num_layers=rk.costs.num_layers,
        num_experts=896,
        nvlink_domain=rk.cluster.nvlink_domain,
        # KDA under CP: measured at CP 2 and 4, and in the climb's traces at
        # CP 8 to 32; CP x TP stays inside an NVLink domain
        cp_degrees=(1, 2, 4, 8, 16, 32),
        max_split=min(32, rk.cluster.nvlink_domain),
    )
    return search(cands, fit=fit, step=step)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpus", type=int, default=512)
    ap.add_argument("--seq-len", type=int, default=8192)
    ap.add_argument("--global-tokens", type=int, default=16 * 1024 * 1024)
    ap.add_argument("--cluster", default="gb300")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument(
        "--estimate-only",
        action="store_true",
        help="ignore the study's measured peaks; first-principles memory only",
    )
    ap.add_argument(
        "--dense-precision", choices=["bf16", "mxfp8", "mxfp8_latent"], default="bf16"
    )
    ap.add_argument("--json", help="write the full ranking to this file")
    args = ap.parse_args()
    ranked = explore(args.gpus, args.seq_len, args.global_tokens, cluster=args.cluster,
                     estimate_only=args.estimate_only, dense_precision=args.dense_precision)  # fmt: skip
    print(report(ranked, top=args.top, label_fit=pick_label))
    if args.json:
        with open(args.json, "w") as f:
            f.write(to_json(ranked))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
