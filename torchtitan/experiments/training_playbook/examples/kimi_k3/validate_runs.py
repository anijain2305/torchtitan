# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The latency model against real 512-GPU Kimi K3 runs.

GB200 runs (the post's check): 512 GPUs, 16.78M tokens per step, fp32 master
weights, gradients and optimizer state, bf16 dense GEMMs, full remat,
DistMoE with forced-balanced routing, CUDA graphs. The model takes them as is
(no compute_scale), as in the post.

GB300 runs (512 GB300s, after the post): the model with full remat and with
attention-only recompute brackets the runs' partial-save policies, which the
model does not express; the two "best" runs also use MXFP8 dense GEMMs,
shown in a third column.

    python -m torchtitan.experiments.training_playbook.examples.kimi_k3.validate_runs
"""

from torchtitan.experiments.training_playbook.examples.kimi_k3.check_weights import (
    kimi_k3_inventory,
)
from torchtitan.experiments.training_playbook.examples.kimi_k3.costs import KimiK3Costs
from torchtitan.experiments.training_playbook.latency.cluster import Cluster
from torchtitan.experiments.training_playbook.latency.step import StepConfig, StepModel
from torchtitan.experiments.training_playbook.validate import report, RunComparison

GPUS, TOKENS = 512, 16 * 1024 * 1024
TOKENS_PER_GPU = TOKENS / GPUS

# name, StepConfig kwargs, measured tokens/s/GPU
GB200_RUNS = [
    ("V1.51-CG-AR-MX: PP 8, 1F1B, 4K, MXFP8", dict(seq_len=4096, pp=8), 1009.5),
    ("V1.51-CG-AR: PP 8, 1F1B, 4K, bf16", dict(seq_len=4096, pp=8, expert_precision="bf16"), 871.0),
    ("V2.2-CG CP4 prefetch-MX: 8K x 2 rows, MXFP8", dict(seq_len=8192, cp=4, rows=2), 683.0),
    ("V2.2-CG CP4 prefetch: 8K x 2 rows, bf16",
     dict(seq_len=8192, cp=4, rows=2, expert_precision="bf16"), 640.0),
    ("V2.2-CG CP4-MX: 8K x 2 rows, MXFP8, no prefetch",
     dict(seq_len=8192, cp=4, rows=2, prefetch=False), 457.0),
    ("V2.2-CG CP4: 8K x 2 rows, bf16, no prefetch",
     dict(seq_len=8192, cp=4, rows=2, expert_precision="bf16", prefetch=False), 433.0),
    ("V2-CG CP8: 32K, bf16, no prefetch (KDA CP 8 ~ CP 4)",
     dict(seq_len=32768, cp=8, expert_precision="bf16", prefetch=False), 419.0),
]  # fmt: skip

# name, StepConfig kwargs, measured tokens/s/GPU, dense MXFP8 in the run
GB300_RUNS = [
    ("Upstream 4K: PP 8, VPP 1", dict(seq_len=4096, pp=8), 1186, False),
    ("8K baseline: PP 8, VPP 1", dict(seq_len=8192, pp=8), 1064, False),
    ("4K best: PP 8, VPP 2, 2 rows (dense MXFP8, partial saves)",
     dict(seq_len=4096, pp=8, v=2, rows=2), 1613, True),
    ("8K best: PP 8, VPP 2 (dense MXFP8, FFN linears saved)",
     dict(seq_len=8192, pp=8, v=2), 1544, True),
]  # fmt: skip


def config(**kw) -> StepConfig:
    pp = kw.get("pp", 1)
    return StepConfig(
        num_gpus=GPUS, global_tokens=TOKENS, ep=GPUS // pp if pp > 1 else 64, **kw
    )


def main() -> int:
    params = kimi_k3_inventory()
    cluster = Cluster.load("gb300")
    bf16 = StepModel(KimiK3Costs(params, cluster), params, cluster)
    mx = StepModel(
        KimiK3Costs(params, cluster, dense_precision="mxfp8"), params, cluster
    )

    print("GB200 runs, 512 GPUs (model: full remat)")
    runs = [
        RunComparison(name, TOKENS_PER_GPU / tps, bf16.step(config(**kw))["step"])
        for name, kw, tps in GB200_RUNS
    ]
    print(report(runs))

    print("\nGB300 runs, 512 GPUs: tokens/s/GPU")
    print(
        f"{'run':<60} {'measured':>8} {'full remat':>10} {'attn only':>9} {'+MXFP8 dense':>12}"
    )
    for name, kw, tps, dense_mx in GB300_RUNS:
        full = TOKENS_PER_GPU / bf16.step(config(**kw))["step"]
        attn = TOKENS_PER_GPU / bf16.step(config(remat="attn", **kw))["step"]
        mxv = (
            f"{TOKENS_PER_GPU / mx.step(config(remat='attn', **kw))['step']:12.0f}"
            if dense_mx
            else ""
        )
        print(f"{name:<60} {tps:8.0f} {full:10.0f} {attn:9.0f} {mxv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
