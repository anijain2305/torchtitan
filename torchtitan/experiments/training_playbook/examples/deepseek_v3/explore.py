# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The playbook for DeepSeek-V3 671B with no model-specific measurements: a
test of what is generic, and a template for a new model.

- weights: the ShardingConfig walk with the recipe's optimizer (AdamW, bf16
  moments) and precision (fp32 master, bf16 compute and reduce);
- activations: the fake-tensor stash with no remat, the default remat policy
  and full remat, measured once at ``--measure-seq-len`` and scaled by local
  tokens (CP and TP assumed to split the stash evenly);
- extras: 1.5 x the largest layer's stash (the recompute working set), the
  loss's logits (bf16 + an fp32 copy), and 5% of HBM for the allocator;
- latency: ``RooflineCosts`` (assumed kernel efficiencies; no fake-PG runs).

    python -m torchtitan.experiments.training_playbook.examples.deepseek_v3.explore \\
        --gpus 512 --seq-len 4096 --global-tokens 62914560

Treat the result as a first ranking: replace the roofline with fake-PG
measurements of the top configs before trusting the order.
"""

import argparse

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.experiments.training_playbook.latency.cluster import Cluster
from torchtitan.experiments.training_playbook.latency.roofline import (
    AttentionShape,
    RooflineCosts,
)
from torchtitan.experiments.training_playbook.latency.step import StepConfig, StepModel
from torchtitan.experiments.training_playbook.memory.activations import (
    measure_saved_activations,
)
from torchtitan.experiments.training_playbook.memory.fit import (
    FitInputs,
    FitResult,
    greedy_fit,
    inflight_share,
)
from torchtitan.experiments.training_playbook.memory.params import build_param_inventory
from torchtitan.experiments.training_playbook.memory.weights import (
    Dtypes,
    MeshShape,
    pipeline_stages,
    weight_footprint,
)
from torchtitan.experiments.training_playbook.search import (
    Candidate,
    enumerate_candidates,
    report,
    search,
)

FLAVOR = "671B"
NUM_EXPERTS, TOP_K = 256, 8
MLA = AttentionShape(heads=128, qk_head_dim=128 + 64, v_head_dim=128)
DTYPES = Dtypes(master=4, reduce=2)  # fp32 master; bf16 reduce (the recipe)
REMAT = {"none": None, "sel": "default", "full": "full"}


def _model_config(seq_len: int, parallelism: ParallelismConfig):
    from torchtitan.models.deepseek_v3 import build_model_config

    return build_model_config(FLAVOR, parallelism=parallelism, seq_len=seq_len)


def _remat_config(kind):
    from torchtitan.distributed.activation_remat import (
        DefaultActivationRematConfig,
        FullActivationRematConfig,
    )

    return {None: None, "default": DefaultActivationRematConfig(),
            "full": FullActivationRematConfig()}[kind]  # fmt: skip


def label(g: FitResult) -> str:
    return {"nothing": "no remat", "off": "no remat", "dm": "no remat",
            "attn": "default remat", "full": "full remat"}[g.pick]  # fmt: skip


class DeepSeekV3Playbook:
    def __init__(self, cluster: str, measure_seq_len: int):
        from torchtitan.components.optim.optimizer import AdamW

        probe = ParallelismConfig(
            tensor_parallel_degree=2,
            expert_parallel_degree=2,
            data_parallel_shard_degree=2,
        )
        # The verified 671B Dist-MoE bf16 recipe's optimizer.
        optim = [
            AdamW.Config(pattern=r".*", lr=2.2e-4, moment_dtype="bfloat16", fused=True)
        ]
        self.params = build_param_inventory(
            _model_config(measure_seq_len, probe),
            optimizer_configs=optim,
            master_dtype="float32",
            param_dtype="bfloat16",
            expert_precision="bf16",
        )
        self.cluster = Cluster.load(cluster)
        self.num_layers = max(p.unit for p in self.params)
        self.costs = RooflineCosts(
            self.params, self.cluster, dim=7168, vocab_size=129280, top_k=TOP_K,
            num_experts=NUM_EXPERTS, attention=[MLA] * self.num_layers, dtypes=DTYPES,
        )  # fmt: skip
        self.model = StepModel(
            self.costs, self.params, self.cluster, reduce_bytes=DTYPES.reduce,
            chunk_overhead_s=self.cluster.pp_chunk_overhead_s,
        )  # fmt: skip
        self.stash_per_token, max_layer = {}, 0.0
        for pol, kind in REMAT.items():
            inv = measure_saved_activations(
                _model_config(measure_seq_len, ParallelismConfig()),
                seq_len=measure_seq_len,
                activation_remat=_remat_config(kind),
            )
            self.stash_per_token[pol] = inv.total / measure_seq_len
            if pol == "none":
                by_unit = inv.by_unit()
                max_layer = max(
                    b for u, b in by_unit.items() if 0 <= u < self.num_layers
                )
        self.extras_per_token = 1.5 * max_layer / measure_seq_len + 129280 * 6

    def weights(self, c: Candidate) -> float:
        mesh = MeshShape(c.num_gpus, pp=c.pp, tp=c.tp, cp=c.cp, ep=c.ep)
        if c.pp == 1:
            return weight_footprint(self.params, mesh, zero=3, dtypes=DTYPES).total
        units = pipeline_stages(self.num_layers, c.pp, c.v)[0]
        return weight_footprint(
            self.params, mesh, zero=1, dtypes=DTYPES, units=units
        ).total

    def fit(self, c: Candidate) -> FitResult:
        lt = c.rows * c.seq_len / (c.cp * c.tp)
        share = inflight_share(self.num_layers, c.pp, c.v)
        base = (
            self.weights(c) + self.extras_per_token * lt + 0.05 * self.cluster.hbm_bytes
        )
        E = {pol: base + share * x * lt for pol, x in self.stash_per_token.items()}
        return greedy_fit(
            FitInputs(
                peak_moe_recompute=E["none"],
                peak_attn=E["sel"],
                peak_full=E["full"],
                moe_keep_bytes=0.0,
                offload_bytes=0.0,
                host_bytes=self.cluster.host_bytes_per_gpu,
            ),  # fmt: skip
            self.cluster.hbm_bytes,
        )

    def step(self, c: Candidate, g: FitResult) -> dict:
        remat = {
            "nothing": "none",
            "off": "none",
            "dm": "none",
            "attn": "attn",
            "full": "full",
        }[g.pick]
        return self.model.step(StepConfig(
            num_gpus=c.num_gpus, seq_len=c.seq_len, global_tokens=c.global_tokens, pp=c.pp,
            v=c.v, cp=c.cp, tp=c.tp, ep=c.ep, rows=c.rows, expert_precision="bf16",
            async_tp=True, remat=remat, moe_keep=1.0 if remat == "none" else 0.0,
        ))  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpus", type=int, default=512)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--global-tokens", type=int, default=15360 * 4096)
    ap.add_argument("--measure-seq-len", type=int, default=4096)
    ap.add_argument("--cluster", default="gb300")
    ap.add_argument("--top", type=int, default=15)
    args = ap.parse_args()
    pb = DeepSeekV3Playbook(args.cluster, args.measure_seq_len)
    cands = enumerate_candidates(
        num_gpus=args.gpus, seq_len=args.seq_len, global_tokens=args.global_tokens,
        num_layers=pb.num_layers, num_experts=NUM_EXPERTS,
        nvlink_domain=pb.cluster.nvlink_domain,
    )  # fmt: skip
    print(
        report(search(cands, fit=pb.fit, step=pb.step), top=args.top, label_fit=label)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
