# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Step 1 for Kimi K3 on 512 GB300s: the weight footprints of the post
("What Is the Fastest Way to Train Kimi K3 on 512 GB300s?", section
"Fitting the Weights"), from the generic parameter walk.

    python -m torchtitan.experiments.training_playbook.examples.kimi_k3.check_weights
"""

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.experiments.training_playbook.memory.params import (
    build_param_inventory,
    DTYPE_BYTES,
)
from torchtitan.experiments.training_playbook.memory.weights import (
    Dtypes,
    MeshShape,
    weight_footprint,
)

NUM_GPUS = 512
GPU_BYTES = 288e9  # one GB300's HBM


def kimi_k3_inventory():
    from torchtitan_recipes.models.kimi_k3 import dist_muon_optimizer

    from torchtitan.models.kimi_k3 import build_model_config

    # Any TP > 1 and EP > 1 declare the placements; the degrees don't matter.
    parallelism = ParallelismConfig(
        tensor_parallel_degree=2, expert_parallel_degree=2, data_parallel_shard_degree=2
    )
    model = build_model_config("Kimi-K3", parallelism=parallelism, seq_len=8192)
    optimizer = dist_muon_optimizer(
        model, muon_lr=1e-3, adamw_lr=1e-3, parallelism=parallelism
    )
    # The study's precision: fp32 master weights, gradients and optimizer
    # state; bf16 dense compute, MXFP8 routed experts (DistMoE).
    return build_param_inventory(
        model,
        optimizer_configs=optimizer.optimizers,
        master_dtype="float32",
        param_dtype="bfloat16",
        expert_precision="mxfp8",
    )


def main() -> int:
    params = kimi_k3_inventory()
    dt = Dtypes(master=DTYPE_BYTES["float32"], reduce=DTYPE_BYTES["float32"])
    fails = []

    def check(label, got, want, rel=0.006):
        ok = abs(got - want) <= rel * abs(want)
        fails.extend([] if ok else [label])
        unit, div = ("TB", 1e12) if want >= 1e12 else ("GB", 1e9)
        print(
            f"  {'ok  ' if ok else 'FAIL'} {label:<58} {got / div:9.3f} {unit}"
            f"   (post: {want / div:g} {unit})"
        )

    n = sum(p.numel for p in params)
    experts = sum(p.numel for p in params if p.is_expert)
    print(f"Kimi K3: {n / 1e9:,.0f}B parameters, routed experts {experts / n:.1%}")
    check("parameters", n * 1e3, 2779e12)  # in B -> printed as "TB" scale
    one = MeshShape(1)
    whole = weight_footprint(params, one, zero=3, dtypes=dt)
    check("persistent state (no sharding)", whole.persistent, 33.4e12)

    print("\nZeRO over 512 GPUs (persistent + working set per GPU)")
    mesh = MeshShape(NUM_GPUS)
    z = {k: weight_footprint(params, mesh, zero=k, dtypes=dt) for k in (1, 2, 3)}
    check("ZeRO-1", z[1].total, 14.0e12)
    check("ZeRO-2", z[2].total, 3.15e12)
    check("ZeRO-3 / FSDP", z[3].total, 378e9)
    check("FSDP working-set floor", z[3].working, 304e9)
    check("  of which fp32 gradients", z[3].grads_in_flight, 242e9)
    check("  of which MXFP8 compute weights", z[3].compute_weights, 61.8e9)

    print("\nFSDP + EP 64")
    m = MeshShape(NUM_GPUS, ep=64)
    f = weight_footprint(params, m, zero=3, dtypes=dt)
    # The post takes two MoE layers in flight; the generic walk also counts the
    # embedding and the dense layer 0 as FSDP units, and that pair holds the
    # most gradients.
    moe = weight_footprint(params, m, zero=3, dtypes=dt, units=range(1, 93))
    check("working set (two MoE layers, as the post)", moe.working, 12.2e9)
    check("persistent + working set (as the post)", f.persistent + moe.working, 86.5e9)
    print(
        f"       generic: working set {f.working / 1e9:.1f} GB (embedding + layer 0),"
        f" total {f.total / 1e9:.1f} GB"
    )

    print("\nZeRO-1 + EP (no PP)")
    z1 = weight_footprint(params, MeshShape(NUM_GPUS, ep=64), zero=1, dtypes=dt)
    check("ZeRO-1 + EP 64: compute weights", z1.compute_weights, 156e9)
    check("ZeRO-1 + EP 64: gradients", z1.grads_in_flight, 397e9)
    check("ZeRO-1 + EP 64: total", z1.total, 603e9)
    experts_only = [p for p in params if p.is_expert]
    for ep, want in ((64, 262e9), (128, 156e9)):
        # what TP cannot shrink: master weights, optimizer state, and the
        # experts' gradients and compute weights
        m = MeshShape(NUM_GPUS, ep=ep)
        a = weight_footprint(params, m, zero=1, dtypes=dt)
        e = weight_footprint(experts_only, m, zero=1, dtypes=dt)
        check(
            f"ZeRO-1 + EP {ep}: part TP cannot touch",
            a.master + a.optimizer + e.working,
            want,
        )
        fits = [
            tp
            for tp in (1, 2, 4, 8)
            if weight_footprint(
                params, MeshShape(NUM_GPUS, ep=ep, tp=tp), zero=1, dtypes=dt
            ).total
            < GPU_BYTES
        ]
        print(f"       TP degrees that fit: {fits or 'none'}")
        if ep == 64:
            check(
                "ZeRO-1 + EP 64: margin",
                GPU_BYTES - (a.master + a.optimizer + e.working),
                25.7e9,
                rel=0.03,
            )
            fails.extend(["EP 64 TP fit"] if fits else [])
        else:
            fails.extend([] if fits == [4, 8] else ["EP 128 TP fit"])

    print("\nZeRO-1 + PP 8 + EP 64, first stage")
    # The post's stage: 12 KDA + MoE layers (ceil(93 / 8)), without the
    # embedding. pipeline_stages() gives the real assignment.
    kda_layers = [i for i in range(1, 93) if i % 4 != 3][:12]
    s = weight_footprint(
        params, MeshShape(NUM_GPUS, pp=8, ep=64), zero=1, dtypes=dt, units=kda_layers
    )
    check("compute weights", s.compute_weights, 21e9, rel=0.03)
    check("gradients", s.grads_in_flight, 53e9, rel=0.03)

    print("\nall checks passed" if not fails else f"\nFAILED: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
