# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""The latency model against real 512-GPU Kimi K3 runs.

GB200 runs (the post's check): 512 GPUs, 16.78M tokens per step, fp32 master
weights, gradients and optimizer state, bf16 dense GEMMs, full remat,
DistMoE with forced-balanced routing, CUDA graphs. The model takes them as is
(no compute_scale, ideal pipeline), as in the post.

GB300 runs: the 512-GB300 climb from 4K to 1M (the 512-GB300 climb log,
"Kimi K3 on 512 GB300: perf climb"; median of updates 8-12, forced routing,
CUDA graphs, DistMuon). Each run's per-layer save / offload policy is mapped
to the model's closest setting:

- remat: "full"; "attn" when the dense linears' inputs are saved (on GPU or
  offloaded) and core attention recomputed; "none" when core attention is
  saved or offloaded too;
- dense_keep: which dense linears are saved: attention projections and
  feed-forward 1.0, feed-forward only 0.3, projections only 0.7 (their
  shares of a layer's dense forward GEMM time);
- DistMoE "saved state offloaded" is its dispatch input: the kernel still
  recomputes its intermediates (moe_keep 0); "slot factor" s is moe_keep s;
- runtime "pre": before 32 hardware queues and the P2P coalescing fix
  (about 10 ms of exposed PP time per chunk-microbatch, from the 4K run's
  trace); "post": after (the cluster file's 3.9 ms, from the 64K trace);
  "main": "pre" with main's recipe, before the fused Triton attention
  residuals.

compute_scale comes from the nearest measured context, as in ``explore``.
Within a context the layouts below were run with the same features, so the
rank correlation per context is the check that matters for picking a layout.
Repeats of one recipe differ by up to 5% (4K best: 1,850 and 1,754).

    python -m torchtitan.experiments.training_playbook.examples.kimi_k3.validate_runs
"""

from torchtitan.experiments.training_playbook.examples.kimi_k3.costs import KimiK3Costs
from torchtitan.experiments.training_playbook.examples.kimi_k3.explore import (
    nearest_context,
)
from torchtitan.experiments.training_playbook.examples.kimi_k3.rank import KimiK3Ranking
from torchtitan.experiments.training_playbook.latency.step import (
    LayerPolicy,
    StepConfig,
    StepModel,
)
from torchtitan.experiments.training_playbook.validate import report, RunComparison

GPUS, K = 512, 1024
T16, T33 = 16 * 2**20, 32 * 2**20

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

F, A, N = "full", "attn", "none"
B, MX, LX = "bf16", "mxfp8", "mxfp8_latent"
_MLA_BALANCED = (6,) * 9 + (5,) + (6,) * 5 + (4,)

# context group, name, seq, tokens, pp, v, cp, tp, rows, remat, dense_keep,
# offload, moe_keep, dense precision, expert precision, runtime, layer split,
# measured tokens/s/GPU
GB300_RUNS = [
    ("4K, 16.78M", "PP8 v1, main's recipe", 4 * K, T16, 8, 1, 1, 1, 1, F, 1.0, 0, 0, B, MX, "main", None, 1187),
    ("4K, 16.78M", "PP8 v1, dense MXFP8", 4 * K, T16, 8, 1, 1, 1, 1, F, 1.0, 0, 0, MX, MX, "main", None, 1319),
    ("4K, 16.78M", "PP8 v1, offload projections", 4 * K, T16, 8, 1, 1, 1, 1, A, 0.7, 1, 0, B, MX, "main", None, 1230),
    ("4K, 16.78M", "PP8 v2, save FFN", 4 * K, T16, 8, 2, 1, 1, 1, A, 0.3, 0, 0, B, MX, "pre", None, 1341),
    ("4K, 16.78M", "PP8 v2, offload proj + save FFN", 4 * K, T16, 8, 2, 1, 1, 1, A, 1.0, 1, 0, B, MX, "pre", None, 1393),
    ("4K, 16.78M", "PP8 v4, offload proj + save FFN", 4 * K, T16, 8, 4, 1, 1, 1, A, 1.0, 1, 0, B, MX, "pre", None, 1383),
    ("4K, 16.78M", "PP8 v2, + dense MXFP8", 4 * K, T16, 8, 2, 1, 1, 1, A, 1.0, 1, 0, MX, MX, "pre", None, 1532),
    ("4K, 16.78M", "PP8 v2, + DistMoE slot factor 0.3", 4 * K, T16, 8, 2, 1, 1, 1, A, 1.0, 1, 0.3, MX, MX, "pre", None, 1501),
    ("4K, 16.78M", "PP8 v2, 2 rows, save FFN, MXFP8", 4 * K, T16, 8, 2, 1, 1, 2, A, 0.3, 0, 0, MX, MX, "pre", None, 1601),
    ("4K, 33.55M", "PP8 v2, 128 x 4K, offload proj + FFN", 4 * K, T33, 8, 2, 1, 1, 1, A, 1.0, 1, 0, MX, MX, "pre", None, 1631),
    ("4K, 33.55M", "PP8 v2, 2 rows, save FFN", 4 * K, T33, 8, 2, 1, 1, 2, A, 0.3, 0, 0, MX, MX, "pre", None, 1739),
    ("4K, 33.55M", "PP4 v2, offload proj + FFN", 4 * K, T33, 4, 2, 1, 1, 1, A, 1.0, 1, 0, MX, MX, "pre", None, 1786),
    ("8K, 16.78M", "PP8 v1, main's recipe", 8 * K, T16, 8, 1, 1, 1, 1, F, 1.0, 0, 0, B, MX, "main", None, 1064),
    ("8K, 16.78M", "PP8 v2, save FFN, MXFP8", 8 * K, T16, 8, 2, 1, 1, 1, A, 0.3, 0, 0, MX, MX, "pre", None, 1546),
    ("16K", "PP4 v2 CP4 (S1)", 16 * K, T33, 4, 2, 4, 1, 1, A, 1.0, 1, 0, LX, MX, "post", None, 1609),
    ("16K", "PP4 v4 CP4 (R3)", 16 * K, T33, 4, 4, 4, 1, 1, A, 1.0, 1, 0, LX, MX, "post", None, 1603),
    ("16K", "PP8 v4 CP4 (R2)", 16 * K, T33, 8, 4, 4, 1, 1, A, 1.0, 1, 0, LX, MX, "post", None, 1592),
    ("16K", "PP1 CP1 (R1b)", 16 * K, T33, 1, 1, 1, 1, 1, A, 1.0, 1, 0, LX, MX, "post", None, 1615),
    ("64K", "PP4 v2 CP16 (A + fixes)", 64 * K, T33, 4, 2, 16, 1, 1, A, 1.0, 1, 0, LX, MX, "post", None, 1327),
    ("64K", "PP4 v4 CP16 (A-VPP4)", 64 * K, T33, 4, 4, 16, 1, 1, A, 1.0, 1, 0, LX, MX, "post", None, 1332),
    ("64K", "PP8 v2 CP8, MLA-balanced (C2b + P2P fix)", 64 * K, T33, 8, 2, 8, 1, 1, A, 0.7, 1, 0, MX, MX, "post",
     _MLA_BALANCED, 1329),
    ("256K", "PP1 CP32 (A)", 256 * K, T33, 1, 1, 32, 1, 1, N, 1.0, 1, 0, LX, MX, "post", None, 762),
    ("256K", "PP1 CP16 (B)", 256 * K, T33, 1, 1, 16, 1, 1, N, 1.0, 1, 0, LX, MX, "post", None, 892),
    ("256K", "PP1 CP8 (D, rank skew in its collectives)", 256 * K, T33, 1, 1, 8, 1, 1, N, 1.0, 1, 0, LX, MX, "post",
     None, 717),
    ("256K", "PP8 v2 CP32 (E2)", 256 * K, T33, 8, 2, 32, 1, 1, N, 1.0, 1, 0, LX, MX, "post", None, 780),
    ("1M", "PP1 CP32, full remat, Flex MLA (D2)", 1024 * K, T33, 1, 1, 32, 1, 1, F, 1.0, 0, 0, B, B, "post", None, 255),
    ("1M", "PP1 CP32, full remat, FA4 varlen (D3-4)", 1024 * K, T33, 1, 1, 32, 1, 1, F, 1.0, 0, 0, B, B, "post", None,
     294),
    ("1M", "TP2 CP16, full remat, FA4 varlen", 1024 * K, T33, 1, 1, 16, 2, 1, F, 1.0, 0, 0, B, B, "post", None, 291),
    ("1M", "PP1 CP32, MLA offload, DistMoE (best)", 1024 * K, T33, 1, 1, 32, 1, 1, N, 1.0, 1, 0, LX, MX, "post", None,
     378),
    ("1M", "TP2 CP16, the best's policy", 1024 * K, T33, 1, 1, 16, 2, 1, N, 1.0, 1, 0, LX, MX, "post", None, 372),
]  # fmt: skip
PRE_FIX_CHUNK_OVERHEAD_S = (
    0.0097  # the 4K rows2 trace: (3.02 s - the model's 1.77 s) / 128
)


def _models(rk: KimiK3Ranking) -> dict:
    params, cluster = rk.fit.params, rk.cluster
    overhead = {"pre": PRE_FIX_CHUNK_OVERHEAD_S, "post": cluster.pp_chunk_overhead_s,
                "main": PRE_FIX_CHUNK_OVERHEAD_S}  # fmt: skip
    return {
        (p, r): StepModel(
            KimiK3Costs(params, cluster, dense_precision=p, climb_traces=True,
                        triton_attnres=r != "main"),
            params, cluster, chunk_overhead_s=o,
        )
        for p in (B, MX, LX) for r, o in overhead.items()
    }  # fmt: skip


def gb300(rk: KimiK3Ranking) -> list[tuple[str, RunComparison]]:
    models = _models(rk)
    out = []
    for (grp, name, seq, tok, pp, v, cp, tp, rows, remat, dense_keep, offload,
         moe_keep, dense, experts, runtime, split, tps) in GB300_RUNS:  # fmt: skip
        c = StepConfig(
            num_gpus=GPUS, seq_len=seq, global_tokens=tok, pp=pp, v=v, cp=cp, tp=tp, ep=64,
            rows=rows, remat=remat, dense_keep=dense_keep, offload=bool(offload),
            moe_keep=moe_keep, expert_precision=experts, async_tp=True, layer_split=split,
            compute_scale=rk.compute_scale(nearest_context(seq), min(cp, 4), tp, rows),
        )  # fmt: skip
        step = models[(dense, runtime)].step(c)["step"]
        out.append((grp, RunComparison(name, tok / GPUS / tps, step)))
    return out


_MLA = sorted(set(range(3, 92, 4)) | {92})
_KDA = [i for i in range(93) if i not in _MLA]


def _policy(default: LayerPolicy | None, over: dict) -> tuple:
    return tuple(over.get(i, default) for i in range(93))


def _kda_saved(n: int) -> tuple:
    """16K PP1: the last n KDA layers keep their projections on GPU, the other
    KDA layers recompute them (feed-forward saved and offloaded); MLA layers
    save and offload their projections."""
    over = {i: LayerPolicy("attn", 1.0, True) for i in _MLA}
    over |= {i: LayerPolicy("attn", 1.0, False) if i in _KDA[-n:]
             else LayerPolicy("attn", 0.3, True) for i in _KDA}  # fmt: skip
    return _policy(None, over)


def _mla_1m(n_offloaded: int) -> tuple:
    """1M full remat with MLA core attention saved on 4 MLA layers; then layer
    92 saved and core attention offloaded on n more MLA layers."""
    over = {i: LayerPolicy("dense") for i in _MLA[-5:-1]}
    if n_offloaded:
        over[92] = LayerPolicy("none")
        rest = [i for i in _MLA if i not in over]
        over |= {i: LayerPolicy("dense", 1.0, True) for i in rest[-n_offloaded:]}
    return _policy(LayerPolicy("full"), over)


_64K = dict(seq_len=64 * K, pp=8, v=2, cp=8, remat=A, dense_keep=0.7, offload=True,
            layer_split=_MLA_BALANCED)  # fmt: skip
_64K_SAVED = {15, 59, 63, 19, 67, 27, 71, 75, 31, 79, 39, 43}  # stages 2-7's MLA blocks
_1M = dict(seq_len=1024 * K, cp=32, expert_precision=B)
_4K = dict(seq_len=4 * K, pp=4, v=2, remat=A, offload=True)
# the 4K run's last layer of each chunk (PP 4, v = 2, even split)
_4K_CHUNK_LAST = {11, 23, 35, 46, 58, 70, 82, 92}
# Policy-only steps of the climb (same layout): name, (dense precision,
# runtime, config) before and after, measured tokens/s/GPU before and after
POLICY_STEPS = [
    ("16K PP1: 10 more KDA layers' projections on GPU (KDA-40)",
     (LX, "post", dict(seq_len=16 * K, layer_policy=_kda_saved(30))),
     (LX, "post", dict(seq_len=16 * K, layer_policy=_kda_saved(40))), 1615, 1664),
    ("16K PP1: 5 more (KDA-45)", (LX, "post", dict(seq_len=16 * K, layer_policy=_kda_saved(40))),
     (LX, "post", dict(seq_len=16 * K, layer_policy=_kda_saved(45))), 1664, 1661),
    ("64K PP8: latent MXFP8 + MLA core saved on stages 2-7", (MX, "post", _64K),
     (LX, "post", dict(_64K, layer_policy=_policy(None, {
         i: LayerPolicy(N if i in _64K_SAVED else A, 0.7, True) for i in range(93)}))), 1329, 1394),
    ("1M PP1: layer 92 saved, MLA core offloaded on 10 layers", (B, "post", dict(_1M, layer_policy=_mla_1m(0))),
     (B, "post", dict(_1M, layer_policy=_mla_1m(10))), 294, 316),
    ("1M PP1: MLA core offloaded on all 19", (B, "post", dict(_1M, layer_policy=_mla_1m(10))),
     (B, "post", dict(_1M, layer_policy=_mla_1m(19))), 316, 336),
    ("4K PP4: chunk-last layers on GPU + core saved on 79-92", (MX, "pre", dict(_4K, offload_last=True)),
     (MX, "pre", dict(_4K, layer_policy=_policy(None, {
         i: LayerPolicy(N if i >= 79 else A, 1.0, i not in _4K_CHUNK_LAST) for i in range(93)}))), 1786, 1816),
]  # fmt: skip


def policy_steps(rk: KimiK3Ranking) -> list[tuple[str, float, float]]:
    """(name, measured gain, model gain) of each policy-only climb step."""
    models = _models(rk)

    def step(dense, runtime, kw):
        scale = rk.compute_scale(
            nearest_context(kw["seq_len"]), min(kw.get("cp", 1), 4), 1
        )
        c = StepConfig(num_gpus=GPUS, global_tokens=T33, ep=64, async_tp=True,
                       compute_scale=scale, **kw)  # fmt: skip
        return models[(dense, runtime)].step(c)["step"]

    return [(name, after / before - 1, step(*a) / step(*b) - 1)
            for name, a, b, before, after in POLICY_STEPS]  # fmt: skip


def main() -> int:
    rk = KimiK3Ranking()
    params, cluster = rk.fit.params, rk.cluster
    bf16 = StepModel(KimiK3Costs(params, cluster), params, cluster)

    print("GB200 runs, 512 GPUs (model: full remat)")
    runs = [
        RunComparison(
            name,
            T16 / GPUS / tps,
            bf16.step(
                StepConfig(
                    num_gpus=GPUS,
                    global_tokens=T16,
                    ep=GPUS // kw["pp"] if kw.get("pp", 1) > 1 else 64,
                    **kw,
                )
            )["step"],
        )  # fmt: skip
        for name, kw, tps in GB200_RUNS
    ]
    print(report(runs))

    print("\nGB300 climb runs, 512 GPUs")
    rows = gb300(rk)
    groups = list(dict.fromkeys(g for g, _ in rows))
    for grp in groups:
        runs = [r for g, r in rows if g == grp]
        print(f"\n{grp}")
        print(report(runs))
    err = sorted(r.error for _, r in rows)
    print(f"\nall {len(rows)} GB300 runs: model error {err[0]:+.0%} to {err[-1]:+.0%}, "
          f"median {err[len(err) // 2]:+.0%}")  # fmt: skip
    print("\nGB300 policy-only climb steps (same layout): throughput gain")
    print(f"{'step':<60} {'measured':>9} {'model':>7}")
    for name, meas, model in policy_steps(rk):
        print(f"{name:<60} {meas:+9.1%} {model:+7.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
