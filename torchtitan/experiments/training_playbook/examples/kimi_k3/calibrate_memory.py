# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Fit memory_model.Coeffs on the 512-GB300 climb's real per-rank peaks
(PyTorch peak reserved), and print each run's
error. Pass a context (e.g. 64K) to leave it out of the fit and report the
held-out error.

    python -m torchtitan.experiments.training_playbook.examples.kimi_k3.calibrate_memory [64K]

Held out of the fit: main's recipe (compiled fp32 attention residual, which
saves more than the Triton one every other run uses), KDA-45 and the 8K VPP4
OOM (checks), and the 1M Megatron layout (TP 4 needed DistMuon's TP layouts
from PR #5678, unmerged at the time).
"""

import sys

import numpy as np

from torchtitan.experiments.training_playbook.examples.kimi_k3 import memory_model as M
from torchtitan.experiments.training_playbook.examples.kimi_k3.memory_model import (
    Coeffs,
    GIB,
    LayerKeep,
    MemConfig,
    MLA_LAYERS,
)

N = 93
T = 33554432
KDA = [i for i in range(N) if i not in MLA_LAYERS]
MLA = sorted(MLA_LAYERS)


def pol(proj="recompute", ffn="recompute", core="recompute", moe="gpu", over=None):
    base = LayerKeep(core=core, proj=proj, ffn=ffn, moe=moe)
    out = [base] * N
    for layers, kw in over or []:
        for i in layers:
            d = dict(core=out[i].core, proj=out[i].proj, ffn=out[i].ffn, moe=out[i].moe)
            d.update(kw)
            out[i] = LayerKeep(**d)
    return tuple(out)


def split_from_lasts(lasts):
    out, prev = [], -1
    for l in lasts:
        out.append(l - prev)
        prev = l
    return tuple(out)


# (name, MemConfig, {rank: peak GiB} or {"max": peak}, include_in_fit)
RUNS = []


def run(name, cfg, peaks, fit=True):
    RUNS.append((name, cfg, peaks, fit))


r8 = lambda *v: dict(enumerate(v))
# ---- 4K / 8K PP8 (16.78M tokens/update)
run(
    "4K main PP8 full",
    MemConfig(
        moe_capacity_ptrs=False,
        seq_len=4096,
        global_tokens=T // 2,
        pp=8,
        dense_mxfp8=False,
        layers=None,
    ),
    r8(162.4, 151.8, 148.8, 145.6, 141.6, 137.1, 132.4, 131.7),
    fit=False,
)
run(
    "8K main PP8 full",
    MemConfig(
        moe_capacity_ptrs=False,
        seq_len=8192,
        global_tokens=T // 2,
        pp=8,
        dense_mxfp8=False,
        layers=None,
    ),
    r8(198.4, 190.8, 184.7, 178.0, 170.9, 162.1, 152.8, 144.8),
    fit=False,
)
run(
    "4K PP8v2 saveffn bf16",
    MemConfig(
        moe_capacity_ptrs=False,
        seq_len=4096,
        global_tokens=T // 2,
        pp=8,
        v=2,
        dense_mxfp8=False,
        layers=pol(ffn="gpu"),
    ),
    r8(177.5, 175.3, 171.2, 166.9, 163.8, 158.3, 153.8, 136.5),
)
run(
    "4K PP8v2 offp saveffn mx",
    MemConfig(
        moe_capacity_ptrs=False,
        seq_len=4096,
        global_tokens=T // 2,
        pp=8,
        v=2,
        layers=pol(proj="host", ffn="gpu"),
    ),
    r8(178.3, 173.5, 171.5, 164.8, 162.7, 155.7, 151.4, 133.6),
)
run(
    "4K PP8v4 offp saveffn bf16",
    MemConfig(
        moe_capacity_ptrs=False,
        seq_len=4096,
        global_tokens=T // 2,
        pp=8,
        v=4,
        dense_mxfp8=False,
        layers=pol(proj="host", ffn="gpu"),
    ),
    r8(182.1, 175.3, 173.2, 173.7, 177.5, 166.4, 163.9, 151.9),
)
run(
    "8K PP8v2 saveffn mx",
    MemConfig(
        moe_capacity_ptrs=False,
        seq_len=8192,
        global_tokens=T // 2,
        pp=8,
        v=2,
        layers=pol(ffn="gpu"),
    ),
    r8(243.0, 233.8, 228.3, 215.5, 211.9, 197.9, 192.0, 165.2),
)
run(
    "8K PP8v4 saveffn mx (OOM)",
    MemConfig(
        moe_capacity_ptrs=False,
        seq_len=8192,
        global_tokens=T // 2,
        pp=8,
        v=4,
        layers=pol(ffn="gpu"),
    ),
    {0: 236.0 + 12.0},
    fit=False,
)
run(
    "4K PP8v2 late savecore",
    MemConfig(
        moe_capacity_ptrs=False,
        seq_len=4096,
        global_tokens=T // 2,
        pp=8,
        v=2,
        layers=pol(proj="host", ffn="gpu", over=[(range(71, 93), dict(core="gpu"))]),
    ),
    r8(178.3, 173.5, 171.5, 164.8, 193.9, 181.7, 163.3, 134.0),
)
# ---- 4K PP4 (33.55M)
run(
    "4K PP4v2 off proj+ffn",
    MemConfig(
        moe_capacity_ptrs=False,
        seq_len=4096,
        global_tokens=T,
        pp=4,
        v=2,
        layers=pol(proj="host", ffn="host"),
    ),
    r8(225.5, 222.1, 216.2, 201.7),
)
lasts4 = split_from_lasts([10, 22, 34, 46, 58, 70, 82, 92])
run(
    "4K PP4v2 lastgpu savecore",
    MemConfig(
        moe_capacity_ptrs=False,
        seq_len=4096,
        global_tokens=T,
        pp=4,
        v=2,
        layer_split=lasts4,
        chunk_last_gpu=True,
        layers=pol(proj="host", ffn="host", over=[(range(79, 93), dict(core="gpu"))]),
    ),
    r8(232.7, 227.5, 228.5, 208.0),
)
# ---- 16K
run(
    "16K PP4v2 CP4",
    MemConfig(
        moe_capacity_ptrs=False,
        seq_len=16384,
        global_tokens=T,
        pp=4,
        v=2,
        cp=4,
        chunk_last_gpu=True,
        layers=pol(proj="host", ffn="host", over=[(range(80, 93), dict(core="gpu"))]),
    ),
    {"max": 240.4},
)
kda_r = KDA
run(
    "16K PP1 B",
    MemConfig(
        moe_capacity_ptrs=False,
        seq_len=16384,
        global_tokens=T,
        ulysses=False,
        layers=pol(
            moe="host",
            over=[
                (MLA, dict(proj="host")),
                (kda_r[:27], {}),
                (kda_r[27:39], dict(proj="host")),
                (kda_r[39:], dict(proj="gpu")),
            ],
        ),
    ),
    {0: 209.7},
)
run(
    "16K PP1 kda40",
    MemConfig(
        moe_capacity_ptrs=False,
        seq_len=16384,
        global_tokens=T,
        ulysses=False,
        layers=pol(
            moe="host",
            over=[
                (MLA, dict(proj="host")),
                (kda_r[17:29], dict(proj="host")),
                (kda_r[29:], dict(proj="gpu")),
            ],
        ),
    ),
    {0: 230.8},
)
run(
    "16K PP1 kda45",
    MemConfig(
        moe_capacity_ptrs=False,
        seq_len=16384,
        global_tokens=T,
        ulysses=False,
        layers=pol(
            moe="host",
            over=[
                (MLA, dict(proj="host")),
                (kda_r[12:24], dict(proj="host")),
                (kda_r[24:], dict(proj="gpu")),
            ],
        ),
    ),
    {0: 240.0},
    fit=False,
)
# ---- 64K
split_a = (12,) * 7 + (9,)
run(
    "64K PP4v2 CP16 A",
    MemConfig(
        moe_capacity_ptrs=False,
        seq_len=65536,
        global_tokens=T,
        pp=4,
        v=2,
        cp=16,
        layer_split=split_a,
        chunk_last_gpu=True,
        layers=pol(proj="host", ffn="host", over=[(range(80, 93), dict(core="gpu"))]),
    ),
    r8(240.7, 226.4, 231.1, 202.1),
)
split_c = (6,) * 15 + (3,)
run(
    "64K PP8v2 CP8 C2b",
    MemConfig(
        moe_capacity_ptrs=False,
        seq_len=65536,
        global_tokens=T,
        pp=8,
        v=2,
        cp=8,
        layer_split=split_c,
        chunk_last_gpu=True,
        layers=pol(proj="host", over=[(range(80, 93), dict(core="gpu"))]),
    ),
    r8(220.5, 202.6, 208.3, 190.1, 197.8, 217.4, 215.1, 146.5),
)
split_b = (6,) * 9 + (5,) + (6,) * 5 + (4,)
cand_mla = [15, 59, 63, 19, 67, 27, 71, 75, 31, 79, 39, 43]
run(
    "64K PP8v2 CP8 best",
    MemConfig(
        moe_capacity_ptrs=False,
        seq_len=65536,
        global_tokens=T,
        pp=8,
        v=2,
        cp=8,
        layer_split=split_b,
        chunk_last_gpu=True,
        layers=pol(
            proj="host",
            over=[(range(80, 93), dict(core="gpu")), (cand_mla, dict(core="gpu"))],
        ),
    ),
    r8(220.7, 193.3, 234.2, 210.2, 218.2, 223.3, 218.5, 164.8),
)
# ---- 256K (PP1)
run(
    "256K PP1 CP32 A",
    MemConfig(
        moe_capacity_ptrs=False,
        seq_len=262144,
        global_tokens=T,
        cp=32,
        layers=pol(moe="host", over=[(MLA, dict(core="gpu"))]),
    ),
    {0: 141.2},
)
run(
    "256K PP1 CP16 B",
    MemConfig(
        moe_capacity_ptrs=False,
        seq_len=262144,
        global_tokens=T,
        cp=16,
        layers=pol(
            moe="host",
            over=[(MLA[:12], dict(core="host")), (MLA[12:], dict(core="gpu"))],
        ),
    ),
    {0: 170.8},
)
best1m = [
    (MLA[-1:], dict(core="gpu")),
    ([MLA[0], MLA[3], MLA[7], MLA[11], MLA[15], MLA[19]], {}),
    (
        [
            m
            for m in MLA[:-1]
            if m not in (MLA[0], MLA[3], MLA[7], MLA[11], MLA[15], MLA[19])
        ],
        dict(core="host"),
    ),
]
run(
    "256K PP1 CP8 D",
    MemConfig(
        moe_capacity_ptrs=False,
        seq_len=262144,
        global_tokens=T,
        cp=8,
        layers=pol(moe="host", over=best1m),
    ),
    {0: 216.0},
)
# ---- 1M
run(
    "1M D2 a2a full",
    MemConfig(
        moe_capacity_ptrs=False,
        seq_len=2**20,
        global_tokens=T,
        cp=32,
        moe_path="a2a",
        cuda_graphs=False,
        layers=None,
    ),
    {0: 202.8},
)
run(
    "1M a2a savemla4",
    MemConfig(
        moe_capacity_ptrs=False,
        seq_len=2**20,
        global_tokens=T,
        cp=32,
        moe_path="a2a",
        cuda_graphs=False,
        layers=pol(over=[([3, 27, 51, 75], dict(core="gpu"))]),
    ),
    {0: 220.0},
)
run(
    "1M a2a offmla19",
    MemConfig(
        moe_capacity_ptrs=False,
        seq_len=2**20,
        global_tokens=T,
        cp=32,
        moe_path="a2a",
        cuda_graphs=False,
        layers=pol(
            over=[
                ([3, 27, 51, 75, 91], dict(core="gpu")),
                ([m for m in MLA if m not in (3, 27, 51, 75, 91)], dict(core="host")),
            ]
        ),
    ),
    {0: 225.7},
)
run(
    "1M a2a TP2 CP16 savemla4",
    MemConfig(
        moe_capacity_ptrs=False,
        seq_len=2**20,
        global_tokens=T,
        cp=16,
        tp=2,
        moe_path="a2a",
        cuda_graphs=False,
        layers=pol(over=[([3, 27, 51, 75], dict(core="gpu"))]),
    ),
    {0: 217.0},
)
run(
    "1M dist best",
    MemConfig(
        moe_capacity_ptrs=False,
        seq_len=2**20,
        global_tokens=T,
        cp=32,
        cuda_graphs=False,
        layers=pol(moe="host", over=best1m),
    ),
    {0: 216.1},
)
run(
    "1M megatron TP4 PP4 eager",
    MemConfig(
        moe_capacity_ptrs=False,
        seq_len=2**20,
        global_tokens=T,
        pp=4,
        cp=32,
        tp=4,
        ulysses=False,
        layer_split=(23, 24, 24, 22),
        layers=None,
    ),
    r8(254.5, 250.1, 236.6, 210.8),
    fit=False,
)


def points(k):
    out = []
    for name, c, peaks, fit in RUNS:
        for r, meas in peaks.items():
            ranks = range(c.pp) if r == "max" else [r]
            best = None
            for rr in ranks:
                p = M.rank_peak(c, rr, k)
                if best is None or p["total"] > best[1]["total"]:
                    best = (rr, p)
            rr, p = best
            t = c.local_tokens
            # features for the free coefficients
            q = c.pp * c.v
            ch = M.chunks(c)
            per = [M.chunk_bytes(c, ch[s], k) for s in range(q)]
            live = M.live_at_peak(
                c.pp, c.v, c.num_microbatches, rr, tuple(round(g) for g, _ in per)
            )
            moe_live = (
                sum(n * sum(1 for i in ch[s] if i > 0 and c.keep(i).moe == "gpu")
                    for s, n in live.items()) * t
                if c.moe_path == "dist_moe"
                else 0.0
            )  # fmt: skip
            known = (
                p["weights"] + p["activations"] - k.moe_state_bpt * moe_live + p["loss"]
            )
            feats = [
                moe_live,
                t if c.moe_path == "dist_moe" else 0.0,
                p["working"] / max(k.work_layers, 1e-9),
                1.0,
                p["weights_working"],
            ]
            out.append(
                dict(
                    name=name,
                    rank=rr,
                    meas=meas * GIB,
                    known=known,
                    feats=feats,
                    fit=fit,
                    parts=p,
                )
            )
    return out


EXCLUDE = sys.argv[1] if __name__ == "__main__" and len(sys.argv) > 1 else None


def fit(k):
    pts = points(k)
    use = [
        p
        for p in pts
        if p["fit"] and not (EXCLUDE and p["name"].startswith(EXCLUDE + " "))
    ]
    A = np.array([p["feats"] for p in use])
    y = np.array([p["meas"] - p["known"] for p in use])
    # bounded: all coefficients >= 0 (nnls)
    from scipy.optimize import nnls

    x, _ = nnls(A, y)
    return x, pts


def main() -> None:
    global k
    k = Coeffs()
    for it in range(3):
        x, pts = fit(k)
        k = Coeffs(
            moe_state_bpt=x[0],
            moe_buf_bpt=x[1],
            work_layers=x[2],
            const=x[3],
            weights_working_mult=x[4],
        )
    print(
        f"coeffs: moe_state {x[0]:.0f} B/token/layer, moe_buf {x[1]:.0f} B/token, "
        f"work_layers {x[2]:.2f}, const {x[3] / GIB:.1f} GiB, weights_working x{x[4]:.3f}"
    )
    pts = points(k)
    errs = []
    cur = None
    for p in pts:
        pred = p["known"] + sum(
            a * b
            for a, b in zip(
                [
                    k.moe_state_bpt,
                    k.moe_buf_bpt,
                    k.work_layers,
                    k.const,
                    k.weights_working_mult,
                ],
                p["feats"],
            )
        )
        e = (pred - p["meas"]) / GIB
        if p["fit"]:
            errs.append(e)
        if p["name"] != cur:
            cur = p["name"]
            print(f"\n{cur}{'' if p['fit'] else '  (held out)'}")
        pp = p["parts"]
        print(
            f"  r{p['rank']}: meas {p['meas'] / GIB:6.1f} pred {pred / GIB:6.1f} err {e:+6.1f}  "
            f"[w {pp['weights'] / GIB:5.1f} act {pp['activations'] / GIB:5.1f} host {pp['host'] / GIB:5.1f}]"
        )
    errs = np.array(errs)
    if EXCLUDE:
        ex = [
            (
                (
                    p["known"]
                    + sum(
                        a * b
                        for a, b in zip(
                            [
                                k.moe_state_bpt,
                                k.moe_buf_bpt,
                                k.work_layers,
                                k.const,
                                k.weights_working_mult,
                            ],
                            p["feats"],
                        )
                    )
                )
                - p["meas"]
            )
            / GIB
            for p in pts
            if p["fit"] and p["name"].startswith(EXCLUDE + " ")
        ]
        ex = np.array(ex)
        print(
            f"HELD-OUT {EXCLUDE}: n {len(ex)}, mean abs {np.abs(ex).mean():.1f}, "
            f"mean {ex.mean():+.1f}, max {np.abs(ex).max():.1f}"
        )
    print(
        f"\nfit points {len(errs)}: mean abs err {np.abs(errs).mean():.1f} GiB, "
        f"rms {np.sqrt((errs ** 2).mean()):.1f}, max {np.abs(errs).max():.1f}"
    )


if __name__ == "__main__":
    main()
