# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Compare the latency model with measured runs: per-run error and how well
the model ranks the runs (Spearman and Kendall rank correlation). A model
used to pick configs mainly needs the ranking right; absolute errors say how
far to trust a predicted step time."""

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RunComparison:
    name: str
    measured_s: float
    model_s: float

    @property
    def error(self) -> float:
        """Model over measured, minus one (negative: the model is optimistic)."""
        return self.model_s / self.measured_s - 1


def ranks(xs: Sequence[float]) -> list[int]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0] * len(xs)
    for k, i in enumerate(order):
        out[i] = k + 1
    return out


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    ra, rb = ranks(a), ranks(b)
    n = len(a)
    return 1 - 6 * sum((x - y) ** 2 for x, y in zip(ra, rb)) / (n * (n * n - 1))


def kendall(a: Sequence[float], b: Sequence[float]) -> float:
    n, s = len(a), 0
    for i in range(n):
        for j in range(i + 1, n):
            s += 1 if (a[i] - a[j]) * (b[i] - b[j]) > 0 else -1
    return s / (n * (n - 1) / 2)


def report(runs: Sequence[RunComparison]) -> str:
    lines = [f"{'run':<60} {'measured s':>10} {'model s':>8} {'error':>6}"]
    for r in runs:
        lines.append(
            f"{r.name:<60} {r.measured_s:10.2f} {r.model_s:8.2f} {r.error:+6.0%}"
        )
    meas = [r.measured_s for r in runs]
    model = [r.model_s for r in runs]
    if len(runs) > 1:
        lines.append(
            f"step ranking: Spearman {spearman(meas, model):+.2f}, Kendall {kendall(meas, model):+.2f}"
        )
    return "\n".join(lines)
