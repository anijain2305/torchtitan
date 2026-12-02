# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Playbook step 4: enumerate parallelism configs, keep the ones that fit,
rank them by predicted step time.

The enumerator covers what TorchTitan runs: FSDP (ZeRO-3) without PP, ZeRO-1
under PP (1F1B or Interleaved 1F1B), CP and TP inside a stage, EP carved from
the stage's GPUs, and several sequences per microbatch. A model plugs in two
functions:

- ``fit(candidate) -> FitResult``: the memory model (step 1 + 2), which picks
  the candidate's remat / offload setting or reports that nothing fits;
- ``step(candidate, fit) -> dict``: the latency model (step 3), with at least
  ``step`` (seconds) and ``split`` (seconds by category).
"""

import json
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass

from torchtitan.experiments.training_playbook.memory.fit import FitResult


@dataclass(frozen=True, slots=True)
class Candidate:
    """A parallelism config before its remat / offload setting is chosen."""

    num_gpus: int
    seq_len: int
    global_tokens: int
    pp: int = 1
    v: int = 1
    cp: int = 1
    tp: int = 1
    ep: int = 1
    rows: int = 1  # sequences per microbatch

    @property
    def stage_gpus(self) -> int:
        return self.num_gpus // self.pp

    @property
    def dp(self) -> int:
        return self.stage_gpus // (self.cp * self.tp)

    @property
    def num_microbatches(self) -> int:
        """Microbatches per pipeline (per data-parallel rank) per step."""
        return self.global_tokens // (self.rows * self.seq_len) // self.dp

    @property
    def label(self) -> str:
        parts = [f"FSDP {self.stage_gpus // self.tp}" if self.pp == 1 else
                 f"PP {self.pp}" + (f" v={self.v}" if self.v > 1 else " 1F1B")]  # fmt: skip
        parts.append(f"EP {self.ep}")
        parts += [f"CP {self.cp}"] if self.cp > 1 else []
        parts += [f"TP {self.tp}"] if self.tp > 1 else []
        parts += [f"{self.rows} seq/mb"] if self.rows > 1 else []
        return ", ".join(parts)


def _pow2(lo: int, hi: int) -> list[int]:
    out, x = [], lo
    while x <= hi:
        out.append(x)
        x *= 2
    return out


def enumerate_candidates(
    *,
    num_gpus: int,
    seq_len: int,
    global_tokens: int,
    num_layers: int,
    num_experts: int,
    nvlink_domain: int,
    pp_degrees: Iterable[int] | None = None,
    vpp_degrees: Iterable[int] = (1, 2, 4),
    cp_degrees: Iterable[int] = (1, 2, 4, 8),
    tp_degrees: Iterable[int] = (1, 2, 4, 8),
    max_split: int = 8,
    rows: Iterable[int] = (1, 2),
    min_layers_per_chunk: int = 1,
) -> list[Candidate]:
    """Every runnable config of the search space.

    Constraints: degrees are powers of two; CP x TP <= ``max_split`` stays
    inside an NVLink domain; EP divides the stage and the experts, and is at
    least the stage's NVLink share (``min(stage, domain)``, smaller EP only
    adds FSDP traffic over the NICs) -- at most the stage; a pipeline has at
    least ``pp`` microbatches (a multiple of ``pp`` when interleaved); every
    virtual stage holds at least ``min_layers_per_chunk`` layers; the step's
    sequences split evenly over the data-parallel ranks.
    """
    if pp_degrees is None:
        pp_degrees = [p for p in _pow2(1, 64) if num_gpus % p == 0]
    out = []
    sequences = global_tokens // seq_len
    for pp in pp_degrees:
        if num_gpus % pp:
            continue
        stage = num_gpus // pp
        for v in vpp_degrees if pp > 1 else (1,):
            if num_layers // (pp * v) < min_layers_per_chunk:
                continue
            for cp in cp_degrees:
                for tp in tp_degrees:
                    if cp * tp > max_split or stage % (cp * tp) or seq_len % (cp * tp):
                        continue
                    for r in rows:
                        dp = stage // (cp * tp)
                        if sequences % (r * dp):
                            continue
                        m = sequences // (r * dp)
                        if pp > 1 and (m < pp or (v > 1 and m % pp)):
                            continue
                        lo = min(stage, nvlink_domain)
                        for ep in _pow2(lo, stage):
                            if num_experts % ep == 0:
                                out.append(Candidate(num_gpus, seq_len, global_tokens,
                                                     pp, v, cp, tp, ep, r))  # fmt: skip
    return out


@dataclass(frozen=True)
class Ranked:
    candidate: Candidate
    fit: FitResult
    step_s: float
    split: dict
    detail: dict


def search(
    candidates: Iterable[Candidate],
    *,
    fit: Callable[[Candidate], FitResult | None],
    step: Callable[[Candidate, FitResult], dict],
) -> list[Ranked]:
    """Fit every candidate, time the ones that fit, rank by step time."""
    out = []
    for c in candidates:
        g = fit(c)
        if g is None or g.pick is None:
            continue
        r = step(c, g)
        out.append(Ranked(c, g, r["step"], r["split"], r.get("detail", {})))
    return sorted(out, key=lambda r: r.step_s)


def report(ranked: list[Ranked], *, top: int = 20, label_fit=None) -> str:
    """Text table of the top configs."""
    if not ranked:
        return "no config fits"
    c0 = ranked[0].candidate
    lines = [
        f"{c0.num_gpus} GPUs, {c0.seq_len:,}-token sequences, {c0.global_tokens:,} tokens per step:"
        f" {len(ranked)} configs fit",
        f"{'rank':>4}  {'config':<38} {'setting':<46} {'step s':>7} {'tok/s/GPU':>9}"
        f" {'compute':>8} {'exposed':>8} {'penalty':>8} {'pipeline':>8}",
    ]
    for i, r in enumerate(ranked[:top]):
        c, s = r.candidate, r.split
        tok = c.global_tokens / c.num_gpus / r.step_s
        setting = label_fit(r.fit) if label_fit else str(r.fit.pick)
        lines.append(
            f"{i + 1:>4}  {c.label:<38} {setting:<46} {r.step_s:7.2f} {tok:9.0f}"
            f" {s['compute']:8.2f} {s['exposed']:8.2f} {s['penalty']:8.2f} {s['pipeline']:8.2f}"
        )
    return "\n".join(lines)


def to_json(ranked: list[Ranked]) -> str:
    return json.dumps(
        [
            dict(
                asdict(r.candidate),
                label=r.candidate.label,
                pick=r.fit.pick,
                buyback=r.fit.buyback,
                offload=r.fit.offload,
                peak_bytes=r.fit.final,
                step_s=r.step_s,
                split=r.split,
            )  # fmt: skip
            for r in ranked
        ],
        indent=1,
    )
