# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Fit the activations into what the weights leave (playbook step 2).

A config's peak per GPU for a remat setting is

    weight footprint + in-flight share x one microbatch's stash + extras

- the stash scales with the tokens per GPU (sequence x microbatch / CP / TP);
- the in-flight share is the layer-microbatches the busiest GPU holds, as a
  share of one microbatch through every layer: 1 without PP; on PP rank 0, the
  schedule's microbatches in flight x the layers of each chunk;
- extras are what a step holds beyond the weights and the stash (MoE scratch,
  the recompute working set, the loss, allocator slack); back them out of one
  measured peak.

Measured peaks override estimates wherever a run exists.

The greedy search walks a fixed ladder of states, from cheapest to most memory
saved, and picks the first that fits; leftover memory then buys back the
MoE kernel's activation buffer (DistMoE keeps its intermediates instead of
recomputing them) in 5% steps:

    nothing -> offload -> + MoE recomputes -> + recompute attention -> full remat
"""

import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

State = Literal["nothing", "off", "dm", "attn", "full"]
STATES: tuple[State, ...] = ("nothing", "off", "dm", "attn", "full")


def chunk_layers(num_layers: int, pp: int, v: int) -> float:
    """Mean layers in PP rank 0's chunks: ``num_layers`` over ``pp * v``
    virtual stages, the first ``num_layers % (pp * v)`` one layer longer;
    rank 0 runs virtual stages 0, pp, 2 pp, ..."""
    base, extra = divmod(num_layers, pp * v)
    return sum(base + (1 if r * pp < extra else 0) for r in range(v)) / v


def pp_inflight(pp: int, v: int, num_microbatches: int) -> int:
    """Chunk-microbatches PP rank 0 holds at its peak: ``pp`` with 1F1B
    (v = 1); with Interleaved 1F1B (PyTorch's ``_get_warmup_ops``),
    ``(v - 1) pp + 2 (pp - 1)`` warmup forward chunks plus the steady state's
    next forward."""
    if v == 1:
        return pp
    return min((v - 1) * pp + 2 * (pp - 1) + 1, num_microbatches * v)


def inflight_share(num_layers: int, pp: int, v: int = 1) -> float:
    """Layer-microbatches PP rank 0 holds at its peak, as a share of one
    microbatch through all ``num_layers`` layers (1.0 without PP)."""
    if pp == 1:
        return 1.0
    return pp_inflight(pp, v, 10**6) * chunk_layers(num_layers, pp, v) / num_layers


def extrapolate_stash(
    measured: Mapping[int, float], layer_types: Sequence[Hashable]
) -> float:
    """One microbatch's stash through every layer, from per-layer stashes
    measured on the first few layers (a truncated model): each layer takes the
    mean of the measured layers of its type.

    Args:
        measured: Layer index -> bytes the layer stashes.
        layer_types: One hashable type key per layer of the full model (e.g.
            attention and feed-forward kinds).
    """
    by_type: dict[Hashable, list[float]] = {}
    for i, b in measured.items():
        by_type.setdefault(layer_types[i], []).append(b)
    missing = {t for t in layer_types if t not in by_type}
    if missing:
        raise ValueError(f"no measured layer of type {missing}")
    return sum(sum(by_type[t]) / len(by_type[t]) for t in layer_types)


@dataclass(frozen=True, slots=True)
class FitState:
    name: State
    peak: float  # bytes per GPU
    estimated: bool = True
    note: str = ""  # why the state is skipped: "OOM" (measured), "host full"


@dataclass(frozen=True, slots=True)
class FitResult:
    states: tuple[FitState, ...]
    pick: State | None
    buyback: float  # share of the MoE kernel's buffer bought back
    final: float | None  # bytes per GPU at the pick, buy-back included
    offload: bool


@dataclass(frozen=True, slots=True)
class FitInputs:
    """Peaks (bytes per GPU) of one config.

    Attributes:
        peak_moe_recompute: Nothing rematerialized; the MoE kernel recomputes
            its intermediates.
        peak_attn: + recompute attention.
        peak_full: Full remat.
        moe_keep_bytes: What the MoE kernel's buffer adds when every MoE
            layer keeps its intermediates (in-flight share included).
        offload_bytes: What offloading moves to host memory (in-flight share
            included).
        host_bytes: Host memory one GPU can offload into.
        measured: Measured peaks that replace estimates, by state; None marks
            a run that ran out of memory.
        full_offload: Peak of full remat with the block inputs offloaded;
            replaces the full-remat state when full remat does not fit. The
            caller checks that the host holds the block inputs.
        buyback_cap: Upper bound on the buy-back (a measured run at the
            estimated buy-back ran out of memory).
    """

    peak_moe_recompute: float
    peak_attn: float
    peak_full: float
    moe_keep_bytes: float
    offload_bytes: float
    host_bytes: float
    measured: Mapping[State, float | None] = field(default_factory=dict)
    full_offload: float | None = None
    buyback_cap: float = 1.0


def greedy_fit(inputs: FitInputs, budget: float) -> FitResult:
    """Walk the states and pick the first that fits ``budget`` bytes; then
    buy back the MoE kernel's buffer with what is left, in 5% steps."""
    D, O = inputs.moe_keep_bytes, inputs.offload_bytes
    host_ok = O <= inputs.host_bytes

    def state(name: State, estimate: float) -> FitState:
        if name not in inputs.measured:
            return FitState(name, estimate)
        v = inputs.measured[name]
        return (
            FitState(name, estimate, note="OOM")
            if v is None
            else FitState(name, v, False)
        )

    states = [
        FitState("nothing", inputs.peak_moe_recompute + D),
        FitState(
            "off",
            inputs.peak_moe_recompute + D - O,
            note="" if host_ok else "host full",
        ),
    ]
    if host_ok:
        states += [
            FitState("dm", inputs.peak_moe_recompute - O),
            state("attn", inputs.peak_attn - O),
        ]
    else:
        states += [
            state("dm", inputs.peak_moe_recompute),
            state("attn", inputs.peak_attn),
        ]
    states.append(state("full", inputs.peak_full))
    block_offload = inputs.full_offload is not None and (
        bool(states[-1].note) or states[-1].peak > budget
    )
    if block_offload:
        assert inputs.full_offload is not None
        states[-1] = FitState(
            "full", inputs.full_offload, "full" not in inputs.measured
        )

    pick = final = None
    for s in states:
        if not s.note and s.peak <= budget:
            pick, final = s.name, s.peak
            break
    buyback = 0.0
    if pick in ("dm", "attn", "full") and D > 0:
        assert final is not None
        buyback = min(1.0, math.floor((budget - final) / D * 20) / 20)
        buyback = min(buyback, inputs.buyback_cap)
        final += buyback * D
    offload = (
        pick == "off"
        or (pick in ("dm", "attn") and host_ok)
        or (pick == "full" and block_offload)
    )
    return FitResult(tuple(states), pick, buyback, final, offload)
