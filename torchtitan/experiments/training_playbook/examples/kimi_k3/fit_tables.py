# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Step 2 for Kimi K3 on 512 GB300s: which configs fit, and the remat /
offload setting each one picks (the post's "What Parallelism Configs Fit").

The generic pieces (weight footprints, PP in-flight share, stash
extrapolation, greedy search) come from ``training_playbook.memory``. This
file holds the study's measurements and how they anchor each config:

- FSDP rows anchor on the config's first measured setting (fake-PG runs at
  full depth, ``bench/fit_sweep/fd_runs.json`` and the 8K / 32K ladders) and
  add stash differences from the config's 8-layer inventory
  (``bench/fit_sweep/inv_*.json``, ``bench/remat_policy_*.json``);
- PP rows: the stage's weights + the in-flight share of the stash + the
  extras, offset by measured minus modeled for the one PP run that fit
  (8K, PP 4, full remat);
- ZeRO-1 + EP 128 + TP (no PP, which TorchTitan cannot run): the activations
  of the measured FSDP + EP 64 + TP 4 config on ZeRO-1's weights.

    python -m torchtitan.experiments.training_playbook.examples.kimi_k3.fit_tables
"""

import functools
import json
from collections.abc import Callable
from pathlib import Path

from torchtitan.experiments.training_playbook.examples.kimi_k3.check_weights import (
    GPU_BYTES,
    kimi_k3_inventory,
    NUM_GPUS,
)
from torchtitan.experiments.training_playbook.latency.cluster import log_interp
from torchtitan.experiments.training_playbook.memory.fit import (
    extrapolate_stash,
    FitInputs,
    greedy_fit,
    inflight_share,
)
from torchtitan.experiments.training_playbook.memory.params import DTYPE_BYTES
from torchtitan.experiments.training_playbook.memory.weights import (
    Dtypes,
    MeshShape,
    pipeline_stages,
    weight_footprint,
)
from torchtitan.experiments.training_playbook.search import Candidate

HERE = Path(__file__).resolve().parent
BENCH = HERE / "bench"
GIB = 2**30
# Host memory per GPU on a GB300 node: two Grace CPUs with 956 GB between
# them, shared by four GPUs; an upper bound on what one GPU can offload.
HOST_BYTES_PER_GPU = 956e9 / 4
SEQ = {"8K": 8192, "32K": 32768}
DTYPES = Dtypes(master=DTYPE_BYTES["float32"], reduce=DTYPE_BYTES["float32"])

# The fit table's rows: (context, CP, TP, PP). PP 1 is FSDP 512 + EP 64; PP > 1
# is ZeRO-1 + PP with EP = the stage's GPUs.
FIT_ROWS = [
    ("8K", 1, 1, 1), ("8K", 2, 1, 1), ("8K", 4, 1, 1), ("8K", 1, 2, 1), ("8K", 1, 4, 1),
    ("8K", 1, 1, 4), ("8K", 1, 1, 8), ("8K", 1, 1, 16),
    ("32K", 1, 1, 1), ("32K", 2, 1, 1), ("32K", 4, 1, 1), ("32K", 1, 2, 1), ("32K", 1, 4, 1),
    ("32K", 2, 2, 1), ("32K", 1, 1, 4), ("32K", 1, 1, 8), ("32K", 1, 1, 16),
    ("32K", 4, 1, 8), ("32K", 4, 1, 16),
    ("8K", 2, 1, 8), ("8K", 1, 2, 8), ("8K", 2, 1, 16), ("8K", 1, 2, 16),
    ("32K", 1, 4, 8), ("32K", 1, 4, 16),
]  # fmt: skip
# Rows with larger microbatches borrow the row with the same tokens per GPU and
# the same weights: (context, CP, sequences per microbatch) -> that row. 8K with
# 2 sequences holds 16K tokens per GPU, as 32K CP 2 does.
FIT_MICROBATCH = {("8K", 1, 2): ("32K", 2, 1, 1)}
# Measured runs at the greedy pick ran out of memory; the buy-back measured to
# fit (bench/pick_sweep): (context, CP, TP, PP, sequences per microbatch).
BUYBACK_CAP = {("8K", 2, 1, 1, 1): 0.45, ("8K", 1, 1, 1, 2): 0.10}


def _bench(name: str) -> dict:
    return json.loads((HERE / "bench" / name).read_text())


class KimiK3Fit:
    def __init__(self):
        self.params = kimi_k3_inventory()
        self.num_layers = max(p.unit for p in self.params)
        # A layer's type: the set of its parameter names (KDA vs MLA attention,
        # dense FFN vs MoE).
        names: dict[int, set[str]] = {}
        for p in self.params:
            if 0 <= p.unit < self.num_layers:
                names.setdefault(p.unit, set()).add(p.fqn.split(".", 2)[2])
        self.layer_types = [frozenset(names[i]) for i in range(self.num_layers)]
        self.moe_layers = sum(
            any(p.is_expert for p in self.params if p.unit == i)
            for i in range(self.num_layers)
        )
        self.dim = next(
            p.shape[1] for p in self.params if p.fqn == "tok_embeddings.weight"
        )

    # ------------------------------------------------------------ weights
    def _weights(self, mesh: MeshShape, zero: int) -> float:
        """The post's weight footprint: two MoE layers in flight under FSDP."""
        full = weight_footprint(self.params, mesh, zero=zero, dtypes=DTYPES)
        if zero == 1:
            return full.total
        moe = weight_footprint(
            self.params, mesh, zero=zero, dtypes=DTYPES, units=range(1, self.num_layers)
        )
        return full.persistent + moe.working

    def pp_weights(self, pp: int, tp: int = 1) -> float:
        """The post's first PP stage: ceil(93 / P) KDA + MoE layers, ZeRO-1."""
        kda = [
            i
            for i in range(self.num_layers)
            if self.layer_types[i] == self.layer_types[1]
        ]
        units = kda[: -(-self.num_layers // pp)]
        mesh = MeshShape(NUM_GPUS, pp=pp, ep=NUM_GPUS // pp, tp=tp)
        return weight_footprint(
            self.params, mesh, zero=1, dtypes=DTYPES, units=units
        ).total

    # ------------------------------------------------------------ stash
    def scaled_stash(self, run: str) -> float:
        """One sequence's stash from an 8-layer run, extrapolated to 93 layers."""
        g = _bench(run)["allocated_growth_per_layer"]
        measured = {int(k.split(".")[1]): v for k, v in g.items()}
        return extrapolate_stash(measured, self.layer_types)

    def offload_bytes(self, tokens: float) -> float:
        """What offloading the attention projections and feed-forward moves
        off the GPU per microbatch (measured at 8K), scaled by tokens."""
        peaks = _bench("ladder_8k/peak_memory.json")["peak_reserved_gib"]
        return (peaks["rperf_sel"] - peaks["rperf_off_attn_ff"]) * GIB * tokens / 8192

    def moe_keep_bytes(self, tokens: float) -> float:
        """DistMoE's buffers for every MoE layer to keep its intermediates
        (capacity factor 1.0, measured at 8K tokens), scaled by tokens."""
        rows = {r["slot"]: r for r in _bench("dist_moe_slots_8k.json")["rows"]}
        per_layer = rows[1.0]["context_bytes"] - rows[None]["context_bytes"]
        return self.moe_layers * per_layer * tokens / 8192

    def fsdp_stash(self, ctx: str, pol: str) -> float:
        runs = {
            "8K": {"none": "remat_policy_8k_none_fixedptrs.json",
                   "sel": "remat_policy_8k_selective_fixedptrs.json",
                   "full": "remat_policy_8k_full_fixedptrs.json"},
            "32K": {"none": "remat_policy_32k_none.json", "sel": "remat_policy_32k_sel.json",
                    "full": "remat_policy_32k_full.json"},
        }[ctx]  # fmt: skip
        if pol == "seloff":
            return self.scaled_stash(runs["sel"]) - self.offload_bytes(SEQ[ctx])
        return self.scaled_stash(runs[pol])

    def fsdp_extras(self, ctx: str) -> float:
        """What a step holds beyond the weights and the stash, backed out of
        the measured CP 1 full-remat peak."""
        weights = self._weights(MeshShape(NUM_GPUS, ep=64), zero=3)
        if ctx == "8K":
            peak = _bench("ladder_8k/peak_memory.json")["peak_reserved_gib"][
                "rperf_full"
            ]
        else:
            peak = _bench("ladder_32k/eager_runs.json")["runs"]["full"][
                "peak_reserved_gib"
            ]
        return peak * GIB - weights - self.fsdp_stash(ctx, "full")

    def async_tp_saving(self, ctx: str, cp: int, tp: int) -> float:
        """Stash async TP + recomputing the attention input's all-gather save
        over plain TP (the inventories ran plain TP): the gathered (T / cp) x D
        bf16 attention input, and (1 - 1 / tp) of the shared expert's."""
        if tp == 1:
            return 0.0
        x = SEQ[ctx] / cp * self.dim * 2
        return self.num_layers * (x + x * (1 - 1 / tp))

    def split_stash(self, ctx: str, cp: int, tp: int, pol: str) -> float:
        if (cp, tp) == (1, 1):
            return self.fsdp_stash(ctx, pol)
        if pol == "seloff":
            return self.split_stash(ctx, cp, tp, "sel") - self.offload_bytes(
                SEQ[ctx] / (cp * tp)
            )
        name = f"{ctx.lower()}_{'cp%d' % cp if cp > 1 else ''}{'tp%d' % tp if tp > 1 else ''}"
        saving = self.async_tp_saving(ctx, cp, tp) if pol != "full" else 0.0
        return self.scaled_stash(f"fit_sweep/inv_{name}_{pol}.json") - saving

    # ------------------------------------------------------------ peaks
    def _pp_model(self, ctx: str, pp: int, pol: str, v: int = 1) -> float:
        share = inflight_share(self.num_layers, pp, v)
        return (
            self.pp_weights(pp)
            + share * self.fsdp_stash(ctx, pol)
            + self.fsdp_extras(ctx)
        )

    @functools.cached_property
    def pp_calibration(self) -> float:
        """Measured minus modeled peak of 8K, PP 4, full remat."""
        r = _bench("fit_sweep/fd_runs.json")["runs"]["fd_8k_pp4_full"]
        return r["peak_reserved_gib"] * GIB - self._pp_model("8K", 4, "full")

    def pp_peak(
        self, ctx: str, pp: int, pol: str, cp: int = 1, v: int = 1, tp: int = 1
    ) -> float:
        if (ctx, cp, tp) == ("32K", 4, 1):  # same tokens per GPU as 8K CP 1
            ctx, cp = "8K", 1
        if (cp, tp) == (1, 1):
            return self._pp_model(ctx, pp, pol, v) + self.pp_calibration
        tokens = SEQ[ctx] / (cp * tp)
        share = inflight_share(self.num_layers, pp, v)
        return (
            self.pp_weights(pp, tp)
            + share * self.split_stash(ctx, cp, tp, pol)
            + self.fsdp_extras("8K") * tokens / 8192
            + self.pp_calibration
        )

    def measured_peak(self, ctx: str, cp: int, tp: int, pol: str, pp: int = 1):
        """(status, peak bytes) of a measured run: status fit / over (peak
        set), oom, or None (no run)."""
        if pp > 1:
            if (cp, tp) != (1, 1):
                return None, None
            r = _bench("fit_sweep/fd_runs.json")["runs"].get(
                f"fd_{ctx.lower()}_pp{pp}_{pol}"
            )
        elif (ctx, cp, tp) == ("8K", 1, 1):  # the ladder (CUDA graphs)
            peaks = _bench("ladder_8k/peak_memory.json")["peak_reserved_gib"]
            run = {
                "sel": "rperf_sel",
                "seloff": "rperf_off_attn_ff",
                "full": "rperf_full",
            }.get(pol)
            return ("run", peaks[run] * GIB) if run else (None, None)
        elif (ctx, cp, tp) == ("32K", 1, 1):  # the eager runs
            if pol != "full":
                return None, None
            peak = _bench("ladder_32k/eager_runs.json")["runs"]["full"][
                "peak_reserved_gib"
            ]
            return "run", peak * GIB
        else:
            split = f"{'cp%d' % cp if cp > 1 else ''}{'tp%d' % tp if tp > 1 else ''}"
            r = _bench("fit_sweep/fd_runs.json")["runs"].get(
                f"fd_{ctx.lower()}_{split}_{pol}"
            )
        if r is None:
            return None, None
        if r["oom"]:
            return "oom", None
        if r["peak_reserved_gib"] is None:
            return None, None
        return "run", r["peak_reserved_gib"] * GIB

    def setting_peaks(self, ctx: str, cp: int, tp: int, pp: int, v: int = 1) -> dict:
        """Peaks of the none / sel / full settings."""
        if pp > 1:
            return {
                pol: self.pp_peak(ctx, pp, pol, cp, v, tp)
                for pol in ("none", "sel", "full")
            }
        for a in ("none", "sel", "full"):
            status, peak = self.measured_peak(ctx, cp, tp, a)
            if status == "run":
                break
        else:
            raise ValueError(f"no measured setting for {ctx} CP {cp} TP {tp}")
        # the anchor is a plain-TP run: put back async TP's saving
        anchor = peak - (self.async_tp_saving(ctx, cp, tp) if a != "full" else 0.0)
        return {
            pol: anchor
            + self.split_stash(ctx, cp, tp, pol)
            - self.split_stash(ctx, cp, tp, a)
            for pol in ("none", "sel", "full")
        }

    def zero1_peaks(self, ctx: str, tp: int) -> dict:
        """ZeRO-1 + EP 128 + TP: FSDP + EP 64 + TP 4's measured activations
        (TP 8 halves them) on ZeRO-1's weights."""
        e4 = self.setting_peaks(ctx, 1, 4, 1)
        fsdp_w = self._weights(MeshShape(NUM_GPUS, ep=64, tp=4), zero=3)
        z1_w = self._weights(MeshShape(NUM_GPUS, ep=128, tp=tp), zero=1)
        return {k: z1_w + (x - fsdp_w) * 4 / tp for k, x in e4.items()}

    # ------------------------------------------------------------ fit
    def fit(self, ctx: str, cp: int, tp: int, pp: int, v: int = 1, zero1: bool = False):
        tokens = SEQ[ctx] / (cp * tp)
        share = inflight_share(self.num_layers, pp, v)
        D, O = share * self.moe_keep_bytes(tokens), share * self.offload_bytes(tokens)
        host_ok = O <= HOST_BYTES_PER_GPU
        E = (
            self.zero1_peaks(ctx, tp)
            if zero1
            else self.setting_peaks(ctx, cp, tp, pp, v)
        )
        measured = {}
        # Runs exist for 1F1B and plain TP only (async TP changes the stash
        # except under full remat).
        if not (v > 1 or zero1):
            runs = {"attn": "seloff" if host_ok else "sel", "full": "full"}
            if not host_ok:
                runs["dm"] = "none"
            for state, pol in runs.items():
                if tp > 1 and pol != "full":
                    continue
                status, peak = self.measured_peak(ctx, cp, tp, pol, pp)
                if status is not None:
                    measured[state] = peak
        full_offload = None
        if (ctx, cp, tp, pp) == ("32K", 1, 1, 1):  # full remat is at the line
            runs = _bench("ladder_32k/eager_runs.json")["runs"]
            full_offload = runs["full_block"]["peak_reserved_gib"] * GIB
        return greedy_fit(
            FitInputs(
                peak_moe_recompute=E["none"],
                peak_attn=E["sel"],
                peak_full=E["full"],
                moe_keep_bytes=D,
                offload_bytes=O,
                host_bytes=HOST_BYTES_PER_GPU,
                measured=measured,
                full_offload=full_offload,
            ),
            GPU_BYTES,
        )

    # ------------------------------------------------------------ estimates
    # Configs without a measured anchor (other GPU counts, contexts, splits):
    # peak = the config's own weight footprint (generic walk, real PP stage)
    # + in-flight share x stash per local token x local tokens + extras per
    # local token x local tokens (+ the PP calibration). Per-token stashes and
    # extras come from the measured 8K and 32K runs, interpolated over local
    # tokens (log) and clamped outside; a split without an inventory takes the
    # no-split stash per token.

    def _per_token(self, values: dict[float, float]) -> Callable[[float], float]:
        pts = sorted(values.items())
        return lambda tokens: log_interp(pts, tokens)

    def stash_estimate(self, cp: int, tp: int, pol: str, local_tokens: float) -> float:
        """One microbatch's stash through every layer."""
        per_tok = {}
        for ctx, T in SEQ.items():
            try:
                per_tok[T / (cp * tp)] = self.split_stash(ctx, cp, tp, pol) / (
                    T / (cp * tp)
                )
            except FileNotFoundError:
                continue
        if not per_tok:
            return self.stash_estimate(1, 1, pol, local_tokens)
        return self._per_token(per_tok)(local_tokens) * local_tokens

    def generic_weights(self, c: "Candidate") -> float:
        if c.pp == 1:
            mesh = MeshShape(c.num_gpus, tp=c.tp, cp=c.cp, ep=c.ep)
            return weight_footprint(self.params, mesh, zero=3, dtypes=DTYPES).total
        mesh = MeshShape(c.num_gpus, pp=c.pp, tp=c.tp, cp=c.cp, ep=c.ep)
        units = pipeline_stages(self.num_layers, c.pp, c.v)[0]
        return weight_footprint(
            self.params, mesh, zero=1, dtypes=DTYPES, units=units
        ).total

    @functools.cached_property
    def extras_estimate(self) -> Callable[[float], float]:
        """Extras per local token: the measured FSDP 512 + EP 64 full-remat
        peaks minus their weights and stash, at 8K and 32K."""
        w = self.generic_weights(Candidate(NUM_GPUS, 8192, 0, ep=64))
        per_tok = {}
        for ctx, T in SEQ.items():
            status, peak = self.measured_peak(ctx, 1, 1, "full")
            per_tok[T] = (peak - w - self.fsdp_stash(ctx, "full")) / T
        return self._per_token(per_tok)

    def _peak_estimate(self, c: "Candidate", pol: str) -> float:
        lt = c.rows * c.seq_len / (c.cp * c.tp)
        share = inflight_share(self.num_layers, c.pp, c.v)
        return (
            self.generic_weights(c)
            + share * self.stash_estimate(c.cp, c.tp, pol, lt)
            + self.extras_estimate(lt) * lt
        )

    @functools.cached_property
    def pp_calibration_estimate(self) -> float:
        """Measured minus estimated peak of 8K, PP 4, full remat."""
        r = _bench("fit_sweep/fd_runs.json")["runs"]["fd_8k_pp4_full"]
        c = Candidate(NUM_GPUS, 8192, 16 * 1024 * 1024, pp=4, ep=128)
        return r["peak_reserved_gib"] * GIB - self._peak_estimate(c, "full")

    @functools.cached_property
    def block_offload_per_token(self) -> float:
        """What offloading the block inputs saves under full remat, per local
        token (measured at 32K, FSDP 512 + EP 64)."""
        runs = _bench("ladder_32k/eager_runs.json")["runs"]
        saved = (
            runs["full"]["peak_reserved_gib"] - runs["full_block"]["peak_reserved_gib"]
        )
        return saved * GIB / 32768

    def estimate_fit(self, c: "Candidate", *, budget: float = GPU_BYTES):
        lt = c.rows * c.seq_len / (c.cp * c.tp)
        share = inflight_share(self.num_layers, c.pp, c.v)
        cal = self.pp_calibration_estimate if c.pp > 1 else 0.0
        E = {pol: self._peak_estimate(c, pol) + cal for pol in ("none", "sel", "full")}
        block = share * self.block_offload_per_token * lt
        return greedy_fit(
            FitInputs(
                peak_moe_recompute=E["none"],
                peak_attn=E["sel"],
                peak_full=E["full"],
                moe_keep_bytes=share * self.moe_keep_bytes(lt),
                offload_bytes=share * self.offload_bytes(lt),
                host_bytes=HOST_BYTES_PER_GPU,
                full_offload=E["full"] - block if block <= HOST_BYTES_PER_GPU else None,
            ),
            budget,
        )

    def fit_candidate(self, c: "Candidate", *, budget: float = GPU_BYTES):
        """The measured route for the post's configs, the estimate otherwise."""
        ctx = {T: k for k, T in SEQ.items()}.get(c.seq_len)
        post_ep = NUM_GPUS // c.pp if c.pp > 1 else 64
        if (
            ctx is not None
            and budget == GPU_BYTES
            and (c.num_gpus, c.global_tokens, c.ep)
            == (NUM_GPUS, 16 * 1024 * 1024, post_ep)
            and any(
                r[0] == ctx and (r[1], r[2], r[3]) == (c.cp, c.tp, c.pp)
                for r in FIT_ROWS
            )
            and (c.rows == 1 or (ctx, c.cp, c.rows) in FIT_MICROBATCH)
            and (c.tp == 1 or c.rows == 1)
        ):
            return self.fit_row(ctx, c.cp, c.tp, c.pp, c.v, mb=c.rows)
        return self.estimate_fit(c, budget=budget)

    def fit_row(self, ctx, cp, tp, pp, v=1, mb=1, zero1=False):
        src = FIT_MICROBATCH[(ctx, cp, mb)] if mb > 1 else (ctx, cp, tp, pp)
        g = self.fit(*src, v=v, zero1=zero1)
        cap = BUYBACK_CAP.get((ctx, cp, tp, pp, mb))
        if cap is not None and g.buyback > cap:
            s_ctx, s_cp, s_tp, s_pp = src
            share = inflight_share(self.num_layers, s_pp, v)
            D = share * self.moe_keep_bytes(SEQ[s_ctx] / (s_cp * s_tp))
            g = type(g)(
                g.states, g.pick, cap, g.final - (g.buyback - cap) * D, g.offload
            )
        return g

    def rank_configs(self, ctx: str) -> list[dict]:
        """Every row of the fit tables that fits, with its greedy result."""
        out = []
        for c, cp, tp, pp in FIT_ROWS:
            if c != ctx:
                continue
            if pp == 1:
                out.append(
                    dict(
                        label=f"FSDP {NUM_GPUS // tp}, EP 64",
                        pp=1,
                        v=1,
                        cp=cp,
                        tp=tp,
                        rows=1,
                        zero1=False,
                        fit=self.fit_row(ctx, cp, tp, 1),
                    )
                )
                for (mc, mcp, mb), _ in FIT_MICROBATCH.items():
                    if (mc, mcp, tp) == (ctx, cp, 1):
                        out.append(
                            dict(
                                label=f"FSDP {NUM_GPUS // tp}, EP 64, {mb} sequences per microbatch",
                                pp=1,
                                v=1,
                                cp=cp,
                                tp=tp,
                                rows=mb,
                                zero1=False,
                                fit=self.fit_row(ctx, cp, tp, 1, mb=mb),
                            )
                        )
                continue
            for v in (1, 2, 4):
                sched = "1F1B" if v == 1 else f"interleaved v = {v}"
                out.append(
                    dict(
                        label=f"PP {pp}, {sched}, EP {NUM_GPUS // pp}",
                        pp=pp,
                        v=v,
                        cp=cp,
                        tp=tp,
                        rows=1,
                        zero1=False,
                        fit=self.fit_row(ctx, cp, tp, pp, v),
                    )
                )
        for tp in (4, 8):
            out.append(
                dict(
                    label="ZeRO-1, EP 128",
                    pp=1,
                    v=1,
                    cp=1,
                    tp=tp,
                    rows=1,
                    zero1=True,
                    fit=self.fit_row(ctx, 1, tp, 1, zero1=True),
                )
            )
        return [r for r in out if r["fit"].pick is not None]  # fmt: skip


def main() -> int:
    kf = KimiK3Fit()
    expected = json.loads((HERE / "expected" / "fit.json").read_text())["rows"]
    got = [r for ctx in ("8K", "32K") for r in kf.rank_configs(ctx)]
    fails = 0
    print(f"{'config':<52} {'pick':<8} {'buy-back':>8} {'peak GiB':>9}   post")
    for e, g in zip(expected, got, strict=True):
        f = g["fit"]
        split = ", ".join(x for x in (f"CP {g['cp']}" if g["cp"] > 1 else "",
                                      f"TP {g['tp']}" if g["tp"] > 1 else "") if x)  # fmt: skip
        name = f"{e['context']} {g['label']}" + (f", {split}" if split else "")
        # PP + TP stages: the post scaled a KDA layer's dense weights by the
        # whole model's TP-whole share (10.1%); per parameter it is 9.3%, so
        # the post's peaks are up to 0.3 GiB higher.
        tol = 0.35 if g["pp"] > 1 and g["tp"] > 1 else 0.05
        ok = (
            (e["label"], e["cp"], e["tp"], e["rows"])
            == (g["label"], g["cp"], g["tp"], g["rows"])
            and e["pick"] == f.pick
            and abs(e["buyback"] - f.buyback) < 1e-9
            and abs(e["final_gib"] - f.final / GIB) < tol
            and e["offload"] == f.offload
        )
        fails += not ok
        print(
            f"{name:<52} {f.pick:<8} {f.buyback:>8.0%} {f.final / GIB:>9.2f}   "
            f"{'ok' if ok else 'FAIL'} ({e['pick']}, {e['buyback']:.0%}, {e['final_gib']:.2f})"
        )
    print("\nall fit rows match the post" if not fails else f"\n{fails} rows differ")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
