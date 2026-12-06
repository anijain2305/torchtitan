# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Kimi K3's cost plug-in for the latency model (``latency.step.ModelCosts``).

Per-layer compute from the study's kernel measurements on one GB300 (CUDA
graph replays, ``bench/``):

- dense GEMMs: each attention / shared-expert GEMM timed at the config's rows
  ``M`` and TP (``shapes_GB300.json``); rows between measured points are
  interpolated in time per row over log M;
- routed experts: DistMoE's measured efficiency over rows per expert
  (fake-PG steps at EP 64 and EP 32), 8 FLOPs per parameter per token
  (forward, remat, backward);
- MLA: FlashAttention-4 at the sequence length and heads per GPU;
- KDA: per-token time, with the measured CP slowdown and TP speedup;
- memory-bound work: HBM bytes per class (``nonmatmul_bytes``) at the
  bandwidth each class reached in the 8K FSDP 512 + EP 64 step;
- remat / offload: what each setting replays, calibrated on the 8K FSDP
  512 + EP 64 ladder runs.

Tables measured at 8K and 32K are interpolated over log sequence length and
clamped outside; that is the main uncertainty for other contexts.
"""

import functools
import json
import math
import re
from pathlib import Path

from torchtitan.experiments.training_playbook.latency.cluster import Cluster, log_interp
from torchtitan.experiments.training_playbook.latency.step import StepConfig

HERE = Path(__file__).resolve().parent
BENCH = HERE / "bench"
# The study's reference config, at which the kernel tables and the remat
# calibration were measured: 512 GPUs, 16M tokens per step, FSDP 512 + EP 64.
REF_GPUS, REF_TOKENS = 512, 16 * 1024 * 1024

# Model symbols (torchtitan/models/kimi_k3/flavors.py, flavor Kimi-K3)
D, V, H, K = 7168, 163840, 96, 128  # dim, vocab, heads, KDA head dim
DN, DR, DV = 128, 64, 128  # MLA q/k nope, rope, v head dims
F = 33792  # layer 0's dense FFN hidden dim
LATENT = 3584  # LatentMoE dispatch width
NUM_EXPERTS, TOP_K = 896, 16
BLOCK = 12  # attention-residual block size
MX_BYTES = 2 + 1 + 1 / 32  # MXFP8 quantization: read bf16, write fp8 + a scale per 32
# FA4 at 256K tokens, 6 heads (MLA shapes, causal), from a 512-GB300 run's
# trace (PP 1, CP 16; the climb log's "MLA backward kernel"):
# forward 68.7 ms at 1.92 PFLOP/s, backward 249.5 ms; forward + backward
# counted as 3.5 forwards like the benchmark table. FA4 is flat over heads
# at long sequences (12-96 heads within 5% at 16K and 32K), so it extends
# every head count's curve past the benchmark's 32K.
_FA4_256K = dict(
    seq_len=262144, fwd_tflops=1920.0, fwd_bwd_tflops=3.5 * 1.32e14 / 0.3182 / 1e12
)
# Dense MXFP8's quantization kernels (activations, gradients, weights) in a
# 512-GB300 run's trace: 1.15 s per GPU per step (PP 8, v = 2, 2 x 4K rows
# per microbatch, 33.55M tokens, feed-forward linears saved; the climb log's
# "Trace findings (4K 33.55M rows2 + late core saves run)").
_DENSE_QUANT_TRACE = dict(
    seq_len=4096, rows=2, pp=8, v=2, global_tokens=32 * 2**20, seconds=1.15
)
# Newer kernels in the 512-GB300 climb's traces (16K PP 1 CP 1, 64K PP 8 v = 2 CP 8 (all 8 ranks), 256K PP 1 CP 16, 1M PP 1
# CP 32; 65,536 tokens per GPU per step each), as multipliers on the 8K
# step's per-class times (``climb_traces=True``):
# - attention residuals: 1.4-1.6 s per GPU per step vs the model's 2.95;
# - dense MXFP8 quantization of activations: 1.13 s at 64K vs 1.34;
# - weight quantization every microbatch (PP 1): 0.25-0.38 s vs 0.70;
# - other elementwise: the model is 4-20% short (Ulysses / KDA CP copies).
_CLIMB_TIME_SCALE = {
    "Attention residuals": 1.5 / 2.95,
    "Dense MXFP8 quantize": 1.13 / 1.34,
    "weights": 0.31 / 0.70,
    "Other elementwise, casts, reductions": 1.23,
}
# KDA's kernels per token under CP >= 8 in the same traces, over the model's
# CP 1 time (its short convolution, L2 norm and gate kernels, about 0.25 us
# per token per layer, are left to the memory-bound classes), by tokens per
# GPU: 2.0x at 8K (64K CP 8), 3.2x at 16K and 32K (256K CP 16, 1M CP 32); the
# single-GPU benchmark's CP 4 shows 1.9x. The forward keeps the benchmark's
# forward / forward + backward ratio. TODO: the 64K run recomputed attention
# and the others did not, so a lower forward ratio would fit them as well.
_KDA_CP_TRACE = {8192: 2.0, 16384: 3.2, 32768: 3.2}
# Offloaded bytes per token per layer: the 64K trace's copies (713 GB each
# way per GPU per step over 12 layers x 64 microbatches x 8,192 tokens;
# attention projections and MLA core attention offloaded)
OFFLOAD_BYTES_PER_TOKEN = 113e3
# KDA per token per layer at TP 1, CP 1 (measured), forward and forward +
# remat forward + backward
KDA_FWD_BWD_US, KDA_FWD_US = 0.40, 0.05
# KDA's speedup at TP 2 / 4 (heads per GPU halved / quartered), measured at
# 8K and 32K; TP 8 extends TP 4 by the kernel's 24 -> 12 heads ratio.
_KDA_TP_SPEEDUP = {8192: {1: 1.0, 2: 1.7, 4: 1.7}, 32768: {1: 1.0, 2: 1.8, 4: 3.0}}
# (in, out, TP layout) of each dense linear of a KDA / MLA layer; used for
# MXFP8 quantization bytes when dense linears run in MXFP8
_KDA_LIN = [(7168, 12288, "col")] * 4 + [(12288, 7168, "row"), (7168, 12288, "col"),
                                         (6144, 7168, "row"), (7168, 3584, "rep_local"),
                                         (3584, 7168, "rep_local")]  # fmt: skip
_MLA_LIN = [(7168, 1536, "rep"), (1536, 18432, "col"), (7168, 576, "rep"), (512, 24576, "col"),
            (7168, 12288, "col"), (12288, 7168, "row"), (7168, 12288, "col"), (6144, 7168, "row"),
            (7168, 3584, "rep_local"), (3584, 7168, "rep_local")]  # fmt: skip


@functools.cache
def _bench(name: str) -> dict:
    return json.loads((BENCH / name).read_text())


def _interp_by_seq(table: dict[int, float], seq_len: int) -> float:
    return log_interp(sorted(table.items()), seq_len)


class KimiK3Costs:
    """Kimi K3 (93 layers: KDA, MLA every fourth and the last; layer 0 dense
    FFN, the rest LatentMoE) on GB300.

    Args:
        params: The parameter inventory.
        cluster: The cluster file (peaks, HBM bandwidth).
        dense_precision: The dense GEMMs: "bf16" (the first post); "mxfp8" (the
            attention projections, shared experts and layer-0 FFN, as in the
            GB300 recipes' dense MXFP8; the router and the LatentMoE
            projections stay bf16); "mxfp8_latent" (also the LatentMoE
            projections).
        climb_traces: Use the 512-GB300 climb's traces for the kernels that
            changed since the first post's measurements (attention residuals,
            MXFP8 quantization, KDA under CP >= 8). False reproduces the
            first post.
        triton_attnres: With ``climb_traces``, attention residuals run the
            fused Triton kernels of the climb's recipes (False: the post's
            kernels, as main's recipe ran them).
        attn_res_block: Layers per attention-residual block (Kimi K3: 12);
            1 models the design without blocks, for the hops' what-if.
    """

    num_layers = 93
    dim = D
    ep_bytes_per_token = TOP_K * LATENT * 2  # bf16 latent rows, one way
    default_transport = {1: "chain", 2: "cache"}  # TorchTitan's 1F1B / interleaved

    def __init__(
        self,
        params,
        cluster: Cluster,
        *,
        dense_precision: str = "bf16",
        climb_traces: bool = False,
        triton_attnres: bool = True,
        attn_res_block: int = BLOCK,
    ):
        self.climb_traces = climb_traces
        # Layers per attention-residual block; 1 is the what-if of no blocks
        # (every layer's output its own stack entry), which only grows the hops
        self.attn_res_block = attn_res_block
        self.triton_attnres = triton_attnres
        # DistMoE with MXFP8 experts quantizes the tokens before dispatching
        # them (its quantize kernel runs ahead of the dispatch in the traces)
        self.ep_fp8_dispatch = climb_traces
        if dense_precision not in ("bf16", "mxfp8", "mxfp8_latent"):
            raise ValueError(f"unknown dense precision {dense_precision!r}")
        self.cluster = cluster
        self.dense_mxfp8 = dense_precision != "bf16"
        # GEMMs that stay bf16 under dense MXFP8
        self._bf16_gemms = {"router"} | (
            {"routed_down", "routed_up"} if dense_precision == "mxfp8" else set()
        )
        self.dense_peak = cluster.peak_flops["mxfp8" if self.dense_mxfp8 else "bf16"]
        self.mla_layers = set(range(3, 92, 4)) | {92}
        per_layer: dict[int, list[int]] = {}
        for p in params:
            if 0 <= p.unit < self.num_layers:
                d = per_layer.setdefault(p.unit, [0, 0])
                d[p.is_expert] += p.numel
        self.n_expert = per_layer[1][1] / NUM_EXPERTS  # parameters per routed expert
        self.dense_kda, self.dense_mla = per_layer[1][0], per_layer[3][0]
        self.shapes_bf16 = _bench("shapes_GB300.json")["dense_bf16"]["data"]
        self.shapes = (
            _bench("shapes_GB300.json")["dense"]["data"]
            if self.dense_mxfp8
            else self.shapes_bf16
        )
        self.fa4 = _bench("mla_fa4_GB300.json")["mla_fa4"]["data"]["heads"]
        self.lm = _bench("kernels_GB300_summary.json")["linears"]["bf16"]["lm_head"]
        tp_ms = _bench("kda_tp_GB300.json")
        self.kda_tp = {s: dict(sp) for s, sp in _KDA_TP_SPEEDUP.items()}
        for s in self.kda_tp:
            ms = {r["heads"]: r["fwd_bwd_ms"] for r in tp_ms if r["seq_len"] == s}
            self.kda_tp[s][8] = self.kda_tp[s][4] * ms[24] / ms[12]
        self._moe_eff: dict[tuple, float] = {}
        if self.dense_mxfp8:
            # The ladder runs that calibrate remat ran bf16 dense GEMMs: take
            # the multipliers from the bf16 model, so a replayed dense GEMM
            # costs k_dense x its own (MXFP8) forward.
            ref = KimiK3Costs(params, cluster)
            self.k_dense, self.attn_rest_per_tok = ref.k_dense, ref.attn_rest_per_tok
            self.k_dm, self.offload_per_tok = ref.k_dm, ref.offload_per_tok
        else:
            self._calibrate_remat()

    # ------------------------------------------------------------ kernels
    def _dense_gemms(self, m: int, tp: int, scope: str) -> tuple[float, float, float]:
        """(forward s, forward + dgrad + wgrad s, efficiency) of one layer's
        dense GEMMs at m rows."""
        key = f"m{m}_tp{tp}"
        if key in self.shapes:
            bf16 = {x["name"]: x for x in self.shapes_bf16[key][scope]["gemms"]}
            gemms = [
                bf16[x["name"]] if x["name"] in self._bf16_gemms else x
                for x in self.shapes[key][scope]["gemms"]
            ]
            fwd = sum(x["fwd"] for x in gemms) * 1e-3
            bwd = sum(x["fwd"] + x["dgrad"] + x["wgrad"] for x in gemms) * 1e-3
            return fwd, bwd, self.shapes[key]["kda_layer"]["eff"]
        pts = sorted(
            int(k[1:].split("_")[0]) for k in self.shapes if k.endswith(f"_tp{tp}")
        )
        if not pts:
            raise ValueError(f"no dense GEMM measurements at TP {tp}")
        per_row = [(mm, self._dense_gemms(mm, tp, scope)) for mm in pts]
        fwd = m * log_interp([(mm, x[0] / mm) for mm, x in per_row], m)
        bwd = m * log_interp([(mm, x[1] / mm) for mm, x in per_row], m)
        eff = log_interp([(mm, x[2]) for mm, x in per_row], m)
        return fwd, bwd, eff

    def moe_eff(self, local_tokens: int, ep: int, precision: str) -> float:
        key = (local_tokens, ep, precision)
        if key not in self._moe_eff:
            self._moe_eff[key] = self._moe_eff_uncached(*key)
        return self._moe_eff[key]

    def _moe_eff_uncached(self, local_tokens: int, ep: int, precision: str) -> float:
        """DistMoE's routed-expert kernels as a fraction of peak, over rows per
        expert (local tokens x top-k / experts per GPU), measured in the 8K /
        32K FSDP 512 + EP 64 and EP 32 fake-PG steps; below the lowest point,
        the bare grouped GEMM's measured drop extends the curve."""
        moe_layers = self.num_layers - 1
        flops = 8 * REF_TOKENS / REF_GPUS * TOP_K * self.n_expert * moe_layers
        folder, peak = {"mxfp8": (BENCH, self.cluster.peak_flops["mxfp8"]),
                        "bf16": (BENCH / "expert_bf16", self.cluster.peak_flops["bf16"])}[precision]  # fmt: skip
        rows_of = lambda tokens, e: tokens * TOP_K * e / NUM_EXPERTS
        cls = "DistMoE grouped GEMM (+fused dispatch/combine)"
        by_rows: dict[float, list[float]] = {}
        for f in sorted(folder.glob("step_sweep_*k_cp*_tp*.json")):
            ctx, cp, tp = re.match(r"step_sweep_(\d+)k_cp(\d)_tp(\d)", f.stem).groups()
            t = json.loads(f.read_text())["fwd_bwd_by_class_s"][cls]
            rows = rows_of(int(ctx) * 1024 // (int(cp) * int(tp)), 64)
            by_rows.setdefault(rows, []).append(flops / t / peak)
        if precision == "mxfp8":
            for f in sorted((BENCH / "ep32_sweep").glob("*.json")):
                d = json.loads(f.read_text())
                t = d["fwd_bwd_by_class_s"][cls]
                by_rows.setdefault(rows_of(d["local_tokens"], d["ep"]), []).append(
                    flops / t / peak
                )
        curve = sorted((k, sum(v) / len(v)) for k, v in by_rows.items())
        rows = rows_of(local_tokens, ep)
        if rows >= curve[0][0]:
            return log_interp(curve, rows)
        grouped = sorted({(x["rows_per_expert"], x["gemm_eff"])
                          for x in _bench("shapes_GB300.json")["experts"]["data"].values()})  # fmt: skip
        return (
            curve[0][1] * log_interp(grouped, rows) / log_interp(grouped, curve[0][0])
        )

    def _mla_tflops(self, seq_len: int, heads: int) -> tuple[float, float]:
        avail = sorted(int(h) for h in self.fa4["8192"])
        # TODO: heads per GPU below the measured range take the smallest
        # measured value (FA4 gets less efficient with fewer heads).
        h = str(min(avail, key=lambda a: abs(math.log(a / max(heads, 1)))))
        f = {int(s): x[h]["fwd_tflops"] for s, x in self.fa4.items()}
        fb = {int(s): x[h]["fwd_bwd_tflops"] for s, x in self.fa4.items()}
        f[_FA4_256K["seq_len"]] = _FA4_256K["fwd_tflops"]
        fb[_FA4_256K["seq_len"]] = _FA4_256K["fwd_bwd_tflops"]
        return _interp_by_seq(f, seq_len), _interp_by_seq(fb, seq_len)

    def _kda_cp_factor(
        self, seq_len: int, cp: int, local_tokens: int = 0
    ) -> dict[str, float]:
        if cp == 1:
            return {"fwd_bwd": 1.0, "fwd": 1.0}
        # measured at CP 2 and 4; a larger CP takes CP 4's slowdown, or the
        # climb traces' (CP >= 8)
        rows = {
            r["seq_len"]: r
            for r in _bench(f"kda_cp_GB300_cp{min(cp, 4)}.json")["results"]
        }
        out = {
            k: _interp_by_seq(
                {s: r[f"cp_{k}_ms"] / r[f"local_{k}_ms"] for s, r in rows.items()},
                seq_len,
            )
            for k in ("fwd_bwd", "fwd")
        }
        if self.climb_traces and cp >= 8:
            fb = log_interp(sorted(_KDA_CP_TRACE.items()), local_tokens)
            out = {"fwd_bwd": fb, "fwd": fb * out["fwd"] / out["fwd_bwd"]}
        return out

    def _kda_tp_speedup(self, seq_len: int, tp: int) -> float:
        if tp == 1:
            return 1.0
        if tp not in self.kda_tp[8192]:
            raise ValueError(f"no KDA measurement at TP {tp}")
        return _interp_by_seq({s: sp[tp] for s, sp in self.kda_tp.items()}, seq_len)

    # ------------------------------------------------------------ compute
    def layer_compute(
        self, c: StepConfig, i: int, raw: bool = False
    ) -> dict[str, float]:
        mla = i in self.mla_layers
        scope = "mla_layer" if mla else "kda_layer"
        fwd_d, bwd_d, eff = self._dense_gemms(c.gemm_tokens, c.tp, scope)
        if i == 0:  # dense FFN instead of MoE, at the layer's GEMM efficiency
            ffn = 2 * c.gemm_tokens * 3 * D * F / c.tp / (eff * self.dense_peak)
            fwd_d, bwd_d = fwd_d + ffn, bwd_d + 3 * ffn
        ex_f = ex_b = 0.0
        if i > 0:
            peak = self.cluster.peak_flops[
                "mxfp8" if c.expert_precision == "mxfp8" else "bf16"
            ]
            eff_e = self.moe_eff(c.local_tokens, c.ep, c.expert_precision)
            t = 8 * c.local_tokens * TOP_K * self.n_expert / (eff_e * peak)
            ex_f, ex_b = t / 4, 3 * t / 4
        if mla:
            heads = H // (c.cp * c.tp)
            fwd_tf, fwd_bwd_tf = self._mla_tflops(c.seq_len, heads)
            flop = (
                c.rows * c.seq_len * c.seq_len * heads * (DN + DR + DV)
            )  # one forward
            at_f = flop / (fwd_tf * 1e12)
            at_b = 3.5 * flop / (fwd_bwd_tf * 1e12)  # remat forward + backward
        else:
            cpf = self._kda_cp_factor(c.seq_len, c.cp, c.local_tokens)
            sp = self._kda_tp_speedup(c.seq_len, c.tp)
            at_f = c.gemm_tokens * KDA_FWD_US * cpf["fwd"] * 1e-6 / sp
            at_b = c.gemm_tokens * KDA_FWD_BWD_US * cpf["fwd_bwd"] * 1e-6 / sp
        out = {
            "fwd": fwd_d + ex_f + at_f, "bwd": bwd_d + ex_b + at_b,
            "dense_fwd": fwd_d, "dense_bwd": bwd_d, "ex_fwd": ex_f, "ex_bwd": ex_b,
            "attn_fwd": at_f, "recompute": 0.0, "offload": 0.0,
        }  # fmt: skip
        if raw:  # full remat, as calibrated
            return out
        # what each replay costs; full remat pays all of them, and the times
        # above include them
        r_dense = self.k_dense * fwd_d
        r_attn = at_f + self.attn_rest_per_tok * c.local_tokens
        r_dm = self.k_dm * ex_f
        dense_saved = 0.0 if c.remat in ("full", "dense") else c.dense_keep * r_dense
        save = (dense_saved + (r_attn if c.remat in ("none", "dense") else 0.0)
                + c.moe_keep * r_dm)  # fmt: skip
        # the calibrated slowdown, per byte for layers that offload more or less
        # than the calibration's attention projections + feed-forward
        scale = (
            1.0 if c.offload_bpt is None else c.offload_bpt / OFFLOAD_BYTES_PER_TOKEN
        )
        off = self.offload_per_tok * c.local_tokens * scale if c.offload else 0.0
        out["bwd"] += off / 2 - save
        out["fwd"] += off / 2
        out["dense_bwd"] -= dense_saved
        out["recompute"] = (r_dense - dense_saved
                            + (r_attn if c.remat in ("full", "attn") else 0.0)
                            + (1 - c.moe_keep) * r_dm)  # fmt: skip
        out["offload"] = off
        return {k: x * c.compute_scale for k, x in out.items()}

    def _calibrate_remat(self):
        """What each remat and offload setting costs, from the measured 8K
        FSDP 512 + EP 64 full-depth steps, as multipliers on this model's own
        per-layer times so they scale with each config's shapes. The model's
        full-remat compute matches the measured full-remat step, so each
        setting subtracts what it no longer replays:

        - dense replay (full -> recompute attention): a multiple of the dense
          forward GEMMs;
        - attention replay (recompute attention -> none): the attention
          kernels' forward plus a per-token rest, from the 8-layer runs;
        - DistMoE's recompute: a multiple of the expert forward GEMMs (from
          the 25% and 40% buy-back runs);
        - offloading the attention projections + feed-forward: per token per
          layer (the copies hide behind compute; this is their slowdown)."""
        span = lambda r: _bench(f"ladder_8k/{r}.json")["fwd_bwd_span_s"]
        c = StepConfig(num_gpus=REF_GPUS, seq_len=8192, global_tokens=REF_TOKENS, ep=64)
        lcs = [self.layer_compute(c, i, raw=True) for i in range(self.num_layers)]
        M = c.num_microbatches
        tok_layers = M * self.num_layers * c.local_tokens
        dense_fwd = M * sum(x["dense_fwd"] for x in lcs)
        attn_fwd = M * sum(x["attn_fwd"] for x in lcs)
        ex_fwd = M * sum(x["ex_fwd"] for x in lcs)
        sel = span("rperf_sel")
        self.k_dense = (span("rperf_full") - sel) / dense_fwd
        attn = sel * (1 - span("rperf8_none") / span("rperf8_sel"))
        self.attn_rest_per_tok = (attn - attn_fwd) / tok_layers
        base = span("rperf_off_attn_ff_dmbase")
        dm = ((base - span("rperf_off_attn_ff_dm0.25")) / 0.25
              + (base - span("rperf_off_attn_ff_dm0.4")) / 0.4) / 2  # fmt: skip
        self.k_dm = dm / ex_fwd
        self.offload_per_tok = (span("rperf_off_attn_ff") - sel) / tok_layers

    def offload_bytes(self, c: StepConfig, i: int) -> float:
        # the post's model takes the copies as hidden
        if not self.climb_traces:
            return 0.0
        bpt = OFFLOAD_BYTES_PER_TOKEN if c.offload_bpt is None else c.offload_bpt
        return bpt * c.local_tokens

    # ------------------------------------------------------------ memory-bound
    def nonmatmul_bytes(
        self, c: StepConfig, *, split_weights: bool = False
    ) -> dict[str, float]:
        """HBM bytes per GPU per step of the memory-bound work, by class
        (summed over all layers; with PP each GPU runs 1 / P of the layers on
        P times the tokens). Full remat: forward ops run twice, backward
        moves about twice a forward's bytes. See the post's appendix for each
        class's byte count."""
        L, T, cp, tp, ep, P = self.num_layers, c.seq_len, c.cp, c.tp, c.ep, c.pp
        tok = c.global_tokens / c.num_gpus  # residual-stream tokens per GPU per step
        mb = tok * cp * tp / (T * c.rows)  # microbatches per GPU per step
        mixes = cats = 0
        for layer in range(L):
            b, first = layer // BLOCK, layer % BLOCK == 0
            stack = b + 1
            n_att = stack + (0 if first else 1)
            mixes += (8 * n_att + 6) + (8 * (stack + 1) + 6)
            if first:
                cats += 2 * stack + 2 * (stack + 1)
        out = {"Attention residuals": (mixes + 3 * cats) * D * tok}
        # ZeRO-3 re-gathers every microbatch and quantizes the weights three
        # times; ZeRO-1 keeps the gathered stage and both MXFP8 orientations
        w_quant = 3 * mb if P == 1 and not c.zero1 else 2 / P

        def lin_q(linears, weights_only=False):
            total = 0.0
            for k, n, lay in linears:
                if lay == "rep_local" and "routed_down" in self._bf16_gemms:
                    continue  # the LatentMoE projections stay bf16
                t = tok * (1 if lay == "rep_local" else tp)
                kk, nn = (
                    (k // tp, n)
                    if lay == "row"
                    else (k, n // tp)
                    if lay == "col"
                    else (k, n)
                )
                total += MX_BYTES * (
                    (0 if weights_only else 3 * t * kk + 2 * t * nn) + nn * kk * w_quant
                )
            return total

        n_mla = len(self.mla_layers)
        n_kda = L - n_mla
        experts_local = NUM_EXPERTS // ep * self.n_expert
        expert_q = (
            MX_BYTES
            * experts_local
            * (L - 1)
            * w_quant
            * (c.expert_precision == "mxfp8")
        )
        dense_q = (n_kda * lin_q(_KDA_LIN) + n_mla * lin_q(_MLA_LIN)) * self.dense_mxfp8
        dense_wq = (
            n_kda * lin_q(_KDA_LIN, True) + n_mla * lin_q(_MLA_LIN, True)
        ) * self.dense_mxfp8
        out["MXFP8 quantize"] = expert_q
        out["Dense MXFP8 quantize"] = dense_q
        if split_weights:
            out["MXFP8 quantize (weights)"] = expert_q
            out["Dense MXFP8 quantize (weights)"] = dense_wq
        dense = (n_kda * self.dense_kda + n_mla * self.dense_mla) / L
        gathered = dense / tp + experts_local
        copies = mb * L if P == 1 and not c.zero1 else L / P
        out["FSDP buffer copies"] = (2 * 4 + 6) * gathered * copies
        norm_el = n_kda * (2 * D + 12288) + n_mla * (2 * D + (1536 + 512) * tp)
        out["Norms (RMSNorm, L2)"] = 14 * norm_el * tok
        stack_entries = sum(2 * (layer // BLOCK + 1) for layer in range(L))
        out["Other elementwise, casts, reductions"] = (
            (12 * 6 * D + 10 * 6 * D + 22 * 12288 + 22 * 6144) * L
            + 6 * D * stack_entries
        ) * tok
        return out

    @functools.cached_property
    def _class_eff(self) -> dict[str, float]:
        """Fraction of HBM bandwidth each class reached in the 8K step."""
        meas = _bench("step_graphs_fsdp_ep64_8k.json")["fwd_bwd_by_class_s"]
        ref = self.nonmatmul_bytes(
            StepConfig(num_gpus=REF_GPUS, seq_len=8192, global_tokens=REF_TOKENS, ep=64)
        )
        eff = {k: ref[k] / self.cluster.hbm_bw / meas[k] for k in ref if k in meas}
        # the 8K step ran bf16 dense GEMMs; dense quantization's bandwidth
        # comes from the GB300 run's trace
        t = dict(_DENSE_QUANT_TRACE)
        seconds = t.pop("seconds")
        c = StepConfig(num_gpus=REF_GPUS, ep=64, **t)
        own, self._bf16_gemms = self._bf16_gemms, {"router", "routed_down", "routed_up"}
        dense = self.nonmatmul_bytes(c)["Dense MXFP8 quantize"]  # as in the run
        self._bf16_gemms = own
        eff["Dense MXFP8 quantize"] = (
            dense / self.cluster.hbm_bw / seconds if self.dense_mxfp8 else 1.0
        )
        if self.climb_traces:
            for k, scale in _CLIMB_TIME_SCALE.items():
                if k in eff and (k != "Attention residuals" or self.triton_attnres):
                    eff[k] /= scale
        return eff

    def memory_bound(self, c: StepConfig) -> tuple[float, float, float]:
        hbm, eff = self.cluster.hbm_bw, self._class_eff
        nm = self.nonmatmul_bytes(c, split_weights=True)
        wq = nm.pop("MXFP8 quantize (weights)")
        dwq = nm.pop("Dense MXFP8 quantize (weights)")
        t = {k: b / hbm / eff[k] for k, b in nm.items()}
        once = t.pop("FSDP buffer copies") if c.pp > 1 or c.zero1 else 0.0
        weights = (
            wq / hbm / eff["MXFP8 quantize"]
            + dwq / hbm / eff["Dense MXFP8 quantize"]
            + t.get("FSDP buffer copies", 0.0)
        )
        if self.climb_traces:
            # the weights' quantization is part of its class's time above
            w_scale = _CLIMB_TIME_SCALE["weights"]
            q = (
                wq / hbm / eff["MXFP8 quantize"]
                + dwq / hbm / eff["Dense MXFP8 quantize"]
            )
            t["MXFP8 quantize"] -= (1 - w_scale) * wq / hbm / eff["MXFP8 quantize"]
            t["Dense MXFP8 quantize"] -= (
                (1 - w_scale) * dwq / hbm / eff["Dense MXFP8 quantize"]
            )
            weights -= (1 - w_scale) * q
        wfrac = weights / sum(t.values())
        calls = self.num_layers / c.pp * c.num_microbatches
        return sum(t.values()) / calls * c.compute_scale, once * c.compute_scale, wfrac

    # ------------------------------------------------------------ hooks
    def cp_comm(self, c: StepConfig, i: int, cluster: Cluster) -> float:
        """MLA: Ulysses all-to-alls of q, k, v and the output; KDA: the
        recurrent state, an all-gather of H / tp x K x K fp32 per sequence."""
        if i in self.mla_layers:
            per_tok = H / c.tp * (2 * (DN + DR) + 2 * DV) * 2
            return cluster.collective_time(
                "alltoall", c.local_tokens * per_tok, c.cp, "nvlink"
            )
        state = c.rows * c.cp * H / c.tp * K * K * 4
        return cluster.collective_time("allgather", state, c.cp, "nvlink")

    def hop_bytes(self, c: StepConfig, vstages: list[list[int]], q: int) -> float:
        """The hidden state (carrying the current block's partial sum) plus
        attention-residual stack entries (the embedding and finished blocks):
        "chain" sends the whole stack every hop; "cache" only the entries the
        receiving rank has not seen on its previous chunk."""
        hidden = c.local_tokens * D * 2
        b = self.attn_res_block
        needed = 1 + vstages[q][0] // b
        if c.transport == "cache" and q >= c.pp:
            known = 1 + (vstages[q - c.pp][-1] + 1) // b
            return hidden * (1 + needed - known)
        if c.transport not in ("chain", "cache"):
            raise ValueError(f"unknown transport {c.transport!r}")
        return hidden * (1 + needed)

    def stage_extras(self, c: StepConfig, layers) -> dict[str, float]:
        out = {}
        if layers[0] == 0:  # embedding (memory-bound) on the first stage
            out["memory"] = (4 + 10) * c.local_tokens * D / self.cluster.hbm_bw
        if layers[-1] == self.num_layers - 1:  # LM head (bf16, measured), no remat
            t = (
                6
                * c.gemm_tokens
                * V
                * D
                / c.tp
                / (
                    log_interp(
                        sorted((float(k), x) for k, x in self.lm.items()), c.gemm_tokens
                    )
                    * 1e12
                )
            )
            out["compute"] = t * c.compute_scale
        return out

    def optimizer_seconds(self, c: StepConfig) -> float:
        """DistMuon's step, measured in fake-PG steps at 8K on 512 GPUs
        (FSDP 512 + EP 64: 0.82 s; PP: 0.50 s). Its work is per parameter
        shard, so it scales with 512 / num_gpus."""
        return (0.82 if c.pp == 1 else 0.50) * REF_GPUS / c.num_gpus
