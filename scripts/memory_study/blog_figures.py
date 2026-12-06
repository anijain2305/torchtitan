# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Static SVG figures for the blog drafts, referenced as `::: figure <name>`."""

import html

INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#fcfcfb"
KDA, MLA, STACK, PARTIAL = "#2a78d6", "#eb6834", "#4a3aa7", "#1baf7a"
FONT = 'font-family="system-ui, -apple-system, Segoe UI, sans-serif"'

NUM_LAYERS, BLOCK = 93, 12
MLA_LAYERS = set(range(3, 92, 4)) | {92}


def _text(x, y, s, size=12, fill=INK2, anchor="start", weight=400):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}" {FONT}>{html.escape(s)}</text>')


def layer_strip() -> str:
    """93 layers in 8 attention-residual blocks of 12 (one outlined row per
    block), KDA vs MLA, between the token embedding and the output (a last
    mix over the stack and the partial, final norm, LM head); each finished
    block's sum becomes a stack entry."""
    cw, ch, gap, pad, rgap, left, top = 46, 28, 3, 5, 12, 150, 8
    rows = (NUM_LAYERS + BLOCK - 1) // BLOCK
    bar_w = BLOCK * (cw + gap) - gap
    chip_x = left + bar_w + pad + 26
    chip_w = 96
    w = chip_x + chip_w + 8
    rh = ch + 2 * pad  # one block's outlined row
    h = top + 2 * (ch + rgap) + rows * (rh + rgap) + 62
    out = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" '
        f'aria-label="Kimi K3: token embedding, 93 layers (69 KDA and 24 MLA) in 8 attention-residual '
        f'blocks of 12, each block\'s sum joining the stack, then a final mix, norm and LM head">',
        '<defs><marker id="ls-arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" '
        f'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{STACK}"/></marker></defs>',
    ]

    def end_bar(y, label):
        out.append(f'<rect x="{left}" y="{y}" width="{bar_w}" height="{ch}" rx="4" fill="{MUTED}" fill-opacity="0.35"/>')
        out.append(_text(left + bar_w / 2, y + ch / 2 + 4, label, 12, INK, "middle", 600))

    def chip(y, label):
        out.append(f'<rect x="{chip_x}" y="{y}" width="{chip_w}" height="{ch}" rx="6" fill="{STACK}" '
                   f'fill-opacity="0.12" stroke="{STACK}" stroke-width="1.3"/>')
        out.append(_text(chip_x + chip_w / 2, y + ch / 2 + 4, label, 11, INK, "middle", 600))

    end_bar(top, "Token embedding")
    out.append(f'<path d="M{left + bar_w + 2},{top + ch / 2} L{chip_x - 2},{top + ch / 2}" stroke="{STACK}" '
               'stroke-width="1.3" marker-end="url(#ls-arr)"/>')
    chip(top, "stack entry 0")
    top += ch + rgap
    for r in range(rows):
        y = top + r * (rh + rgap)
        first, last = r * BLOCK, min(NUM_LAYERS, (r + 1) * BLOCK) - 1
        n = last - first + 1
        bw = n * (cw + gap) - gap + 2 * pad
        out.append(f'<rect x="{left - pad}" y="{y}" width="{bw}" height="{rh}" rx="7" fill="{STACK}" '
                   f'fill-opacity="0.05" stroke="{STACK}" stroke-width="1.3"/>')
        out.append(_text(left - pad - 10, y + rh / 2 - 2, f"AttnRes block {r}", 12, INK, "end", 600))
        out.append(_text(left - pad - 10, y + rh / 2 + 13, f"layers {first}-{last}", 11, MUTED, "end"))
        for c in range(n):
            i = first + c
            x = left + c * (cw + gap)
            kind = "MLA" if i in MLA_LAYERS else "KDA"
            tip = f"Layer {i}: {kind} attention, {'dense FFN' if i == 0 else 'MoE'}"
            out.append(
                f'<g><title>{tip}</title><rect x="{x}" y="{y + pad}" width="{cw}" height="{ch}" rx="4" '
                f'fill="{MLA if kind == "MLA" else KDA}" fill-opacity="{0.9 if kind == "MLA" else 0.8}"/>'
            )
            out.append(_text(x + cw / 2, y + pad + ch / 2 + 4, str(i) + ("*" if i == 0 else ""),
                             11, "#ffffff", "middle", 600))
            out.append("</g>")
        cy = y + rh / 2
        if r < rows - 1:  # the block's sum joins the stack when the next block starts
            out.append(f'<path d="M{left - pad + bw + 2},{cy} L{chip_x - 2},{cy}" stroke="{STACK}" '
                       'stroke-width="1.3" marker-end="url(#ls-arr)"/>')
            chip(cy - ch / 2, f"stack entry {r + 1}")
        else:
            out.append(_text(chip_x + chip_w / 2, cy + 4, "(the partial)", 11, MUTED, "middle"))
    end_bar(top + rows * (rh + rgap), "Mix of all stack entries and the partial, final norm, LM head")
    ly = h - 34
    out.append(f'<rect x="{left}" y="{ly - 10}" width="12" height="12" rx="2" fill="{KDA}" fill-opacity="0.8"/>')
    out.append(_text(left + 18, ly, "KDA (linear attention), 69 layers", 12, INK2))
    out.append(f'<rect x="{left + 250}" y="{ly - 10}" width="12" height="12" rx="2" fill="{MLA}" fill-opacity="0.9"/>')
    out.append(_text(left + 268, ly, "MLA (full attention), 24 layers", 12, INK2))
    out.append(f'<rect x="{left + 490}" y="{ly - 10}" width="12" height="12" rx="2" fill="{STACK}" '
               f'fill-opacity="0.12" stroke="{STACK}" stroke-width="1.2"/>')
    out.append(_text(left + 508, ly, "attention-residual block / stack", 12, INK2))
    out.append(_text(left, ly + 20, "* layer 0 has a dense FFN instead of MoE", 12, MUTED))
    out.append("</svg>")
    return "\n".join(out)


def attention_residuals() -> str:
    """How a sublayer inside block 2 builds its input: score every source
    (stack entries and the block's partial sum) with a learned vector, softmax
    over sources per token, mix; its output is added to the partial. At each
    block boundary the partial joins the stack and a new partial starts."""
    w, h = 900, 420
    out = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" '
        'aria-label="Attention residuals: a sublayer in block 2 mixes the embedding, the sums of blocks 0 '
        'and 1 and the partial sum of block 2, weighted by a softmax over learned scores; its output is '
        'added to the partial, which joins the stack when the block ends">',
        '<defs><marker id="ar-arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{MUTED}"/></marker>'
        '<marker id="ar-arr-g" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{PARTIAL}"/></marker>'
        '<marker id="ar-arr-s" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{STACK}"/></marker></defs>',
    ]

    def box(x, y, bw, bh, color=INK2, fill=SURFACE, dash=False, op=1.0):
        d = ' stroke-dasharray="5 3"' if dash else ""
        out.append(f'<rect x="{x}" y="{y}" width="{bw}" height="{bh}" rx="7" fill="{fill}" '
                   f'fill-opacity="{op}" stroke="{color}" stroke-width="1.5"{d}/>')

    def arrow(d, color=MUTED, marker="ar-arr"):
        out.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.4" marker-end="url(#{marker})"/>')

    # --- sources: the stack and the partial
    sx, sw, sh, sy = 20, 200, 34, 52
    out.append(_text(sx, 24, "Sources", 13, INK, weight=600))
    out.append(_text(sx, 40, "for a sublayer in block 2", 11, MUTED))
    src = [("Embedding", STACK, False), ("Block 0: sum of layers 0-11", STACK, False),
           ("Block 1: sum of layers 12-23", STACK, False), ("Partial: block 2 so far", PARTIAL, True)]
    ys = []
    for k, (label, color, dash) in enumerate(src):
        y = sy + k * (sh + 8) + (14 if dash else 0)
        ys.append(y + sh / 2)
        box(sx, y, sw, sh, color, color, dash, 0.12)
        out.append(_text(sx + 10, y + sh / 2 + 4, label, 12, INK))
    out.append(f'<rect x="{sx - 6}" y="{sy - 6}" width="{sw + 12}" height="{3 * (sh + 8) + 4}" rx="9" '
               f'fill="none" stroke="{STACK}" stroke-width="1" stroke-dasharray="2 3"/>')
    out.append(_text(sx + sw + 10, sy + 6, "stack", 11, STACK, weight=600))

    # --- scoring, softmax, mix
    cx, cw_, cy, chh = 300, 250, 46, 172
    box(cx, cy, cw_, chh)
    out.append(_text(cx + cw_ / 2, cy + 24, "Mix the sources", 13, INK, "middle", 600))
    lines = [("score each source:", INK2), ("s_i = w \u00b7 RMSNorm(source_i)", INK),
             ("(w: learned, one per sublayer)", MUTED), ("", INK2),
             ("weights: softmax of s over sources", INK2), ("(per token)", MUTED), ("", INK2),
             ("input = \u03a3 weight_i \u00d7 source_i", INK)]
    for k, (t, col) in enumerate(lines):
        if t:
            out.append(_text(cx + cw_ / 2, cy + 46 + k * 14, t, 12, col, "middle"))
    for y in ys:
        arrow(f"M{sx + sw},{y} C{sx + sw + 40},{y} {cx - 40},{cy + chh / 2} {cx},{cy + chh / 2}")

    # --- the sublayer
    lx, lw = 610, 260
    box(lx, cy + 30, lw, 90)
    out.append(_text(lx + lw / 2, cy + 70, "Norm, then attention", 13, INK, "middle", 600))
    out.append(_text(lx + lw / 2, cy + 90, "(or the FFN / MoE)", 12, INK2, "middle"))
    arrow(f"M{cx + cw_},{cy + chh / 2} L{lx},{cy + chh / 2}")

    # --- output added to the partial
    pb = ys[3] + sh / 2
    route = pb + 26
    out.append(f'<path d="M{lx + lw / 2},{cy + 120} L{lx + lw / 2},{route} L{sx + sw / 2},{route} '
               f'L{sx + sw / 2},{pb + 2}" fill="none" stroke="{PARTIAL}" stroke-width="1.5" '
               'marker-end="url(#ar-arr-g)"/>')
    out.append(_text(lx + lw / 2 - 10, route - 8, "output is added to the partial (the residual stream)",
                     12, INK2, "end"))

    # --- block boundary
    by = route + 40
    out.append(f'<line x1="{sx}" y1="{by - 14}" x2="{w - 20}" y2="{by - 14}" stroke="{GRID}"/>')
    out.append(_text(sx, by + 6, "At each block boundary (every 12 layers)", 13, INK, weight=600))
    bx, bw2, bh2, row = sx, 150, 32, by + 26
    box(bx, row, bw2, bh2, PARTIAL, PARTIAL, True, 0.12)
    out.append(_text(bx + bw2 / 2, row + 20, "Partial: all of block 2", 11, INK, "middle"))
    arrow(f"M{bx + bw2},{row + bh2 / 2} L{bx + bw2 + 60},{row + bh2 / 2}", STACK, "ar-arr-s")
    sx2 = bx + bw2 + 64
    box(sx2, row, 180, bh2, STACK, STACK, False, 0.12)
    out.append(_text(sx2 + 90, row + 20, "becomes stack entry 3", 11, INK, "middle"))
    out.append(_text(sx2 + 200, row + 14, "Block 3's first sublayer mixes 4 stack entries and no partial;",
                     12, INK2))
    out.append(_text(sx2 + 200, row + 30, "its output starts a new partial.", 12, INK2))
    out.append(_text(sx, h - 30, "Every layer does this twice, before its attention and before its FFN / MoE, "
                     "each with its own w.", 12, INK2))
    out.append(_text(sx, h - 12, "With 93 layers a sublayer mixes at most 9 sources: the embedding, "
                     "7 finished blocks and the partial.", 12, INK2))
    out.append("</svg>")
    return "\n".join(out)


FIGURES = {"layer-strip": layer_strip, "attention-residuals": attention_residuals}


# ---------------------------------------------------------------- log2 memory bars
import functools as _functools
import json as _json
import math as _math
from pathlib import Path as _Path

_PBJ = _json.loads((_Path(__file__).resolve().parent / "playbook_memory.json").read_text())
# One GB300: what the driver hands out of its 288 GiB (276.6 GiB), the line
# every memory figure and the playbook's memory model compare against.
GPU_BYTES = _PBJ["usable_hbm"]
GPU_LABEL = f"one GB300: {GPU_BYTES / 1e9:.0f} GB"
# CUDA context + NCCL ring/tree buffers (8 communicators), from the playbook's
# memory model: measured 9.3 GB on one GB300 node, rounded up to 10 GB.
CUDA_NCCL_BYTES = _PBJ["budget"][0]["parts"]["cuda_nccl_rings"]


def nccl_bytes() -> float:
    """CUDA context + NCCL ring/tree buffers. DistMoE's EP makes no NCCL calls,
    so no all-to-all buffers (NCCL creates them on a communicator's first
    point-to-point or all-to-all)."""
    return CUDA_NCCL_BYTES


COLORS = {"experts": "#2a78d6", "attention": "#eb6834", "other": "#1baf7a", "acts": "#eda100",
          "acts_full": "#9a6400", "weights": "#e87ba4", "grads": "#008300", "optstate": "#4a3aa7"}


def _data():
    return _json.loads((_Path(__file__).resolve().parent / "kimi_k3_data.json").read_text())


def _dec(n: float) -> str:
    for unit, div in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6)):
        if n >= div:
            v = n / div
            return f"{v:.2f} {unit}" if v < 10 else (f"{v:.1f} {unit}" if v < 100 else f"{v:.0f} {unit}")
    return f"{n:.0f} B"


def log2_bars(rows, aria, lo=30, hi=45, legend=None) -> str:
    """Horizontal bars on a log2 axis (one gridline per factor of 2; decimal
    labels with ticks at every power of 10) with a line at one GB300. rows: (label, bytes, color), or
    (label, [(bytes, color, part label), ...], None) for a bar stacked from parts
    (each part's length on the log axis is the increase it adds). An optional
    4th element replaces the value printed at the bar's end."""
    lab, w, bar, gap, top = 250, 760, 22, 10, 24  # w leaves room for the last axis label
    leg_rows, cur, cw = [], [], 40
    for name, color in legend or []:
        iw = 18 + 6.3 * len(name) + 22
        if cur and cw + iw > w - 10:
            leg_rows.append(cur); cur, cw = [], 40
        cur.append((name, color, cw)); cw += iw
    if cur:
        leg_rows.append(cur)
    h = top + len(rows) * (bar + gap) + 40 + 22 * len(leg_rows)
    axis_y = h - 18 - 22 * len(leg_rows)
    x = lambda b: lab + (w - lab - 64) * (_math.log2(max(b, 2 ** lo)) - lo) / (hi - lo)
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{html.escape(aria)}">']
    for e in range(lo, hi + 1):  # one gridline per factor of 2
        out.append(f'<line x1="{x(2 ** e):.1f}" x2="{x(2 ** e):.1f}" y1="{top - 6}" y2="{axis_y - 16}" '
                   f'stroke="{GRID}"/>')
    for k in range(6, 16):  # decimal labels, with a tick, at every power of 10
        v = 10 ** k
        if 2 ** lo <= v <= 2 ** hi:
            unit, div = ("TB", 1e12) if v >= 1e12 else ("GB", 1e9) if v >= 1e9 else ("MB", 1e6)
            out.append(f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{axis_y - 16}" y2="{axis_y - 11}" '
                       f'stroke="{MUTED}"/>')
            out.append(_text(x(v), axis_y, f"{v / div:.0f} {unit}", 11, MUTED, "middle"))
    gx = x(GPU_BYTES)
    out.append(f'<line x1="{gx:.1f}" x2="{gx:.1f}" y1="{top - 14}" y2="{axis_y - 16}" stroke="{INK}" stroke-width="1.5" '
               'stroke-dasharray="4 3"/>')
    out.append(_text(gx + 4, top - 12, GPU_LABEL, 11, INK))
    for k, (label, b, color, *text) in enumerate(rows):
        y = top + k * (bar + gap)
        out.append(_text(lab - 10, y + bar / 2 + 4, label, 12, INK2, "end"))
        if isinstance(b, list):
            parts, b = b, sum(p[0] for p in b)
            tip = "; ".join(f"{pl} {_dec(pb)}" for pb, _, pl in parts)
            out.append(f'<g><title>{html.escape(label)}: {_dec(b)} ({html.escape(tip)})</title>')
            start = 0.0
            for i, (pb, pc, _) in enumerate(parts):
                x0, x1 = (lab if i == 0 else x(start)), x(start + pb)
                out.append(f'<rect x="{x0:.1f}" y="{y}" width="{x1 - x0:.1f}" height="{bar}" '
                           f'rx="{4 if i in (0, len(parts) - 1) else 0}" fill="{pc}"/>')
                start += pb
            out.append("</g>")
        else:
            out.append(f'<g><title>{html.escape(label)}: {_dec(b)}</title>'
                       f'<rect x="{lab}" y="{y}" width="{x(b) - lab:.1f}" height="{bar}" rx="4" fill="{color}"/></g>')
        out.append(_text(x(b) + 6, y + bar / 2 + 4, text[0] if text else _dec(b), 12, INK, weight=600)
                   .replace("<text ", '<text stroke="#f9f9f7" stroke-width="4" paint-order="stroke" ', 1))
    for r, entries in enumerate(leg_rows):
        ly = h - 22 * (len(leg_rows) - r) + 10
        for name, color, lx in entries:
            out.append(f'<rect x="{lx}" y="{ly - 10}" width="12" height="12" rx="2" fill="{color}"/>')
            out.append(_text(lx + 18, ly, name, 12, INK2))
    out.append("</svg>")
    return "\n".join(out)


def memory_weights_bf16() -> str:
    """fp32 weights by component and one 8K sequence's saved activations."""
    d = _data()
    w = d["persistent"]["model"]["weights"]  # fp32 bytes
    acts = d["contexts"]["8K"]["activations"]["total"]
    return log2_bars([("Routed experts (weights)", w["routed"], COLORS["experts"]),
                      ("Saved activations, one 8K sequence", acts, COLORS["acts"]),
                      ("Attention (weights)", w["attention"], COLORS["attention"]),
                      ("Shared experts (weights)", w["shared"], COLORS["other"]),
                      ("Everything else (weights)", w["others"], "#c3c2b7")],
                     "fp32 weights by component and saved activations, log2 axis")


def _ctx_base(ctx: str) -> tuple[str, float]:
    """(measured context, scale): 64K is twice the 32K measurement. Every
    stashed tensor here is linear in tokens (FlashAttention keeps O(S) state,
    KDA its chunk states), and DistMoE's scratch measured 3.99x from 8K to 32K."""
    return ("32K", 2.0) if ctx == "64K" else (ctx, 1.0)


def memory_by_kind(ctx: str = "8K") -> str:
    """Persistent state by kind and one sequence's saved activations."""
    d = _data()
    P = d["persistent"]["model"]
    tot = lambda k: sum(P[k].values())
    base, f = _ctx_base(ctx)
    acts = d["contexts"][base]["activations"]["total"] * f
    return log2_bars([("Master weights + optimizer (fp32)", tot("weights") + tot("state"), COLORS["optstate"]),
                      ("Gradients (fp32)", tot("grads"), COLORS["grads"]),
                      (f"Stashed activations, one {ctx} sequence", acts, COLORS["acts"])],
                     f"persistent state by kind and saved activations at {ctx}, log2 axis")


# DistMoE runs (8-layer model, FSDP + EP 64, fake PG, nothing rematerialized,
# DistMoE recomputing its intermediates, the default), one per context.
DISTMOE_NONE_RUNS = {"8K": "remat_policy_8k_none_fixedptrs.json", "32K": "remat_policy_32k_none.json"}
# DistMoE's scratch with MXFP8 experts (the study's precision): dist_moe.plan_memory
# with BlockScaledFormat.MXFP8_E4M3 (staged), capacity factor 4, EP 64,
# intermediate_dim 3072 (dist_moe b76e0e0 + the routing-pointer fix). The bf16
# planner values (23.6 / 94.5 GB) are in kimi_k3_data.json.
DISTMOE_SCRATCH_MXFP8 = {"8K": 22.22e9, "32K": 88.65e9}


def distmoe_recompute(ctx: str) -> float:
    """One sequence's stash with DistMoE recomputing (nothing else
    rematerialized), scaled from the 8-layer run to 93 layers."""
    return scaled_stash(DISTMOE_NONE_RUNS[ctx])


def scaled_stash(run: str) -> float:
    """One sequence's stash from an 8-layer remat-policy run, scaled to 93
    layers: layer 0 (KDA + dense FFN) + 68 x the mean KDA + MoE layer (layers 1,
    2, 4-6) + 24 x the mean MLA + MoE layer (layers 3, 7)."""
    g = _bench(run)["allocated_growth_per_layer"]
    kda = [g[f"layers.{i}"] for i in (1, 2, 4, 5, 6)]
    mla = [g[f"layers.{i}"] for i in (3, 7)]
    return g["layers.0"] + 68 * sum(kda) / len(kda) + 24 * sum(mla) / len(mla)


def distmoe_keep_all(ctx: str) -> float:
    """The same with DistMoE keeping its intermediates: plus one MoE layer's
    activation slots at capacity factor 1.0 (balanced routing; measured in
    bench/dist_moe_slots_<ctx>.json) for each of the 92 MoE layers."""
    rows = {r["slot"]: r for r in _bench(f"dist_moe_slots_{ctx.lower()}.json")["rows"]}
    return distmoe_recompute(ctx) + MOE_LAYERS * (rows[1.0]["context_bytes"] - rows[None]["context_bytes"])


def activations_distmoe(ctx: str = "8K") -> str:
    """One sequence's activations, nothing else rematerialized, on a linear
    axis: first without DistMoE (PyTorch stashes the routed experts like any
    layer; the fake-tensor inventory), then DistMoE's two extremes (measured
    runs), every MoE layer stashing or every MoE layer recomputing: the rest of
    the model's stash, DistMoE's stashed inputs, its output (stashed for the
    next ops), its intermediates (only when stashed) and its scratch."""
    d = _data()
    base, f = _ctx_base(ctx)
    dm = d["cp_sweep"][base]["1"]["nopp_f4"]
    acts = d["contexts"][base]["activations"]
    routed_naive = f * sum(acts[k]["count"] * next(c["bytes"] for c in acts[k]["components"] if c["key"] == "routed")
                           for k in ("kda_layer", "mla_layer"))
    acts_total = f * acts["total"]
    inputs, output = f * dm["saved"], f * dm["output"]
    rec = f * distmoe_recompute(base)
    rest = rec - inputs - output
    inter = f * distmoe_keep_all(base) - rec
    scratch = f * DISTMOE_SCRATCH_MXFP8[base]
    c_rest, c_in, c_out, c_int, c_sc = "#c3c2b7", "#1baf7a", "#eb6834", "#2a78d6", "#e87ba4"
    c_naive = "#eda100"
    base = [(rest, c_rest, "rest of the model"), (inputs, c_in, "DistMoE inputs"),
            (output, c_out, "DistMoE output")]
    return linear_stacked_bars(
        [("No DistMoE", [(acts_total - routed_naive, c_rest, "rest of the model"),
                         (routed_naive, c_naive, "routed experts")]),
         ("DistMoE, all stash", base + [(inter, c_int, "DistMoE intermediates"),
                                        (scratch, c_sc, "DistMoE scratch")]),
         ("DistMoE, all recompute (our setting)", base + [(scratch, c_sc, "DistMoE scratch")])],
        f"activations of one {ctx} sequence, without DistMoE and with DistMoE's MoE layers all stashing or "
        "all recomputing, by part",
        legend=[("Rest of the model", c_rest), ("Routed experts, stashed by PyTorch", c_naive),
                ("DistMoE inputs", c_in), ("DistMoE output", c_out),
                ("DistMoE intermediates", c_int), ("DistMoE scratch", c_sc)])


def _frontier_8k(weights: float) -> dict:
    """Paths for FSDP + EP 64 at 8K (CUDA graphs, full depth): remat only,
    greedy (with the undo step) and full remat, from no remat. Points that do
    not fit were not run at full depth; they are estimated from measured
    differences."""
    peaks = _bench("ladder_8k/peak_memory.json")["peak_reserved_gib"]
    run = lambda r: (peaks[r] * 2**30, _bench(f"ladder_8k/{r}.json")["fwd_bwd_span_s"])
    sel, att_ff, full = run("rperf_sel"), run("rperf_off_attn_ff"), run("rperf_full")
    undo = run("rperf_off_attn_ff_dm0.4")  # greedy's undo step: 40% of DistMoE's buffer back (0.5 does not fit)
    # steps not run at full depth, from measured differences:
    #  - recomputing attention: no remat's extra stash over selective (8-layer policy
    #    runs scaled to 93 layers), time from the 8-layer no-remat / selective ratio;
    #  - DistMoE keeping its intermediates: one MoE layer's slots at capacity
    #    factor 1.0 and its forward + backward saving (bench/dist_moe_slots_8k.json)
    #    x 92 MoE layers x the step's microbatches;
    #  - the free offload: the measured step from selective to + offload attention + FF.
    att_bytes = scaled_stash("remat_policy_8k_none_fixedptrs.json") - scaled_stash(
        "remat_policy_8k_selective_fixedptrs.json")
    att_time = sel[1] * (1 - _bench("ladder_8k/rperf8_none.json")["fwd_bwd_span_s"]
                         / _bench("ladder_8k/rperf8_sel.json")["fwd_bwd_span_s"])
    slots = {r["slot"]: r for r in _bench("dist_moe_slots_8k.json")["rows"]}
    dm_bytes = MOE_LAYERS * (slots[1.0]["context_bytes"] - slots[None]["context_bytes"])
    dm_time = (MOE_LAYERS * _data()["global_tokens"] / 8192 / 512
               * ((slots[None]["fwd_ms"] + slots[None]["bwd_ms"]) - (slots[1.0]["fwd_ms"] + slots[1.0]["bwd_ms"])) / 1e3)
    off_bytes, off_time = sel[0] - att_ff[0], att_ff[1] - sel[1]
    dm_only = (sel[0] + att_bytes, sel[1] - att_time)          # no remat but DistMoE recomputing
    none = (dm_only[0] + dm_bytes, dm_only[1] - dm_time)       # nothing recomputed
    off_free = (none[0] - off_bytes, none[1] + off_time)       # + the free offload
    off_dm = (off_free[0] - dm_bytes, off_free[1] + dm_time)   # + DistMoE recomputes
    return {"none": none, "x1": 750e9, "y": (17.5, 21.5), "paths": [
        ("Greedy", "#2a78d6", [(none, True), (off_free, True), (off_dm, True), (att_ff, False), (undo, False)],
         "(1) free offload, (2) DistMoE recomputes, (3) recompute attention, (4) undo: 40% of DistMoE's "
         "buffer back", (-10, 24, "end"), True),
        ("Remat only", "#eb6834", [(none, True), (dm_only, True), (sel, False)],
         "DistMoE recomputes, then recompute attention", (10, -12, "start"), False),
        ("Full remat", "#1baf7a", [(none, True), (full, False)], "recompute every layer", (10, -12, "start"), False),
    ]}


# Host memory per GPU on a GB300 node: two Grace CPUs with 956 GB between them,
# shared by four GPUs (free -g on the study's devserver); an upper bound on what
# one GPU can offload.
HOST_BYTES_PER_GPU = 956e9 / 4


def _frontier_32k(weights: float) -> dict:
    """Paths for FSDP + EP 64 at 32K, CP 1 (eager, full depth). Anchored on the
    two measured runs, full remat and full remat + offload block inputs;
    estimated points add the 32K 8-layer stash differences to the full-remat
    peak, with times scaled by the 8K step ratios. Greedy's free offload is
    capped by host memory, so it cannot get under the budget."""
    runs = _bench("ladder_32k/eager_runs.json")["runs"]
    # full remat sits at the memory limit, where allocator retries set its time
    # (bench/ladder_32k/eager_runs.json); without them it is no slower than with
    # the block inputs offloaded, whose copies hide behind compute
    full_block = (runs["full_block"]["peak_reserved_gib"] * 2**30, runs["full_block"]["step_s"])
    full = (runs["full"]["peak_reserved_gib"] * 2**30, full_block[1])
    st = lambda r: scaled_stash(f"remat_policy_32k_{r}.json")
    r8 = lambda r: _bench(f"ladder_8k/rperf8_{r}.json")["fwd_bwd_span_s"] / _bench("ladder_8k/rperf8_full.json")["fwd_bwd_span_s"]
    slots = {r["slot"]: r for r in _bench("dist_moe_slots_32k.json")["rows"]}
    dm_bytes = MOE_LAYERS * (slots[1.0]["context_bytes"] - slots[None]["context_bytes"])
    dm_time = (MOE_LAYERS * _data()["global_tokens"] / 32768 / 512
               * ((slots[None]["fwd_ms"] + slots[None]["bwd_ms"]) - (slots[1.0]["fwd_ms"] + slots[1.0]["bwd_ms"])) / 1e3)
    sel = (full[0] + st("sel") - st("full"), full[1] * r8("sel"))
    dm_only = (full[0] + st("none") - st("full"), full[1] * r8("none"))
    none = (dm_only[0] + dm_bytes, dm_only[1] - dm_time)
    # greedy: offload as much as the host can hold, then DistMoE recomputes, then recompute attention
    off_free = (none[0] - HOST_BYTES_PER_GPU, none[1])
    off_dm = (off_free[0] - dm_bytes, off_free[1] + dm_time)
    greedy_end = (sel[0] - HOST_BYTES_PER_GPU, sel[1])
    return {"none": none, "x1": 3000e9, "y": (17.0, 22.5), "paths": [
        ("Greedy", "#2a78d6", [(none, True), (off_free, True), (off_dm, True), (greedy_end, True)],
         "offload what the host can hold (~240 GB), DistMoE recomputes, recompute attention: does not fit",
         None, False),
        ("Remat only", "#eb6834", [(none, True), (dm_only, True), (sel, True)],
         "DistMoE recomputes, then recompute attention: does not fit", None, False),
        ("Full remat", "#1baf7a", [(none, True), (full, False), (full_block, False)],
         "recompute every layer (at the line), then offload the block inputs", (10, 24, "start"), False),
    ]}


def remat_offload_frontier(ctx: str = "8K") -> str:
    """Paths from no remat to under the activation budget FSDP + EP 64 leaves:
    step time against memory for activations (peak minus the weight
    footprint). Points are measured at full depth or estimated from measured
    differences (not distinguished on the chart); at 8K the greedy path's steps
    are numbered."""
    fsdp = zero_parts("8K")[-1]
    weights = sum(fsdp["persistent"]) + sum(fsdp["working"])
    budget = GPU_BYTES - weights
    f = (_frontier_8k if ctx == "8K" else _frontier_32k)(weights)
    paths, none = f["paths"], f["none"]
    act = lambda p: p[0] - weights
    w, h, l, r, t, b = 760, 390, 70, 40, 30, 110
    x0, x1 = 0.0, f["x1"]
    y0, y1 = f["y"]
    X = lambda v: l + (w - l - r) * (v - x0) / (x1 - x0)
    Y = lambda v: h - b - (h - t - b) * (v - y0) / (y1 - y0)
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="paths from no remat to under the '
           f'activation budget at {ctx}: step time against memory for activations">']
    xstep = 100e9 if x1 <= 1e12 else 500e9
    k = 0.0
    while k <= x1 + 1:
        out.append(f'<line x1="{X(k):.1f}" x2="{X(k):.1f}" y1="{t}" y2="{h - b}" stroke="{GRID}"/>')
        out.append(_text(X(k), h - b + 18, f"{k / 1e9:.0f} GB" if k < 1e12 else f"{k / 1e12:g} TB", 11, MUTED, "middle"))
        k += xstep
    ystep = 0.5 if y1 - y0 <= 5 else 1.0
    yv = y0
    while yv <= y1 + 1e-9:
        out.append(f'<line x1="{l}" x2="{w - r}" y1="{Y(yv):.1f}" y2="{Y(yv):.1f}" stroke="{GRID}"/>')
        out.append(_text(l - 8, Y(yv) + 4, f"{yv:.1f} s", 11, MUTED, "end"))
        yv += ystep
    out.append(_text(l + (w - l - r) / 2, h - b + 38,
                     "memory for activations per GPU (peak minus the weight footprint)", 11, MUTED, "middle"))
    out.append(_text(l - 8, t - 12, "step time (forward + backward)", 11, MUTED, "start"))
    gx = X(budget)
    out.append(f'<line x1="{gx:.1f}" x2="{gx:.1f}" y1="{t}" y2="{h - b}" stroke="{INK}" stroke-width="1.5" '
               'stroke-dasharray="4 3"/>')
    out.append(_text(gx + 4, t + 44, f"budget left by FSDP + EP 64: {_dec(budget)}", 11, INK))
    halo = lambda txt: txt.replace("<text ", '<text stroke="#f9f9f7" stroke-width="4" paint-order="stroke" ', 1)
    for name, c, pts, _, place, numbered in paths:
        fwd = pts[:-1] if numbered else pts  # with numbered steps, the last segment is the undo step: dashed
        out.append(f'<polyline fill="none" stroke="{c}" stroke-width="2" points="'
                   + " ".join(f"{X(act(p)):.1f},{Y(p[1]):.1f}" for p, _ in fwd) + '"/>')
        if numbered:
            out.append(f'<polyline fill="none" stroke="{c}" stroke-width="2" stroke-dasharray="5 4" points="'
                       + " ".join(f"{X(act(p)):.1f},{Y(p[1]):.1f}" for p, _ in pts[-2:]) + '"/>')
        for p, est in pts[1:]:
            out.append(f'<g><title>{html.escape(name)}: {p[1]:.2f} s, {_dec(act(p))} for activations'
                       f'</title><circle cx="{X(act(p)):.1f}" cy="{Y(p[1]):.1f}" '
                       f'r="6" fill="{c}" stroke="{c}" stroke-width="2"/></g>')
        if numbered:  # numbered badges: the order of the greedy steps
            for n, ((p, _), (bx, by)) in enumerate(zip(pts[1:], ((0, 17), (0, 17), (-15, -13), (-14, -15))), 1):
                cx, cy = X(act(p)) + bx, Y(p[1]) + by
                out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="8" fill="{c}"/>')
                out.append(_text(cx, cy + 4, str(n), 11, "#ffffff", "middle", weight=700))
        if place is None:  # verdict in the legend instead
            continue
        dx, dy, anchor = place
        p, est = pts[-1]
        fits = act(p) <= budget * 1.01  # within 1% counts as at the line
        tag = f"{p[1]:.2f} s" if fits else "does not fit"
        out.append(halo(_text(X(act(p)) + dx, Y(p[1]) + dy, f"{name}: {tag}", 12, INK, anchor, weight=600)))
    x, y = X(act(none)), Y(none[1])  # the shared start
    out.append(f'<g><title>No remat: {none[1]:.2f} s, {_dec(act(none))} for activations</title>'
               f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{INK}" stroke="{INK}" stroke-width="2"/></g>')
    out.append(halo(_text(x + 10, y + 24, "No remat", 12, INK, "end", weight=600)))
    for i, (name, c, _, desc, _, _) in enumerate(paths):  # legend: each path's steps
        ly = h - b + 62 + 16 * i
        out.append(f'<line x1="{l}" x2="{l + 18}" y1="{ly - 4}" y2="{ly - 4}" stroke="{c}" stroke-width="3"/>')
        out.append(_text(l + 24, ly, f"{name}: {desc}", 11, INK2))
    out.append("</svg>")
    return "".join(out)


def memory_remat(ctx: str = "8K") -> str:
    """Saved activations of one sequence at each remat level; full remat as its
    stash plus the recompute working set at the backward peak."""
    d = _data()
    c = d["contexts"][ctx]
    full = c["quant"]["full"]["off"]["total"]
    rws = recompute_working_set(ctx, c["seq_len"])
    return log2_bars([("No remat", c["activations"]["total"], COLORS["acts"]),
                      ("Default remat", c["remat"]["default"]["total"], COLORS["acts"]),
                      ("Full remat", [(full, COLORS["acts_full"], "stashed"),
                                      (rws, "#e87ba4", "recompute peak")], None)],
                     f"stashed activations of one {ctx} sequence by remat level, log2 axis",
                     legend=[("Stashed (no / default remat)", COLORS["acts"]), ("Stashed (full remat)", COLORS["acts_full"]),
                             ("Recompute peak (full remat)", "#e87ba4")])


def linear_stacked_bars(rows, aria, legend, top_gb=None, clip=()) -> str:
    """Stacked horizontal bars on a linear axis (GB), with a line at one GB300.
    rows: (label, [(bytes, color, part label), ...]). Rows whose label is in
    `clip` are left out of the axis range and drawn cut off at the right edge,
    with a break mark and their true total."""
    lab, w, bar, gap, top = 250, 760, 22, 10, 24
    # legend entries, wrapped into rows that fit the width
    leg_rows, cur, cw = [], [], 40
    for name, color in legend:
        iw = 18 + 6.3 * len(name) + 22
        if cur and cw + iw > w - 10:
            leg_rows.append(cur); cur, cw = [], 40
        cur.append((name, color, cw)); cw += iw
    leg_rows.append(cur)
    h = top + len(rows) * (bar + gap) + 44 + 20 * len(leg_rows)
    axis_y = h - 22 - 20 * len(leg_rows)
    vmax = top_gb * 1e9 if top_gb else max(sum(p[0] for p in parts) for l, parts in rows if l not in clip) * 1.15
    vmax = max(vmax, GPU_BYTES * 1.3)  # room for the one-GPU label
    x = lambda b: lab + (w - lab - 64) * b / vmax
    step = next(st for st in (50e9, 100e9, 250e9, 500e9, 1000e9) if vmax / st <= 9)  # at most ~9 gridlines
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{html.escape(aria)}">']
    t = 0.0
    while t <= vmax:
        out.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 6}" y2="{axis_y - 16}" stroke="{GRID}"/>')
        out.append(_text(x(t), axis_y, f"{t / 1e9:.0f} GB" if t < 1e12 else f"{t / 1e12:g} TB",
                         11, MUTED, "middle"))
        t += step
    gx = x(GPU_BYTES)
    out.append(f'<line x1="{gx:.1f}" x2="{gx:.1f}" y1="{top - 14}" y2="{axis_y - 16}" stroke="{INK}" '
               'stroke-width="1.5" stroke-dasharray="4 3"/>')
    out.append(_text(gx + 4, top - 12, GPU_LABEL, 11, INK))
    for k, (label, parts) in enumerate(rows):
        y = top + k * (bar + gap)
        total = sum(p[0] for p in parts)
        out.append(_text(lab - 10, y + bar / 2 + 4, label, 12, INK2, "end"))
        tip = "; ".join(f"{pl} {_dec(pb)}" for pb, _, pl in parts)
        out.append(f'<g><title>{html.escape(label)}: {_dec(total)} ({html.escape(tip)})</title>')
        start, edge = 0.0, x(vmax)
        for pb, pc, _ in parts:
            x0, x1 = min(x(start), edge), min(x(start + pb), edge)
            if x1 > x0:
                out.append(f'<rect x="{x0:.1f}" y="{y}" width="{max(0.5, x1 - x0 - 1):.1f}" height="{bar}" fill="{pc}"/>')
            start += pb
        clipped = x(total) > edge
        if clipped:  # break mark: two slanted white lines across the bar near its cut end
            for dx in (-14, -8):
                out.append(f'<line x1="{edge + dx - 3:.1f}" y1="{y + bar + 2}" x2="{edge + dx + 3:.1f}" y2="{y - 2}" '
                           f'stroke="#f9f9f7" stroke-width="3"/>')
        out.append("</g>")
        lx_val = edge + 6 if clipped else x(total) + 6
        out.append(_text(lx_val, y + bar / 2 + 4, _dec(total), 12, INK, weight=600)
                   .replace("<text ", '<text stroke="#f9f9f7" stroke-width="4" paint-order="stroke" ', 1))
    for r, entries in enumerate(leg_rows):
        ly = h - 20 * (len(leg_rows) - r) + 4
        for name, color, lx in entries:
            out.append(f'<rect x="{lx}" y="{ly - 10}" width="12" height="12" rx="2" fill="{color}"/>')
            out.append(_text(lx + 18, ly, name, 12, INK2))
    out.append("</svg>")
    return "\n".join(out)


def memory_distmoe(ctx: str = "8K") -> str:
    """No remat, full remat, and full remat plus DistMoE's pieces, stacked."""
    d = _data()
    c = d["contexts"][ctx]
    dm = d["cp_sweep"][ctx]["1"]["nopp_f4"]
    full = c["quant"]["full"]["off"]["total"]
    rws = recompute_working_set(ctx, c["seq_len"])
    remat = [(full, COLORS["acts_full"], "stashed"), (rws, "#e87ba4", "recompute peak")]
    moe = [(dm["saved"], "#2a78d6", "DistMoE stashed inputs"), (dm["output"], "#4a3aa7", "DistMoE outputs"),
           (dm["scratch"], "#1baf7a", "DistMoE scratch")]
    no_remat = [(c["activations"]["total"], COLORS["acts"], "stashed")]
    return linear_stacked_bars([("No remat", no_remat), ("Full remat", remat), ("Full remat + DistMoE", remat + moe)],
                               f"no remat, full remat and DistMoE memory for one {ctx} sequence, linear axis",
                               clip=("No remat",),
                               legend=[("No remat stash", COLORS["acts"]), ("Full remat stash", COLORS["acts_full"]),
                                       ("Recompute peak", "#e87ba4"), ("DistMoE inputs", "#2a78d6"),
                                       ("DistMoE outputs", "#4a3aa7"), ("DistMoE scratch", "#1baf7a")])


def memory_summary(ctx: str = "8K") -> str:
    """Where Section 3 leaves us: persistent state vs activations after full
    remat + DistMoE."""
    d = _data()
    P = d["persistent"]["model"]
    tot = lambda k: sum(P[k].values())
    c = d["contexts"][ctx]
    dm = d["cp_sweep"][ctx]["1"]["nopp_f4"]
    acts = (c["quant"]["full"]["off"]["total"] + recompute_working_set(ctx, c["seq_len"])
            + dm["saved"] + dm["output"] + dm["scratch"])
    return log2_bars([("Master weights + optimizer (fp32)", tot("weights") + tot("state"), COLORS["optstate"]),
                      ("Gradients (fp32)", tot("grads"), COLORS["grads"]),
                      (f"Activations: full remat + DistMoE ({ctx})", acts, COLORS["experts"])],
                     f"persistent state and activations at {ctx}, log2 axis")


MXFP8_WEIGHT_BYTES = 1 + 1 / 1024  # e4m3 data + one scale per 32x32 block
# MXFP8 for the routed experts (DistMoE) and the dense linears, as the 512-GB300
# runs did (the router stays bf16). False: routed experts only.
DENSE_MXFP8 = True
# The fake-PG steps behind the memory-bound table ran the dense linears in bf16,
# so that table's bytes leave out dense MXFP8 quantization (the playbook takes
# it from the 512-GB300 runs' traces).
STEPS_DENSE_MXFP8 = False


def dense_quantized_params() -> int:
    """Dense params per layer whose compute copy is MXFP8 (0 with bf16 dense)."""
    return _data()["mxfp8_linear_params"]["kda_block"] if DENSE_MXFP8 else 0
TOP_K, NUM_EXPERTS, MOE_LAYERS = 16, 896, 92


DISTMOE_SCRATCH_FACTOR = 4  # the study's scratch capacity factor (recipe value)


def routing_metadata(ep: int, local_experts: float, local_tokens: float) -> float:
    """Bytes DistMoE stashes per MoE layer per microbatch for its backward:
    three int64 pointer arrays (forward gather, backward gather, scatter). Each
    holds the worst case (ep x local tokens x min(top-k, local experts)
    entries), capped at the receive capacity DistMoE already enforces (scratch
    factor x the rows a balanced layer receives, local tokens x top-k), as with
    the routing-pointer fix."""
    worst = ep * local_tokens * min(TOP_K, local_experts)
    return 3 * 8 * min(worst, DISTMOE_SCRATCH_FACTOR * local_tokens * TOP_K)


def expert_padding(num_experts: float, degree: int) -> float:
    """FSDP shards the expert dimension; an uneven split is padded up to a
    multiple of the FSDP degree (14 experts over 8 GPUs -> 16)."""
    return -(-num_experts // degree) * degree / num_experts


def recompute_working_set(ctx: str, local_tokens: float) -> float:
    """In backward, full remat recomputes the layer being backpropagated: its
    intermediate activations (one KDA layer without remat, routed experts
    excluded -- DistMoE recomputes those in its own scratch) and their
    gradients, built as the intermediates are freed: about 1.5x the layer's
    stash."""
    d = _data()
    c = d["contexts"][ctx]
    layer = {x["key"]: x["bytes"] for x in c["activations"]["kda_layer"]["components"]}
    stash = sum(v for k, v in layer.items() if k != "routed")
    return 1.5 * stash * local_tokens / c["seq_len"]


def padded_state(ctx_data: dict, degree: int, pad: float) -> tuple[float, float, float]:
    """(master weights, gradients, optimizer state) per GPU when sharded
    `degree` ways, with the expert part padded by `pad`."""
    P = ctx_data["persistent"]["model"]
    part = lambda k: (sum(P[k].values()) - P[k]["routed"] + pad * P[k]["routed"]) / degree
    return part("weights"), part("grads"), part("state")


def padded_shards(ctx_data: dict, degree: int, pad: float) -> tuple[float, float]:
    """(gradients, master + optimizer) per GPU when sharded `degree` ways, with
    the expert part padded by `pad`."""
    P = ctx_data["persistent"]["model"]
    g = (sum(P["grads"].values()) - P["grads"]["routed"] + pad * P["grads"]["routed"]) / degree
    mo_r = P["weights"]["routed"] + P["state"]["routed"]
    mo = (sum(P["weights"].values()) + sum(P["state"].values()) - mo_r + pad * mo_r) / degree
    return g, mo


def zero_parts(ctx: str = "8K") -> list:
    """Per-GPU memory over 512 GPUs at each sharding step (data parallel, one
    sequence per microbatch, full remat + DistMoE), grouped by lifetime:
      - persistent: what is sharded (master weights + optimizer state, plus the
        gradient shards once gradients are sharded);
      - working: what is kept unsharded to compute (the compute copies of the
        weights -- bf16 dense, MXFP8 experts -- and unsharded gradients): the
        whole model under ZeRO-1/2, the two layers in flight under FSDP.
    Rows are dicts: label, persistent, working, activations, loop (peak from the
    chunked-loss loop, or 0), total, parts (activation parts), notes."""
    d = _data()
    P = d["persistent"]["model"]
    tot = lambda k: sum(P[k].values())
    n = sum(d["optimizers"]["params"].values())
    S = d["symbols"]
    T = d["contexts"][ctx]["seq_len"]
    c = d["contexts"][ctx]
    dm = d["cp_sweep"][ctx]["1"]["nopp_f4"]
    base_acts = c["quant"]["full"]["off"]["total"] + dm["saved"] + dm["output"] + dm["scratch"]
    quantized = d["mxfp8_linear_params"]["model"] * DENSE_MXFP8 + P["weights"]["routed"] / 4  # params in quantized matrices
    copy = MXFP8_WEIGHT_BYTES * quantized + 2 * (n - quantized)  # whole compute copy
    blk = {r["key"]: r["numel"] for r in d["scopes"]["kda_layer"]["stored"]}
    q_blk = dense_quantized_params()
    layer_w = lambda routed: MXFP8_WEIGHT_BYTES * (q_blk + routed) + 2 * (sum(blk.values()) - blk["routed"] - q_blk)
    layer_g = lambda routed: 4 * (sum(blk.values()) - blk["routed"] + routed)  # one layer's fp32 gradient
    chunks = d["chunked_loss"]
    lm = S["V"] * S["D"]
    chunk_loop = 6 * lm + T / chunks * (442e3 + 4 * S["V"]) + 4 * T * S["D"]  # 442 KB: a chunk's saves per token
    rws = recompute_working_set(ctx, T)
    G = tot("grads")
    pad = expert_padding(NUM_EXPERTS, 512)  # without EP, each layer's 896 experts over 512 GPUs
    meta1 = MOE_LAYERS * routing_metadata(1, NUM_EXPERTS, T)
    acts1 = base_acts + rws + meta1  # full remat's stash and recompute peak, DistMoE, routing indices
    W, S_ = tot("weights"), tot("state")
    m_sh, g_sh, o_sh = padded_state(d, 512, pad)
    out = []

    def row(label, persistent, working, acts, parts, loop=0, total=None, cell_notes=()):
        """cell_notes: one note per persistent + working cell (how it is sharded).
        nccl: CUDA context + NCCL's ring/tree buffers."""
        nccl = nccl_bytes()
        total = sum(persistent) + sum(working) + acts if total is None else total
        out.append({"label": label, "persistent": persistent, "working": working, "activations": acts,
                    "loop": loop, "total": total + nccl, "parts": parts, "cell_notes": cell_notes,
                    "nccl": nccl})

    # persistent: (master weights, gradients, optimizer state) at their sharded size;
    # working: (weight copies, unsharded gradient copies) kept to compute
    row("No sharding", (W, G, S_), (0, 0), acts1, (base_acts, meta1, rws),
        cell_notes=("unsharded", "unsharded", "unsharded", "", ""))
    row("ZeRO-1", (m_sh, G, o_sh), (copy, 0), acts1, (base_acts, meta1, rws),
        cell_notes=("1/512", "unsharded", "1/512", "whole model", ""))
    # ZeRO-2 reduce-scatters each layer's gradient as backward produces it, like
    # FSDP: the current layer's gradient plus the previous one's, still in flight
    row("ZeRO-2", (m_sh, g_sh, o_sh), (copy, 2 * layer_g(blk["routed"])), acts1, (base_acts, meta1, rws),
        cell_notes=("1/512", "1/512", "1/512", "whole model", f"2 layers, <b>{NUM_EXPERTS} experts</b>"))
    # FSDP overlaps communication with compute, so two layers are in flight: in
    # backward, the current and the prefetched layer's compute weights, and the
    # current layer's gradient plus the previous one's, still being reduce-scattered;
    # the layer being backpropagated is also recomputed in full
    for label, routed, ep in (("ZeRO-3 / FSDP", blk["routed"], 1), ("FSDP + EP 64", blk["routed"] / 64, 64)):
        meta = MOE_LAYERS * routing_metadata(ep, NUM_EXPERTS / ep, T)
        m_s, g_s, o_s = padded_state(d, 512, expert_padding(NUM_EXPERTS / ep, 512 // ep))
        acts = base_acts + rws + meta
        persistent, working = (m_s, g_s, o_s), (2 * layer_w(routed), 2 * layer_g(routed))
        backward_peak = sum(persistent) + sum(working) + acts
        loss_peak = sum(persistent) + acts - rws + chunk_loop  # the loss runs before the recompute peak
        row(label, persistent, working, acts, (base_acts, meta, rws),
            loop=chunk_loop if loss_peak > backward_peak else 0, total=max(backward_peak, loss_peak),
            cell_notes=("1/512", "1/512", "1/512", f"2 layers, <b>{NUM_EXPERTS // ep} experts</b>",
                        f"2 layers, <b>{NUM_EXPERTS // ep} experts</b>"))
    return out


def zero_steps(ctx: str = "8K") -> list:
    return [(r["label"], r["total"]) for r in zero_parts(ctx)]


def sharding_steps(ctx: str = "8K") -> str:
    rows = zero_steps(ctx)
    colors = ["#c3c2b7", "#4a3aa7", "#4a3aa7", "#2a78d6", "#1baf7a"]
    return log2_bars([(label, b, col) for (label, b), col in zip(rows, colors)],
                     f"per-GPU memory at each sharding step at {ctx}, log2 axis")


def zero_stepper(ctx: str = "8K") -> str:
    """Interactive: one GPU's memory as a stacked bar, stepped by the reader
    through no sharding, ZeRO-1, ZeRO-2 and ZeRO-3 (data from zero_parts, the
    same as zero-table). Each step first changes the pieces at the old scale,
    then zooms the axis to the new total; a dashed line marks one GPU. At
    ZeRO-3 a GPU-count control shows the persistent state shrinking while the
    working set stays: the floor more GPUs cannot lower. The page script
    (kimi_k3_blog.py) drives it from the data-steps JSON."""
    rows = zero_parts(ctx)[:4]
    gpu = round(GPU_BYTES / 1e9, 1)  # one GB300, as the other memory figures
    names = ["Master weights", "Gradients", "Optimizer state", "Compute weights (MXFP8)", "Gradients in flight (fp32)",
             "CUDA + NCCL"]
    colors = ["#1f5fae", "#4b8fdf", "#9cc3ef", "#eb6834", "#f5a77f", "#898781"]
    captions = [
        "Every GPU holds the whole persistent state.",
        "Master weights and optimizer state shard to 1/512. But to run the model, each GPU gathers a "
        "full compute copy of the weights: a new working set.",
        "Gradients shard too. But backward keeps two layers' full fp32 gradients in flight, to overlap "
        "the reduce-scatter.",
        "Compute weights shard too: only two layers' weights in flight. Close, but still over one GPU.",
    ]
    labels = ["No sharding", "ZeRO-1", "ZeRO-2", "ZeRO-3 / FSDP"]
    steps = [{"label": labels[i], "caption": captions[i],
              "parts": [round(v / 1e9, 2) for v in list(r["persistent"]) + list(r["working"]) + [r["nccl"]]]}
             for i, r in enumerate(rows)]
    data = _json.dumps({"gpu": gpu, "names": names, "colors": colors, "steps": steps})
    btns = "".join(f'<button class="zs-step{" on" if i == 0 else ""}" data-i="{i}">{html.escape(l)}</button>'
                   for i, l in enumerate(labels))
    legend = "".join(f'<span class="zs-leg"><span class="sw" style="background: {c}"></span>{html.escape(n)}'
                     f'<b class="zs-val" data-k="{k}"></b></span>' for k, (n, c) in enumerate(zip(names, colors)))
    return (f'<div class="zstep" data-steps=\'{html.escape(data, quote=True)}\'>'
            f'<div class="zs-controls">{btns}</div>'
            '<div class="zs-head"><span class="zs-total"></span><span class="zs-caption"></span></div>'
            '<div class="zs-track"><div class="zs-bar"></div><div class="zs-gpu"><span>' + GPU_LABEL + '</span></div></div>'
            '<div class="zs-axis"></div>'
            '<div class="zs-legend"><div class="zs-legrow"><span class="zs-group">Persistent state</span>'
            + legend.replace('<span class="zs-leg"><span class="sw" style="background: #eb6834">',
                             '</div><div class="zs-legrow"><span class="zs-group">Working set</span>'
                             '<span class="zs-leg"><span class="sw" style="background: #eb6834">', 1)
                     .replace('<span class="zs-leg"><span class="sw" style="background: #898781">',
                              '</div><div class="zs-legrow"><span class="zs-group">Outside PyTorch</span>'
                              '<span class="zs-leg"><span class="sw" style="background: #898781">', 1)
            + '</div></div>'
            '<div class="zs-gpus" hidden><span>GPUs sharing the state:</span>'
            + "".join(f'<button class="zs-n{" on" if n == 512 else ""}" data-n="{n}">{lab}</button>'
                      for n, lab in ((512, "512"), (1024, "1,024"), (4096, "4,096"), (0, "&infin;")))
            + '</div></div>')


def zero_table(ctx: str = "8K", *, ep: bool = False) -> str:
    """The per-GPU table behind sharding-steps: persistent state (master
    weights, gradients, optimizer state at their sharded size) and working set
    (weight copies and unsharded gradient copies kept to compute). Activations
    are left out: they depend on the remat policy, chosen later.
    ep=False: the ZeRO rows only (the ZeRO/FSDP subsection). ep=True: the same
    table again with the FSDP + EP 64 row revealed: the earlier rows are greyed,
    ZeRO-3 stays as the row to compare against, and the EP row is accented with
    how many times smaller each changed cell is."""
    rows = zero_parts(ctx)
    if not ep:
        rows = rows[:-1]
    rule = "border-left: 2px solid #898781;"  # separates the column groups
    tint = "background: rgba(137, 135, 129, 0.10);"
    center = "text-align: center !important;"  # the page's .dtable th:first-child rule would left-align

    def th(h, style="", attrs=""):
        return f'<th{attrs} style="{style}">{h}</th>' if style else f"<th{attrs}>{h}</th>"

    out = ['<table class="dtable"><tr>' + th("Per GPU", attrs=' rowspan="2"')
           + th("Persistent state", rule + tint + center, ' colspan="3"')
           + th("Working set", rule + tint + center, ' colspan="2"')
           + th("Outside PyTorch", rule + tint + center)
           + th("Total", rule, ' rowspan="2"') + "</tr>",
           "<tr>" + "".join(th(h, (rule if i in (0, 3, 5) else "") + center)
                            for i, h in enumerate(("Master weights", "Gradients", "Optimizer state",
                                                   "Compute weights (MXFP8)", "Gradients (fp32)",
                                                   "CUDA + NCCL")))
           + "</tr>"]
    prev = None

    def shade(v, pv):
        """Green if this row needs less than the row above, red if more."""
        if pv is None or abs(v - pv) <= 1e-6 * max(v, pv, 1):
            return ""
        return "background: rgba(0, 131, 0, 0.12);" if v < pv else "background: rgba(227, 73, 72, 0.15);"

    accent = "#2a78d6"  # marks the row this table adds
    for k, r in enumerate(rows):
        vals = list(r["persistent"]) + list(r["working"]) + [r["nccl"]]
        vals.append(sum(vals))
        p = prev or [None] * len(vals)
        new = ep and k == len(rows) - 1
        dim = ep and k < len(rows) - 2  # rows already discussed, kept for context
        cells = ""
        floor = not ep and k == len(rows) - 1  # ZeRO-3: box its working set, the floor more GPUs cannot lower
        box = "2px solid #2a78d6"
        for i, (v, pv) in enumerate(zip(vals, p)):
            style = (rule if i in (0, 3, 5, 6) else "") + ("" if dim else shade(v, pv))
            if floor and i in (3, 4):
                style += (f"border-top: {box}; border-bottom: {box};"
                          + (f"border-left: {box};" if i == 3 else f"border-right: {box};"))
            text = (f"<b>{_dec(v)}</b>" if i == 6 else _dec(v)) if v else "-"
            note = r["cell_notes"][i] if i < len(r["cell_notes"]) else ""
            if i == 5:
                note = "8 communicators"
            if new and pv and v < pv / 1.5 and i != 6:
                note = f"<b>{pv / v:.0f}x smaller</b>" + (f", {note}" if note else "")
            if note and v:
                text += f'<span class="sub">{note}</span>'
            cells += f'<td style="{style}">{text}</td>' if style else f"<td>{text}</td>"
        if new:
            label = (f'<b>{r["label"]}</b><span class="sub" style="color: {accent}; font-weight: 600;">'
                     "new: expert parallelism</span>")
            out.append(f'<tr style="box-shadow: inset 4px 0 0 {accent};"><td>{label}</td>{cells}</tr>')
        else:
            row_style = ' style="opacity: 0.4;"' if dim else ""
            out.append(f'<tr{row_style}><td>{r["label"]}</td>{cells}</tr>')
        if floor:
            ws = sum(r["working"])
            out.append('<tr><td colspan="4" style="border-bottom: 0;"></td>'
                       f'<td colspan="2" style="border-bottom: 0; color: #2a78d6; font-weight: 600; '
                       f'white-space: normal;">&uarr; the floor: {_dec(ws)}, however many GPUs'
                       '</td><td colspan="2" style="border-bottom: 0;"></td></tr>')
        prev = vals
    out.append("</table>")
    return "".join(out)


def working_set_flip() -> str:
    """Slope chart of the working set's two parts, routed experts and dense
    layers, from FSDP over 512 GPUs to FSDP + EP 64, on a log2 axis: the
    experts line plunges 64x, the dense line stays flat, and the two cross
    (the flip). Independent of the context length."""
    d = _data()
    blk = {r["key"]: r["numel"] for r in d["scopes"]["kda_layer"]["stored"]}
    dense = sum(blk.values()) - blk["routed"]
    q = dense_quantized_params()
    dense_ws = 2 * (MXFP8_WEIGHT_BYTES * q + 2 * (dense - q)) + 2 * 4 * dense  # two layers' weights + grads
    expert_ws = lambda ep: 2 * (MXFP8_WEIGHT_BYTES + 4) * blk["routed"] / ep
    series = [("Routed experts", "#2a78d6", expert_ws(1), expert_ws(64)),
              ("Dense layers", "#eb6834", dense_ws, dense_ws)]
    w, h, top, bottom = 760, 320, 30, 270
    ax, xa, xb = 70, 330, 560
    lo, hi = 1, 9  # 2 GB .. 512 GB
    y = lambda v: bottom - (bottom - top) * (_math.log2(v / 1e9) - lo) / (hi - lo)
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="working set per GPU: routed '
           'experts vs dense layers, FSDP 512 without and with EP 64, log2 axis">']
    for e in range(lo, hi + 1):
        gy = y(2 ** e * 1e9)
        out.append(f'<line x1="{ax}" x2="{xb + 30}" y1="{gy:.1f}" y2="{gy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        out.append(_text(ax - 8, gy + 4, f"{2 ** e} GB", 11, MUTED, "end"))
    out.append(_text(ax - 8, top - 14, "working set per GPU, log2 axis", 11, MUTED, "start"))
    for x, label in ((xa, "FSDP 512"), (xb, "FSDP 512 + EP 64")):
        out.append(f'<line x1="{x}" x2="{x}" y1="{top}" y2="{bottom}" stroke="{GRID}" stroke-width="1.4"/>')
        out.append(_text(x, bottom + 26, label, 12, INK2, "middle", weight=600))
    e0, e1 = (_math.log2(v) for v in series[0][2:])
    cx = xa + (e0 - _math.log2(dense_ws)) / (e0 - e1) * (xb - xa)  # where the lines cross
    out.append(f'<circle cx="{cx:.1f}" cy="{y(dense_ws):.1f}" r="13" fill="none" stroke="{INK2}" '
               'stroke-width="1" stroke-dasharray="2 2"/>')
    out.append(_text(cx, y(dense_ws) - 20, "the flip", 11, INK2, "middle", weight=600))
    for k, (name, col, va, vb) in enumerate(series):
        out.append(f'<g><title>{name}: {_dec(va)} -> {_dec(vb)}</title>'
                   f'<line x1="{xa}" x2="{xb}" y1="{y(va):.1f}" y2="{y(vb):.1f}" stroke="{col}" stroke-width="2.5"/>')
        for x, v in ((xa, va), (xb, vb)):
            out.append(f'<circle cx="{x}" cy="{y(v):.1f}" r="5" fill="{col}" stroke="{SURFACE}" stroke-width="2"/>')
        out.append("</g>")
        share = lambda v, side: f"{100 * v / sum(sr[2 + side] for sr in series):.0f}%"  # of that config's working set
        out.append(_text(xa - 12, y(va) + 4, f"{name} {_dec(va)} ({share(va, 0)})", 12, INK, "end", weight=600))
        out.append(_text(xb + 12, y(vb) + 4 + (-4 if k else 6), f"{_dec(vb)} ({share(vb, 1)})", 12, INK, weight=600))
    out.append(_text(xb + 12, y(series[0][3]) + 22, "64x smaller", 11, MUTED))
    out.append(_text(xb + 12, y(dense_ws) - 18, "unchanged", 11, MUTED))
    out.append("</svg>")
    return "".join(out)


# Share of the dense (non-routed-expert) parameters that TP leaves whole on every
# TP rank: the latent MoE projections, the router and the MLA low-rank
# projections (5.75B of 56.74B, from the model's TP sharding configs).
TP_WHOLE_FRACTION = 5.75 / 56.74


def ep_tp_parts(zero: int, ep: int, tp: int) -> dict:
    """Per-GPU persistent state and working set over 512 GPUs with EP and TP
    and no PP; zero = 1 (ZeRO-1) or 3 (FSDP). Mesh: TP takes its own axis, so
    the FSDP axis is 512 / tp; TP-sharded dense params are 1/tp per TP rank,
    then 1/(512/tp) of that per GPU (1/512 overall), TP-whole ones only
    1/(512/tp). The routed experts are not TP-sharded: TP folds into EP, the
    experts are split ep ways and FSDP-sharded over the remaining 512 / ep.
    ZeRO-1 holds the whole model's compute weights and unsharded gradients for
    the GPU's experts and TP slice all step; FSDP holds two layers of each."""
    d = _data()
    P = d["persistent"]["model"]
    pad = expert_padding(NUM_EXPERTS / ep, 512 // ep)
    dense_frac = lambda tp: (1 - TP_WHOLE_FRACTION) / tp + TP_WHOLE_FRACTION  # dense held per TP rank
    # persistent: TP-sharded dense over 512, TP-whole dense over 512 / tp, experts padded over 512
    part = lambda k: ((sum(P[k].values()) - P[k]["routed"]) * ((1 - TP_WHOLE_FRACTION) + TP_WHOLE_FRACTION * tp)
                      + pad * P[k]["routed"]) / 512
    master, grads, optim = part("weights"), part("grads"), part("state")
    q = dense_quantized_params()
    if zero == 1:
        routed = P["weights"]["routed"] / 4 / ep  # params of the GPU's experts, whole model
        dense = (sum(P["weights"].values()) - P["weights"]["routed"]) / 4 * dense_frac(tp)
        q_all = d["mxfp8_linear_params"]["model"] * DENSE_MXFP8 * dense_frac(tp)
        grads = 4 * (routed + dense)  # unsharded across the FSDP axis until the end of the step
        weights = MXFP8_WEIGHT_BYTES * (q_all + routed) + 2 * (dense - q_all)
        working = (weights, 0.0)
        dense_deg = f"1/{tp}" if tp > 1 else "whole"
        mark = f"ep{ep}" if tp == 1 else ""  # one row per EP degree carries the bracket
        notes = ("1/512", _split_note(4 * routed, f"1/{ep}", 4 * dense, dense_deg, mark), "1/512",
                 _split_note(MXFP8_WEIGHT_BYTES * routed, f"1/{ep}", weights - MXFP8_WEIGHT_BYTES * routed,
                             dense_deg, mark), "")
        # what TP cannot shrink: master weights, optimizer state, the experts' gradients and weights
        fixed = master + optim + (4 + MXFP8_WEIGHT_BYTES) * routed
    else:
        blk = {r["key"]: r["numel"] for r in d["scopes"]["kda_layer"]["stored"]}
        routed = blk["routed"] / ep
        dense = (sum(blk.values()) - blk["routed"]) * dense_frac(tp)
        qb = q * dense_frac(tp)
        working = (2 * (MXFP8_WEIGHT_BYTES * (qb + routed) + 2 * (dense - qb)), 2 * 4 * (dense + routed))
        split = f"2 layers, dense " + (f"1/{tp}" if tp > 1 else "whole")
        notes = ("1/512", "1/512", "1/512", split, split)
    nccl = nccl_bytes()  # TP cannot shrink it either
    total = master + grads + optim + sum(working) + nccl
    return {"zero": zero, "ep": ep, "tp": tp, "persistent": (master, grads, optim), "working": working,
            "nccl": nccl, "total": total, "notes": notes, "fixed": fixed + nccl if zero == 1 else None}


def _split_note(experts: float, experts_deg: str, dense: float, dense_deg: str, mark: str = "") -> str:
    """Cell note: a cell's dense vs experts bytes, each with how it is split.
    mark: a group name; boxes the experts' part (TP cannot shrink it) so the
    page script can draw a bracket from it to that group's sum."""
    e = f"experts {_dec(experts)} ({experts_deg})"
    if mark:
        e = f'<span class="tpfix" data-g="{mark}">{e}</span>'
    return f"dense {_dec(dense)} ({dense_deg})<br>{e}"


EP_TP_ROWS = [(1, 64, 1), (1, 128, 1)]


def ep_tp_table() -> str:
    """Persistent state + working set per GPU for ZeRO-1 + EP 64 and EP 128
    without TP (no PP), plus what is left of one GPU for activations. In each
    row, the parts TP cannot shrink (master weights, optimizer state, CUDA +
    NCCL, the experts' gradients and compute weights) are boxed, and the page
    script draws a bracket from them to a callout with their sum and the
    verdict in the row below: EP 64 leaves too little room for TP's dense
    part, EP 128 leaves room but spans two NVL domains. ZeRO-1 has no
    working-set gradients, so that column is left out. Independent of the
    context length."""
    rule = "border-left: 2px solid #898781;"
    tint = "background: rgba(137, 135, 129, 0.10);"
    center = "text-align: center !important;"
    th = lambda h, style="", attrs="": f'<th{attrs} style="{style}">{h}</th>' if style else f"<th{attrs}>{h}</th>"
    ncol = 8
    out = ['<div class="tpfix-wrap"><svg class="tpfix-lines" aria-hidden="true"></svg>'
           '<table class="dtable"><tr>' + th("Per GPU", attrs=' rowspan="2"')
           + th("Persistent state", rule + tint + center, ' colspan="3"')
           + th("Working set", rule + tint + center)
           + th("Outside PyTorch", rule + tint + center)
           + th("Total", rule, ' rowspan="2"')
           + th("Left for activations", rule, ' rowspan="2"') + "</tr>",
           "<tr>" + "".join(th(h, (rule if i in (0, 3, 4) else "") + center)
                            for i, h in enumerate(("Master weights", "Gradients", "Optimizer state",
                                                   "Compute weights", "CUDA + NCCL"))) + "</tr>"]
    family = None
    for zero, ep, tp in EP_TP_ROWS:
        r = ep_tp_parts(zero, ep, tp)
        fam = f"ZeRO-1 + EP {ep}"
        if fam != family:
            out.append(f'<tr><td colspan="{ncol}" style="{tint} font-weight: 600;">{fam}</td></tr>')
            family = fam
        g = f"ep{ep}" if tp == 1 else ""
        cells = ""
        for i, v in enumerate(list(r["persistent"]) + [r["working"][0], r["nccl"]]):
            note = r["notes"][i] if i < 4 else ""
            text = _dec(v) + (f'<span class="sub">{note}</span>' if note else "")
            if g and i in (0, 2, 4):  # master weights, optimizer state, CUDA + NCCL: boxed whole
                text = f'<span class="tpfix" data-g="{g}">{text}</span>'
            cells += f'<td style="{rule}">{text}</td>' if i in (0, 3, 4) else f"<td>{text}</td>"
        left = GPU_BYTES - r["total"]
        shade = "background: rgba(0, 131, 0, 0.12);" if left > 0 else "background: rgba(227, 73, 72, 0.15);"
        out.append(f'<tr><td>{"TP " + str(tp) if tp > 1 else "no TP"}</td>{cells}'
                   f'<td style="{rule}"><b>{_dec(r["total"])}</b></td>'
                   f'<td style="{rule}{shade}">{_dec(left) if left > 0 else "over by " + _dec(-left)}</td></tr>')
        if g:
            r8 = ep_tp_parts(zero, ep, 8)
            margin, dense_tp8 = GPU_BYTES - r["fixed"], r8["total"] - r8["fixed"]
            verdict = (f"too little room: even TP 8 needs {_dec(dense_tp8)}" if margin < dense_tp8
                       else "room for TP, but EP 128 spans two NVL domains: too slow")
            out.append(f'<tr class="tpfix-row"><td></td><td colspan="5" style="text-align: center;">'
                       f'<span class="tpfix-sum" data-g="{g}">TP cannot shrink: <b>{_dec(r["fixed"])}</b>, '
                       f'leaving {_dec(margin)}: {verdict}</span></td>'
                       f'<td colspan="2"></td></tr>')
    out.append("</table></div>")
    return "".join(out)


def pp_weight_parts(P: int, tp: int = 1) -> dict:
    """ZeRO-1 + PP P (EP = the stage's 512 / P GPUs), first stage: the
    weight footprint split as in ep-tp-table. From pp_parts' rules: each stage
    holds ceil(93 / P) layers; master weights + optimizer state are 8 B/param
    over the stage's GPUs (4 + 4: fp32 master, Muon's fp32 momentum); ZeRO-1
    keeps the stage's gradients unsharded (fp32) and its compute weights
    gathered (MXFP8 experts, bf16 dense) all step. TP (as in ep_tp_parts)
    splits the dense compute weights and gradients tp ways, except the
    TP-whole ones, whose master weights and optimizer state are then sharded
    over only g / tp GPUs; the experts stay whole (TP folds into EP)."""
    d = _data()
    lay = {r["key"]: r["numel"] for r in d["layers"][0]["scope"]["stored"]}
    routed_n = lay["routed"]
    dense_n = sum(lay.values()) - routed_n
    q = dense_quantized_params()
    g, ls = 512 // P, -(-93 // P)
    frac = (1 - TP_WHOLE_FRACTION) / tp + TP_WHOLE_FRACTION  # dense params held per TP rank
    mo = 8 * ls * (routed_n + dense_n * ((1 - TP_WHOLE_FRACTION) + TP_WHOLE_FRACTION * tp)) / g
    exp_g, dense_g = 4 * ls * routed_n / g, 4 * ls * dense_n * frac
    exp_w = MXFP8_WEIGHT_BYTES * ls * routed_n / g
    dense_w = ls * (MXFP8_WEIGHT_BYTES * q + 2 * (dense_n - q)) * frac
    nccl = nccl_bytes()
    return {"P": P, "layers": ls, "gpus": g, "master": mo / 2, "optim": mo / 2, "exp_g": exp_g, "dense_g": dense_g,
            "exp_w": exp_w, "dense_w": dense_w, "nccl": nccl,
            "total": mo + exp_g + dense_g + exp_w + dense_w + nccl}


def pp_chunks(P: int, v: int = 1) -> list[list[list[str]]]:
    """TorchTitan's default PP split: 93 layers plus the embedding (one
    layer's slot, first chunk) and the final norm + LM head (two slots, last
    chunk), 96 slots split evenly into P * v chunks, chunk c on rank c % P
    (Interleaved 1F1B's round robin). Per rank, its chunks in order, each a
    list of "E", "H" (norm + head) and layer indices as strings."""
    units = ["E"] + [str(i) for i in range(NUM_LAYERS)] + ["H", "H"]
    n = len(units) // (P * v)
    chunks = [units[c * n:(c + 1) * n] for c in range(P * v)]
    chunks = [[u for i, u in enumerate(ch) if not (u == "H" and i and ch[i - 1] == "H")] for ch in chunks]
    return [chunks[r::P] for r in range(P)]


def pp_stage_units(P: int, v: int = 1) -> list[list[str]]:
    """Each rank's units over all its chunks (see pp_chunks)."""
    return [[u for ch in rank for u in ch] for rank in pp_chunks(P, v)]


def _chunk_label(chunks: list[list[str]]) -> str:
    """'E + layers 0-4, 48-53 + H' for a rank's chunks."""
    parts = []
    for ch in chunks:
        nums = [int(u) for u in ch if u not in ("E", "H")]
        parts.append(f"{nums[0]}-{nums[-1]}" if len(nums) > 1 else f"{nums[0]}")
    flat = [u for ch in chunks for u in ch]
    return (("E + " if "E" in flat else "") + "layers " + ", ".join(parts) + (" + H" if "H" in flat else ""))


def pp_rank_parts(P: int, v: int = 1) -> list[dict]:
    """ZeRO-1 + PP P with EP = the stage's 512 / P GPUs: each rank's weight
    footprint, with the same byte rules as pp_weight_parts but every rank's
    actual layers: KDA and MLA MoE layers (their own attention sizes), the
    dense layer 0 (FFN F wide), the embedding on the first rank and the LM
    head on the last (bf16 compute copies)."""
    d, sym = _data(), _data()["symbols"]
    per = {}
    for lay in d["layers"]:
        st = {r["key"]: r["numel"] for r in lay["scope"]["stored"]}
        per[lay["attn"]] = (st["routed"], sum(st.values()) - st["routed"])
    q = dense_quantized_params()
    emb = sym["V"] * sym["D"]
    dense0 = per["KDA"][1] - d["layers"][0]["scope"]["stored"][1]["numel"] + 3 * sym["D"] * sym["F"]
    g = 512 // P
    out = []
    for r, st in enumerate(pp_stage_units(P, v)):
        routed = dense = dense_q = 0.0
        for u in st:
            if u == "E" or u == "H":
                dense += emb
            elif u == "0":
                dense += dense0
            else:
                rt, dn = per["MLA" if int(u) in MLA_LAYERS else "KDA"]
                routed, dense, dense_q = routed + rt, dense + dn, dense_q + min(q, dn)
        mo = 8 * (routed + dense) / g
        grads = 4 * routed / g + 4 * dense
        comp = MXFP8_WEIGHT_BYTES * (routed / g + dense_q) + 2 * (dense - dense_q)
        parts = {"master": mo / 2, "grads": grads, "optim": mo / 2, "comp": comp, "nccl": nccl_bytes()}
        out.append({"rank": r, "units": st, "layers": sum(u not in ("E", "H") for u in st), "gpus": g,
                    "parts": parts, "total": sum(parts.values()),
                    "exp_g": 4 * routed / g, "dense_g": 4 * dense,
                    "exp_w": MXFP8_WEIGHT_BYTES * routed / g, "dense_w": comp - MXFP8_WEIGHT_BYTES * routed / g})
    return out


def pp_rank_explorer() -> str:
    """Interactive: each PP rank's layers (TorchTitan's default split) and
    weight footprint against one GB300, one horizontal bar per rank, for PP 4,
    8 and 16 under 1F1B (one chunk per rank) and Interleaved 1F1B (v = 2, 4
    chunks per rank, round robin) (buttons; PP 16 has no v = 4). The row label
    lists the rank's chunks (E: embedding, H: final norm + LM head); the bar
    splits master weights, gradients, optimizer state, compute weights and
    CUDA + NCCL, the hatched rest is left for activations. Hover a row for its
    numbers and its KDA / MLA layer counts. The page script switches the
    panels."""
    names = [("master", "Master weights", "#1f5fae"), ("grads", "Gradients", "#4b8fdf"),
             ("optim", "Optimizer state", "#9cc3ef"), ("comp", "Compute weights", "#eb6834"),
             ("nccl", "CUDA + NCCL", "#898781")]
    combos = [(P, v) for P in (4, 8, 16) for v in (1, 2, 4) if (P, v) != (16, 4)]
    panels = []
    for P, v in combos:
        rows = []
        chunks = pp_chunks(P, v)
        for rk in pp_rank_parts(P, v):
            nums = [int(u) for u in rk["units"] if u not in ("E", "H")]
            what = _chunk_label(chunks[rk["rank"]])
            mla = sum(i in MLA_LAYERS for i in nums)
            left = GPU_BYTES - rk["total"]
            segs = "".join(f'<span style="width: {100 * rk["parts"][k] / GPU_BYTES:.2f}%; background: {c}"></span>'
                           for k, _, c in names)
            tip = (f"Rank {rk['rank']}: {what} ({len(nums) - mla} KDA, {mla} MLA"
                   + (", layer 0 dense" if 0 in nums else "") + "). "
                   + ", ".join(f"{n} {_dec(rk['parts'][k])}" for k, n, _ in names)
                   + f". Weights {_dec(rk['total'])}, {_dec(left)} left for activations.")
            rows.append(f'<div class="pr-row ps-row" title="{html.escape(tip)}"><span class="pr-lab"><b>Rank {rk["rank"]}</b> '
                        f'{what}</span><span class="pr-bar">{segs}<span class="pr-left" '
                        f'style="width: {100 * left / GPU_BYTES:.2f}%"></span></span>'
                        f'<span class="pr-val">{_dec(left)} left</span></div>')
        panels.append(f'<div class="pr-panel" data-pp="{P}" data-v="{v}"{"" if (P, v) == (8, 1) else " hidden"}>'
                      + "".join(rows) + "</div>")
    btn = lambda key, val, lab, on: f'<button class="pr-btn{" on" if on else ""}" data-{key}="{val}">{lab}</button>'
    pp_btns = "".join(btn("pp", P, f"PP {P}", P == 8) for P in (4, 8, 16))
    v_btns = "".join(btn("v", v, lab, v == 1) for v, lab in ((1, "1F1B"), (2, "Interleaved, v = 2"),
                                                               (4, "Interleaved, v = 4")))
    legend = ("".join(f'<span class="pr-leg"><span class="sw" style="background: {c}"></span>{n}</span>'
                      for _, n, c in names)
              + '<span class="pr-leg"><span class="sw pr-left"></span>Left for activations</span>')
    return (f'<div class="pr-explorer"><div class="pr-controls">{pp_btns}<span class="ps-sep"></span>{v_btns}</div>'
            + "".join(panels) + f'<div class="pr-legend">{legend}<span class="pr-note">ZeRO-1 + PP, EP = the stage; '
            f"E: embedding, H: final norm + LM head; bar width: {GPU_LABEL}</span></div></div>")


def pp_schedule_explorer(ctx: str = "8K") -> str:
    """Interactive: each PP rank's memory under 1F1B and Interleaved 1F1B
    (v = 2, 4), for PP 4, 8 and 16 (buttons; PP 16 has no v = 4: 96 slots do
    not split into 64 chunks). One bar per rank, on one scale for every
    panel: its weights (pp_rank_parts, with CUDA + NCCL), DistMoE's scratch
    (one buffer), and the activations of the layer-microbatches alive at its
    worst moment (playbook pp_inflight shares, from PyTorch's own schedule
    order) at our DistMoE setting with nothing else rematerialized
    (distmoe_recompute). Row labels list the rank's chunks; a dashed line
    marks one GB300."""
    stash = distmoe_recompute(ctx)
    scratch = DISTMOE_SCRATCH_MXFP8[ctx]
    inflight = {(r["pp"], r["v"]): r["share"] for r in _pb()["pp_inflight"]}
    combos = [(P, v) for P in (4, 8, 16) for v in (1, 2, 4) if (P, v) in inflight]
    tot = lambda P, v, rk: rk["total"] + scratch + inflight[(P, v)][rk["rank"]] * stash
    scale = max(tot(P, v, rk) for P, v in combos for rk in pp_rank_parts(P, v)) * 1.02
    cols = (("Weights + CUDA/NCCL", "#898781"), ("DistMoE scratch", "#e87ba4"), ("Activations in flight", "#eda100"))
    gpu = 100 * GPU_BYTES / scale
    panels = []
    for P, v in combos:
        rows = []
        chunks = pp_chunks(P, v)
        for rk in pp_rank_parts(P, v):
            sh = inflight[(P, v)][rk["rank"]]
            vals = (rk["total"], scratch, sh * stash)
            t = sum(vals)
            segs = "".join(f'<span style="width: {100 * b / scale:.2f}%; background: {c}"></span>'
                           for b, (_, c) in zip(vals, cols))
            over = t - GPU_BYTES
            label = _chunk_label(chunks[rk["rank"]])
            tip = (f"Rank {rk['rank']}: {label}. Weights {_dec(rk['total'])}, DistMoE scratch {_dec(scratch)}, "
                   f"activations {_dec(sh * stash)} ({sh:.2f}x one microbatch). Total {_dec(t)}: "
                   + (f"{_dec(over)} over one GB300." if over > 0 else f"{_dec(-over)} under one GB300."))
            rows.append(f'<div class="pr-row ps-row" title="{html.escape(tip)}"><span class="pr-lab"><b>Rank {rk["rank"]}</b> '
                        f'{label}</span><span class="pr-bar ps-bar">{segs}'
                        f'<i class="ps-gpu" style="left: {gpu:.2f}%"></i></span>'
                        f'<span class="pr-val {"ps-over" if over > 0 else ""}">'
                        + (f"{_dec(over)} over" if over > 0 else f"{_dec(-over)} left") + "</span></div>")
        panels.append(f'<div class="pr-panel" data-pp="{P}" data-v="{v}"{"" if (P, v) == (8, 2) else " hidden"}>'
                      + "".join(rows) + "</div>")
    btn = lambda key, val, lab, on: f'<button class="pr-btn{" on" if on else ""}" data-{key}="{val}">{lab}</button>'
    pp_btns = "".join(btn("pp", P, f"PP {P}", P == 8) for P in (4, 8, 16))
    v_btns = "".join(btn("v", v, lab, v == 2) for v, lab in ((1, "1F1B"), (2, "Interleaved, v = 2"),
                                                               (4, "Interleaved, v = 4")))
    legend = "".join(f'<span class="pr-leg"><span class="sw" style="background: {c}"></span>{n}</span>' for n, c in cols)
    return (f'<div class="pr-explorer ps-explorer"><div class="pr-controls">{pp_btns}<span class="ps-sep"></span>{v_btns}</div>'
            + "".join(panels)
            + f'<div class="pr-legend">{legend}<span class="pr-leg"><i class="ps-gpu-leg"></i>{GPU_LABEL}</span>'
            f'<span class="pr-note">{ctx}, our DistMoE setting, nothing else recomputed or offloaded; '
            "E: embedding, H: final norm + LM head</span></div></div>")


def fsdp_context_bars() -> str:
    """FSDP + EP 64 (no CP or TP) at 8K and at 64K after the greedy, one bar
    per context against one GB300 (dashed line): memory outside PyTorch, the
    margin, the fixed part (weights, one layer's backward working set,
    DistMoE's buffers), the layer inputs every recompute starts from, and the
    other activations the greedy could not recompute or offload. At 64K it
    stops with CPU memory full (playbook fsdp_contexts)."""
    d = _pb()
    fc = d["fsdp_contexts"]
    cols = (("Outside PyTorch", "#898781"), ("Margin", "#c9c7c1"), ("Weights + working set", "#1f5fae"),
            ("Layer inputs", "#b86e00"), ("Other activations", "#eda100"))
    rows_ = []
    for ctx, lab in (("8K", "8K: the greedy's pick"), ("64K", "64K: the best the greedy can do")):
        r = fc[ctx]
        vals = (r["non_pytorch"], d["hbm_margin"], r["fixed"], r["inputs"], r["activations"] - r["inputs"])
        rows_.append((ctx, lab, r, vals, sum(vals)))
    scale = max(t for *_, t in rows_) * 1.03
    gpu = 100 * d["usable_hbm"] / scale
    out = []
    for ctx, lab, r, vals, t in rows_:
        segs = "".join(f'<span style="width: {100 * b / scale:.2f}%; background: {c}"></span>'
                       for b, (_, c) in zip(vals, cols))
        over = t - d["usable_hbm"]
        tip = (f"{lab}. " + ", ".join(f"{n} {_dec(b)}" for b, (n, _) in zip(vals, cols))
               + f". Offloaded {_dec(r['host'])} per GPU; adds {r['added']:.2f} s per update.")
        out.append(f'<div class="pr-row ps-row" title="{html.escape(tip)}"><span class="pr-lab"><b>{ctx}</b> '
                   f'{lab[len(ctx) + 2:]}</span><span class="pr-bar ps-bar">{segs}'
                   f'<i class="ps-gpu" style="left: {gpu:.2f}%"></i></span>'
                   f'<span class="pr-val {"ps-over" if over > 0 else ""}">'
                   + (f"{_dec(over)} over" if over > 0 else "fits") + "</span></div>")
    legend = "".join(f'<span class="pr-leg"><span class="sw" style="background: {c}"></span>{n}</span>' for n, c in cols)
    return (f'<div class="pr-explorer">{"".join(out)}<div class="pr-legend">{legend}'
            f'<span class="pr-leg"><i class="ps-gpu-leg"></i>{GPU_LABEL}</span>'
            f'<span class="pr-note">FSDP + EP 64, offload up to {_dec(d["host_budget"])} per GPU</span></div></div>')


def pp_greedy_explorer() -> str:
    """Interactive: the greedy's decisions on every PP rank at 8K, for PP 4, 8
    and 16 under 1F1B and Interleaved 1F1B (buttons; playbook pp_ranks). Per
    rank: its peak with nothing recomputed or offloaded (DistMoE recomputing)
    and after the greedy, against the budget; host memory per GPU; the seconds
    per update it adds (recompute + exposed copies). Per chunk: its layers,
    the microbatches alive at the rank's worst moment, and the split of its
    activation bytes between kept on the GPU, offloaded and recomputed."""
    d = _pb()
    combos = {(r["pp"], r["v"]): r for r in d["pp_ranks"]}
    head = ["Rank", "Layers", "In flight", "Activations: GPU / host / recompute", "Peak: before &rarr; after",
            "Host per GPU", "Added per update"]
    panels = []
    for (P, v), lay in combos.items():
        out = ['<table class="dtable fit-compact"><tr>' + "".join(f"<th>{x}</th>" for x in head) + "</tr>"]
        worst = max(r["added"] for r in lay["ranks"])
        for i, rk in enumerate(lay["ranks"]):
            n = len(rk["chunks"])
            for j, c in enumerate(rk["chunks"]):
                lo, hi = c["layers"]
                cells = []
                if j == 0:
                    rs = f' rowspan="{n}"' if n > 1 else ""
                    cells.append(f"<td{rs}><b>{i}</b></td>")
                segs = "".join(f'<span style="display: inline-block; height: 9px; width: {70 * c[w]:.1f}px; '
                               f'background: {col};"></span>' for w, col in _SHARE_COLORS.items() if c[w])
                txt = " / ".join(f"{c[w]:.0%}" for w in _SHARE_COLORS)
                cells += [f'<td style="text-align: center;">{lo}-{hi}</td>', f"<td>{c['live']}</td>",
                          f'<td style="white-space: nowrap;">{segs} <span class="muted" '
                          f'style="font-size: 12px;">{txt}</span></td>']
                if j == 0:
                    style = ' style="font-weight: 600;"' if rk["added"] == worst else ""
                    cells += [f"<td{rs}>{_dec(rk['before'])} &rarr; {_dec(rk['after'])}</td>",
                              f"<td{rs}>{_dec(rk['host'])}</td>",
                              f"<td{rs}{style}>{rk['added']:.2f} s</td>"]
                out.append("<tr>" + "".join(cells) + "</tr>")
        cap = (f"Budget per rank {_dec(lay['budget'])} (one GB300 less memory outside PyTorch and the "
               f"{_dec(d['hbm_margin'])} margin); host budget {_dec(d['host_budget'])} per GPU. "
               + (f"Step {lay['step']:.1f} s. " if lay["step"] else "Does not fit. ")
               + "Bold: the rank that adds the most time.")
        out.append(f"<caption>{cap}</caption></table>")
        panels.append(f'<div class="pr-panel" data-pp="{P}" data-v="{v}"{"" if (P, v) == (8, 2) else " hidden"}>'
                      + "".join(out) + "</div>")
    btn = lambda key, val, lab, on: f'<button class="pr-btn{" on" if on else ""}" data-{key}="{val}">{lab}</button>'
    pp_btns = "".join(btn("pp", P, f"PP {P}", P == 8) for P in (4, 8, 16))
    v_btns = "".join(btn("v", v, lab, v == 2) for v, lab in ((1, "1F1B"), (2, "Interleaved, v = 2"),
                                                               (4, "Interleaved, v = 4")))
    return (f'<div class="pr-explorer"><div class="pr-controls">{pp_btns}<span class="ps-sep"></span>{v_btns}'
            '<span class="pr-note">8K, the greedy per rank</span></div>' + "".join(panels)
            + '<div class="pr-legend">' + "".join(
                f'<span class="pr-leg"><span class="sw" style="background: {c}"></span>{n}</span>'
                for n, c in zip(("Kept on the GPU", "Offloaded", "Recomputed"), _SHARE_COLORS.values()))
            + "</div></div>")


def pp_weight_table() -> str:
    """Weight footprint (persistent state + working set) per GPU on the first
    stage for ZeRO-1 + PP 4 / 8 / 16 with EP = the stage, next to ZeRO-1 + EP 64
    from the TP table (greyed), so the arrows credit PP alone: PP 8 runs the same EP 64
    inside each stage. Same columns as ep-tp-table.
    Independent of the context length."""
    rule = "border-left: 2px solid #898781;"
    tint = "background: rgba(137, 135, 129, 0.10);"
    center = "text-align: center !important;"
    th = lambda h, style="", attrs="": f'<th{attrs} style="{style}">{h}</th>' if style else f"<th{attrs}>{h}</th>"
    ncol = 8
    out = ['<div class="ppa-wrap"><svg class="ppa-lines" aria-hidden="true"></svg>'
           '<table class="dtable"><tr>' + th("Per GPU", attrs=' rowspan="2"')
           + th("Persistent state", rule + tint + center, ' colspan="3"')
           + th("Working set", rule + tint + center)
           + th("Outside PyTorch", rule + tint + center)
           + th("Total", rule, ' rowspan="2"')
           + th("Left for activations", rule, ' rowspan="2"') + "</tr>",
           "<tr>" + "".join(th(h, (rule if i in (0, 3, 4) else "") + center)
                            for i, h in enumerate(("Master weights", "Gradients", "Optimizer state",
                                                   "Compute weights", "CUDA + NCCL"))) + "</tr>"]
    sub = lambda t: f'<span class="sub">{t}</span>'
    # boxes the page script joins with arrows: ZeRO-1 + EP 64's gradients and
    # compute weights down to PP 8's (same EP), labeled with how many times smaller
    box = lambda text, g, role, label="": (f'<span class="ppa" data-g="{g}" data-role="{role}"'
                                           + (f' data-label="{label}"' if label else "") + f">{text}</span>")
    heaviest = lambda P: max(pp_rank_parts(P), key=lambda rk: rk["total"])
    q8 = heaviest(8)

    def row(label, cells, total, dim=False):
        left = GPU_BYTES - total
        shade = "" if dim else ("background: rgba(0, 131, 0, 0.12);" if left > 0
                                else "background: rgba(227, 73, 72, 0.15);")
        cells = list(cells) + [_dec(nccl_bytes())]
        tds = "".join(f'<td style="{rule}">{c}</td>' if i in (0, 3, 4) else f"<td>{c}</td>" for i, c in enumerate(cells))
        out.append(f'<tr{" style=\"opacity: 0.55;\"" if dim else ""}><td>{label}</td>{tds}'
                   f'<td style="{rule}"><b>{_dec(total)}</b></td>'
                   f'<td style="{rule}{shade}">{_dec(left) if left > 0 else "over by " + _dec(-left)}</td></tr>')

    out.append(f'<tr><td colspan="{ncol}" style="{tint} font-weight: 600;">From the TP table above</td></tr>')
    z = ep_tp_parts(1, 64, 1)  # ZeRO-1 + EP 64 over 512 GPUs, no PP
    P_ = _data()["persistent"]["model"]
    n_exp = P_["weights"]["routed"] / 4  # routed-expert params
    g_exp = 4 * n_exp / 64
    w_exp = MXFP8_WEIGHT_BYTES * n_exp / 64
    m, gr, o = z["persistent"]
    wt = z["working"][0]
    row("ZeRO-1 + EP 64", [_dec(m) + sub("1/512"),
                           box(_dec(gr), "grads", "from") + sub(f"dense {_dec(gr - g_exp)}<br>experts {_dec(g_exp)} (1/64)"),
                           _dec(o) + sub("1/512"),
                           box(_dec(wt), "weights", "from")
                           + sub(f"dense {_dec(wt - w_exp)}<br>experts {_dec(w_exp)} (1/64)")],
        z["total"], dim=True)
    shrink = {"grads": (gr, q8["exp_g"] + q8["dense_g"]), "weights": (wt, q8["exp_w"] + q8["dense_w"])}
    out.append(f'<tr><td colspan="{ncol}" style="{tint} font-weight: 600;">ZeRO-1 + PP, EP = the stage\'s GPUs, '
               "the rank with the most weights</td></tr>")
    for P in (4, 8, 16):
        q = heaviest(P)
        frac = f"1/{512 // P * 1}"
        split = lambda e, dn: f"dense {_dec(dn)}<br>experts {_dec(e)} (1/{q['gpus']})"
        gtxt, wtxt = _dec(q["exp_g"] + q["dense_g"]), _dec(q["exp_w"] + q["dense_w"])
        if P == 8:
            gtxt = box(gtxt, "grads", "to", f"{shrink['grads'][0] / shrink['grads'][1]:.1f}x smaller")
            wtxt = box(wtxt, "weights", "to", f"{shrink['weights'][0] / shrink['weights'][1]:.1f}x smaller")
        row(f"PP {P}" + sub(f"rank {q['rank']}: {q['layers']} layers on {q['gpus']} GPUs"),
            [_dec(q["parts"]["master"]) + sub(f"stage, 1/{q['gpus']}"),
             gtxt + sub(split(q["exp_g"], q["dense_g"])),
             _dec(q["parts"]["optim"]) + sub(f"stage, 1/{q['gpus']}"),
             wtxt + sub(split(q["exp_w"], q["dense_w"]))],
            q["total"])
    out.append("</table></div>")
    return "".join(out)


# Fit table rows: (context, CP, TP, PP). PP 1 is FSDP 512 + EP 64; PP > 1 is
# ZeRO-1 + PP with EP = the stage's GPUs (PP 4 measured, PP 8 / 16 modeled).
FIT_ROWS = [("8K", 1, 1, 1), ("8K", 2, 1, 1), ("8K", 4, 1, 1), ("8K", 1, 2, 1), ("8K", 1, 4, 1),
            ("8K", 1, 1, 4), ("8K", 1, 1, 8), ("8K", 1, 1, 16),
            ("32K", 1, 1, 1), ("32K", 2, 1, 1), ("32K", 4, 1, 1), ("32K", 1, 2, 1), ("32K", 1, 4, 1),
            ("32K", 2, 2, 1), ("32K", 1, 1, 4), ("32K", 1, 1, 8), ("32K", 1, 1, 16),
            ("32K", 4, 1, 8), ("32K", 4, 1, 16),
            # PP with CP or TP: CP-vs-TP pairs under PP
            ("8K", 2, 1, 8), ("8K", 1, 2, 8), ("8K", 2, 1, 16), ("8K", 1, 2, 16), ("32K", 1, 4, 8), ("32K", 1, 4, 16)]
# Fit-table rows with larger microbatches, each placed after its one-sequence row:
# (context, CP, sequences per microbatch) -> the row with the same tokens per GPU
# per microbatch and the same weight footprint, whose memory and greedy path
# carry over. Only configs without CP or TP: under CP or TP, a larger microbatch
# is just a lower degree that keeps paying the split's communication. 8K with 2
# sequences holds 16K tokens per GPU, as 32K CP 2 does (CP leaves the FSDP + EP
# 64 weights unchanged).
FIT_MICROBATCH = {("8K", 1, 2): ("32K", 2, 1, 1)}


def _fsdp_stash(ctx: str, pol: str) -> float:
    """One sequence's stash at CP 1 (whole model, 93 layers) for a setting,
    from the 8-layer policy runs; + offload: recompute attention's stash minus
    what offloading attention + FF moved off the GPU in the measured 8K runs
    (scaled by context)."""
    runs = {"8K": {"none": "remat_policy_8k_none_fixedptrs.json", "sel": "remat_policy_8k_selective_fixedptrs.json",
                   "full": "remat_policy_8k_full_fixedptrs.json"},
            "32K": {"none": "remat_policy_32k_none.json", "sel": "remat_policy_32k_sel.json",
                    "full": "remat_policy_32k_full.json"}}[ctx]
    if pol == "seloff":
        peaks = _bench("ladder_8k/peak_memory.json")["peak_reserved_gib"]
        moved = (peaks["rperf_sel"] - peaks["rperf_off_attn_ff"]) * 2**30 * (4 if ctx == "32K" else 1)
        return scaled_stash(runs["sel"]) - moved
    return scaled_stash(runs[pol])


def _fsdp_extras(ctx: str) -> float:
    """What a step holds beyond the weight footprint and the stash (DistMoE's
    scratch, the recompute working set, the loss, allocator slack), backed out
    of the measured CP 1 full-remat peak at this context."""
    fsdp = zero_parts("8K")[-1]
    weights = sum(fsdp["persistent"]) + sum(fsdp["working"])
    peak = (_bench("ladder_8k/peak_memory.json")["peak_reserved_gib"]["rperf_full"] if ctx == "8K"
            else _bench("ladder_32k/eager_runs.json")["runs"]["full"]["peak_reserved_gib"]) * 2**30
    return peak - weights - _fsdp_stash(ctx, "full")


def _pp_inflight_share(P: int, v: int = 1) -> float:
    """Layer-microbatches the first rank holds at its peak, as a share of one
    sequence's 93 layers: P microbatches x ceil(93 / P) layers with 1F1B; with
    Interleaved 1F1B, PyTorch's warmup chunks of 93 / (P v) layers each."""
    return pp_inflight(P, v, 10**6) * rank0_chunk_layers(P, v) / 93


def pp_peak_estimate(ctx: str, P: int, pol: str, cp: int = 1, v: int = 1, tp: int = 1) -> float:
    """Modeled peak per GPU on the first stage of ZeRO-1 + PP P (1F1B, EP = the
    stage), optionally with CP: the stage's weight footprint (pp_weight_parts;
    CP leaves it unchanged) + the stash of the microbatches in flight (P
    microbatches x ceil(93 / P) layers, as a share of one sequence's 93-layer
    stash) + the extras. With CP, the stash and extras are those of the context
    with the same tokens per GPU (32K with CP 4 holds 8K tokens per GPU), so the
    measured 8K values apply. Other splits: the stage's weights with TP
    (pp_weight_parts), the split's own 93-layer stash from its 8-layer
    inventory, and the 8K extras scaled by tokens per GPU (DistMoE's scratch
    and the recompute working set grow with them)."""
    if (ctx, cp, tp) == ("32K", 4, 1):
        ctx, cp = "8K", 1
    if (cp, tp) == (1, 1):
        return _pp_model(ctx, P, pol, v) + _pp_calibration()
    tokens = (8192 if ctx == "8K" else 32768) / (cp * tp)
    return (pp_weight_parts(P, tp)["total"] + _pp_inflight_share(P, v) * _split_stash(ctx, cp, tp, pol)
            + _fsdp_extras("8K") * tokens / 8192 + _pp_calibration())


def _pp_model(ctx: str, P: int, pol: str, v: int = 1) -> float:
    return pp_weight_parts(P)["total"] + _pp_inflight_share(P, v) * _fsdp_stash(ctx, pol) + _fsdp_extras(ctx)


def _pp_calibration() -> float:
    """Measured minus modeled peak for the one PP config that ran and fit: 8K,
    PP 4, full remat (real pipeline stages on four GPUs, everything else fake).
    Added to every PP estimate."""
    r = _bench("fit_sweep/fd_runs.json")["runs"].get("fd_8k_pp4_full")
    if not r or r["peak_reserved_gib"] is None:
        return 0.0
    return r["peak_reserved_gib"] * 2**30 - _pp_model("8K", 4, "full")
FIT_POLICIES = [("nothing", "No remat"), ("off", "Offload"), ("none", "DistMoE recomputes"),
                ("sel", "+ attention"), ("seloff", "+ attention + offload"), ("full", "Full remat")]


# TP configs run the best TP TorchTitan offers today: its eager async TP linears
# (AsyncTensorParallelTransform) plus recomputing the attention input's
# all-gather (the attention.tp_gather remat region).
ASYNC_TP = True


def _async_tp_saving(ctx: str, cp: int, tp: int) -> float:
    """Stash this TP setup saves over plain TP (bytes, 93 layers), measured with
    real TP on 64-expert layers (bench/async_tp_stash.json):
      - recomputing attention.tp_gather: the attention projections no longer
        keep the whole gathered (T / cp) x D bf16 input (470 MB per layer at
        32K TP 4); backward re-gathers it from the sequence shard;
      - async TP: the shared expert's w13 (or layer 0's dense FFN) keeps a
        1 / tp shard of its gathered input instead of all of it (352 MB per
        layer at 32K TP 4, 59 MB at 8K TP 2)."""
    if tp == 1 or not ASYNC_TP:
        return 0.0
    T = 8192 if ctx == "8K" else 32768
    x = (T / cp) * 7168 * 2
    return 93 * (x + x * (1 - 1 / tp))


def _split_stash(ctx: str, cp: int, tp: int, pol: str) -> float:
    """One microbatch's 93-layer stash for a setting (none / sel / full) at this
    split, from its 8-layer inventory (CP 1 / TP 1: the 3.4.1 policy runs)."""
    if (cp, tp) == (1, 1):
        return _fsdp_stash(ctx, pol)
    if pol == "seloff":  # recompute attention + offload
        return _split_stash(ctx, cp, tp, "sel") - _offload_bytes((8192 if ctx == "8K" else 32768) / (cp * tp))
    name = f"{ctx.lower()}_{'cp%d' % cp if cp > 1 else ''}{'tp%d' % tp if tp > 1 else ''}"
    # the inventories ran plain TP; full remat keeps only block inputs either way
    return scaled_stash(f"fit_sweep/inv_{name}_{pol}.json") - (_async_tp_saving(ctx, cp, tp) if pol != "full" else 0.0)


def _distmoe_keep_bytes(tokens: float) -> float:
    """DistMoE's buffers for every MoE layer to keep its intermediates (capacity
    factor 1.0, measured at 8K tokens), scaled by tokens per GPU."""
    rows = {r["slot"]: r for r in _bench("dist_moe_slots_8k.json")["rows"]}
    return MOE_LAYERS * (rows[1.0]["context_bytes"] - rows[None]["context_bytes"]) * tokens / 8192


def _offload_bytes(tokens: float) -> float:
    """What offloading the attention projections and feed-forward moves off the
    GPU per microbatch (measured at 8K: recompute attention minus recompute
    attention + offload), scaled by tokens per GPU."""
    peaks = _bench("ladder_8k/peak_memory.json")["peak_reserved_gib"]
    return (peaks["rperf_sel"] - peaks["rperf_off_attn_ff"]) * 2**30 * tokens / 8192


def _fit_cell(ctx: str, cp: int, tp: int, pol: str, pp: int = 1) -> tuple[str, float | None]:
    if pol in ("nothing", "off"):
        return _fit_cell_estimated(ctx, cp, tp, pol, pp)
    return _fit_cell_measured(ctx, cp, tp, pol, pp)


def _fit_cell_estimated(ctx: str, cp: int, tp: int, pol: str, pp: int) -> tuple[str, float | None]:
    """No remat (DistMoE keeps everything) and offload without remat. Anchored on
    the config's own measured setting: DistMoE recomputing (or, if that ran out
    of memory, recomputing attention, plus the stash difference from the
    config's inventory), plus DistMoE's buffers; offload subtracts the measured
    offload volume. PP rows use the calibrated PP model."""
    budget = GPU_BYTES / 2**30
    seq = 8192 if ctx == "8K" else 32768
    tokens = seq / (cp * tp)
    if pp > 1:
        inflight = pp * -(-93 // pp) / 93
        base = pp_peak_estimate(ctx, pp, "none", cp, tp=tp)
        nothing = base + inflight * _distmoe_keep_bytes(tokens)
        host = inflight * _offload_bytes(tokens)
    else:
        anchor = None
        for a in ("none", "sel", "full"):
            st, v = _fit_cell_measured(ctx, cp, tp, a, pp)
            if st in ("fit", "line", "over") and v is not None:
                anchor = (a, v * 2**30)
                break
        if anchor is None:
            return "none", None
        a, v = anchor
        nothing = v + _split_stash(ctx, cp, tp, "none") - _split_stash(ctx, cp, tp, a) + _distmoe_keep_bytes(tokens)
        host = _offload_bytes(tokens)
    value = nothing if pol == "nothing" else nothing - host
    if pol == "off" and host > HOST_BYTES_PER_GPU:
        return "host", None
    value /= 2**30
    st = "fit" if value <= budget else "line" if value <= budget * 1.005 else "over"
    return st + "_model", value


def _fit_cell_measured(ctx: str, cp: int, tp: int, pol: str, pp: int = 1) -> tuple[str, float | None]:
    """(status, peak GiB) of one measured setting: status is fit, over, oom,
    host (offload needs more host memory than a GB300 node has), est (not run,
    estimated over) or none (no data). Peaks are full-depth, fake PG;
    CP runs report their first step's peak."""
    budget = GPU_BYTES / 2**30
    if pp > 1:
        r = (_bench("fit_sweep/fd_runs.json")["runs"].get(f"fd_{ctx.lower()}_pp{pp}_{pol}")
             if (cp, tp) == (1, 1) else None)
        if r is not None:  # measured (PP 4, hybrid: real PP, fake everything else)
            if r["oom"]:
                return "oom", None
            if r["peak_reserved_gib"] is None:
                return "none", None
            v = r["peak_reserved_gib"]
        else:
            if pol == "seloff" and ctx == "32K" and cp == 1:
                return "host", None
            v = pp_peak_estimate(ctx, pp, pol, cp, tp=tp) / 2**30
            st = "fit" if v <= budget else "line" if v <= budget * 1.005 else "over"
            return st + "_model", v
    elif (ctx, cp, tp) == ("8K", 1, 1):  # the 3.4.1 ladder (CUDA graphs)
        peaks = _bench("ladder_8k/peak_memory.json")["peak_reserved_gib"]
        run = {"sel": "rperf_sel", "seloff": "rperf_off_attn_ff", "full": "rperf_full"}.get(pol)
        if run is None:
            return "est", None
        v = peaks[run]
    elif (ctx, cp, tp) == ("32K", 1, 1):  # the 32K eager runs
        runs = _bench("ladder_32k/eager_runs.json")["runs"]
        if pol == "full":
            v = runs["full"]["peak_reserved_gib"]
        elif pol == "seloff":
            return "host", None
        else:
            return "est", None
    else:
        r = _bench("fit_sweep/fd_runs.json")["runs"].get(
            f"fd_{ctx.lower()}_{'cp%d' % cp if cp > 1 else ''}{'tp%d' % tp if tp > 1 else ''}_{pol}")
        if r is None:
            # not run: offload past the host's memory, or no remat where it clearly cannot fit
            return ("host" if pol == "seloff" else "est"), None  # not run
        if r["oom"]:
            return "oom", None
        if r["peak_reserved_gib"] is None:
            return "none", None
        v = r["peak_reserved_gib"]
    return ("fit" if v <= budget else "line" if v <= budget * 1.005 else "over"), v


GREEDY_STATES = [("nothing", "No remat"), ("off", "+ offload"), ("dm", "+ DistMoE recomputes"),
                 ("attn", "+ recompute attention"), ("full", "Full remat")]


def _setting_estimates(ctx: str, cp: int, tp: int, pp: int, v: int = 1) -> dict:
    """Peak (bytes) of every remat setting of one config, measured or not:
    FSDP rows anchor on the config's first measured setting and add the stash
    differences from its 8-layer inventory; PP rows use the calibrated PP model.
    Keys: none (DistMoE recomputes), sel (+ recompute attention), full."""
    if pp > 1:
        return {pol: pp_peak_estimate(ctx, pp, pol, cp, v, tp) for pol in ("none", "sel", "full")}
    for a in ("none", "sel", "full"):
        st, v = _fit_cell_measured(ctx, cp, tp, a, pp)
        if st in ("fit", "line", "over") and v is not None:
            break
    else:
        raise ValueError(f"no measured setting for {ctx} CP {cp} TP {tp}")
    # the anchor is a measured plain-TP run: put back async TP's saving where the
    # anchor setting had it subtracted, so the anchor itself is corrected too
    anchor = v * 2**30 - (_async_tp_saving(ctx, cp, tp) if a != "full" else 0.0)
    return {pol: anchor + _split_stash(ctx, cp, tp, pol) - _split_stash(ctx, cp, tp, a)
            for pol in ("none", "sel", "full")}


def _zero1_estimates(ctx: str, tp: int) -> dict:
    """Peaks (bytes) of ZeRO-1 + EP 128 + TP (no PP, no FSDP) per setting, which
    TorchTitan cannot run without PP: the activations of the measured FSDP +
    EP 64 + TP 4 config (its peaks minus its weight footprint; same TP, so the
    same tokens per GPU) plus ZeRO-1 + EP 128 + TP's weight footprint (3.2.3).
    TP 8 halves TP 4's activations (half the tokens per GPU)."""
    E4 = _setting_estimates(ctx, 1, 4, 1)
    acts = {k: x - ep_tp_parts(3, 64, 4)["total"] for k, x in E4.items()}
    scale = 4 / tp
    return {k: ep_tp_parts(1, 128, tp)["total"] + a * scale for k, a in acts.items()}


def greedy_fit(ctx: str, cp: int, tp: int, pp: int, v: int = 1, zero1: bool = False) -> dict:
    """The greedy approach of 3.4.1 for one config, state by state: no remat;
    + offload the attention projections and feed-forward (if the host can hold
    it); + DistMoE recomputes; + recompute attention; and if still over, full
    remat (+ offloading the block inputs where that is what fits). The first
    state under the budget is the pick; then the memory left over buys back
    DistMoE's buffer in 5% steps. Every state has a peak: measured where a run
    exists, else estimated; a note marks states whose run ran out of memory or
    whose offload would not fit the host. Returns {"states": [(key, GiB,
    estimated, note)], "pick": key or None, "back": fraction, "final": GiB}."""
    budget = GPU_BYTES / 2**30
    tokens = (8192 if ctx == "8K" else 32768) / (cp * tp)
    inflight = _pp_inflight_share(pp, v) if pp > 1 else 1.0
    D = inflight * _distmoe_keep_bytes(tokens) / 2**30
    O = inflight * _offload_bytes(tokens) / 2**30
    host_ok = O * 2**30 <= HOST_BYTES_PER_GPU
    E = {k: x / 2**30 for k, x in (_zero1_estimates(ctx, tp) if zero1 else
                                    _setting_estimates(ctx, cp, tp, pp, v)).items()}
    interleaved = v > 1 or zero1  # no measured runs for these

    def measured(pol):
        """(GiB or None, note) of a measured run of this setting (1F1B only)."""
        if interleaved:
            return None, ""
        if tp > 1 and ASYNC_TP and pol != "full":  # measured with plain TP; use the async estimate
            return None, ""
        st, v = _fit_cell_measured(ctx, cp, tp, pol, pp)
        if st == "oom":
            return None, "OOM"
        return (v, "") if st in ("fit", "line", "over") and not str(st).endswith("_model") else (None, "")

    def state(key, est_value, pol=None):
        v, note = measured(pol) if pol else (None, "")
        return (key, v, False, note) if v is not None else (key, est_value, True, note)

    states = [("nothing", E["none"] + D, True, "")]
    off_note = "" if host_ok else "host full"
    states.append(("off", E["none"] + D - O, True, off_note))
    if host_ok:
        states.append(("dm", E["none"] - O, True, ""))
        states.append(state("attn", E["sel"] - O, "seloff"))
    else:
        states.append(state("dm", E["none"], "none"))
        states.append(state("attn", E["sel"], "sel"))
    states.append(state("full", E["full"], "full"))
    if (ctx, cp, tp, pp) == ("32K", 1, 1, 1):  # full remat is at the line; offloading the block inputs fits
        states[-1] = ("full", _bench("ladder_32k/eager_runs.json")["runs"]["full_block"]["peak_reserved_gib"],
                      False, "")
    pick, back, final = None, 0.0, None
    for key, v, e, note in states:
        if note:  # ran out of memory, or the host cannot hold the offload
            continue
        if v <= budget:
            pick, final = key, v
            break
    if pick in ("dm", "attn", "full"):
        back = min(1.0, int((budget - final) / D * 20) / 20)
        final += back * D
    block = (ctx, cp, tp, pp) == ("32K", 1, 1, 1) and pick == "full"
    offload = pick == "off" or (pick in ("dm", "attn") and host_ok) or block
    return {"states": states, "pick": pick, "back": back, "final": final, "offload": offload}


# Configs whose measured run at the greedy pick ran out of memory, and the
# DistMoE buy-back measured to fit (bench/pick_sweep): (context, CP, TP, PP,
# sequences per microbatch) -> buy-back. 8K CP 2: the estimate is anchored on
# CP's step-1 peak, and later steps hold more. 8K with 2 sequences: its estimate
# is borrowed from 32K CP 2 (same tokens per GPU), 16 GiB low.
_BUYBACK_CAP = {("8K", 2, 1, 1, 1): 0.45, ("8K", 1, 1, 1, 2): 0.10}


def greedy_fit_row(ctx: str, cp: int, tp: int, pp: int, v: int = 1, mb: int = 1, zero1: bool = False) -> dict:
    """greedy_fit for one row of 3.5 (rows with mb > 1 sequences per microbatch
    borrow the row with the same tokens per GPU), with the buy-back capped where
    the measured run needed less (_BUYBACK_CAP)."""
    src = FIT_MICROBATCH[(ctx, cp, mb)] if mb > 1 else (ctx, cp, tp, pp)
    g = dict(greedy_fit(*src, v=v, zero1=zero1))
    cap = _BUYBACK_CAP.get((ctx, cp, tp, pp, mb))
    if cap is not None and g["back"] > cap:
        tokens = (8192 if src[0] == "8K" else 32768) / (src[1] * src[2])
        inflight = _pp_inflight_share(src[3], v) if src[3] > 1 else 1.0
        g["final"] -= (g["back"] - cap) * inflight * _distmoe_keep_bytes(tokens) / 2**30
        g["back"] = cap
    return g


def _compute_scale(ctx: str, cp: int, tp: int, mb: int = 1) -> float:
    """Measured over modeled compute (forward + backward GPU time) of the FSDP
    512 + EP 64 config with this split, each at its greedy pick
    (bench/pick_sweep: fake PG steps on one GPU). PP and ZeRO-1 rows
    use the FSDP run with the same split (ZeRO-1 TP 8: TP 4's). Splits without a
    measured run borrow the same split at the other context, then (for CP) a
    measured CP run, then the same context's no-split run."""
    tp_run = 4 if tp == 8 else tp
    other = "32K" if ctx == "8K" else "8K"
    # the same split here, then the same split at the other context, then any CP
    # run if this split has CP (CP's kernels are what differ), then no split here
    tries = [(ctx, cp, tp_run, mb), (ctx, cp, tp_run, 1), (other, cp, tp_run, 1)]
    if cp > 1:
        tries += [(c, k, 1, 1) for c in (ctx, other) for k in (2, 4)]
    tries.append((ctx, 1, 1, 1))
    for c, k, t, m in tries:
        name = f"pick_{c.lower()}_cp{k}_tp{t}" + ("_mb2" if m > 1 else "")
        path = _Path(__file__).resolve().parent / "bench" / "pick_sweep" / f"{name}.json"
        if path.exists():
            return _compute_scale_of(c, k, t, m, _json.loads(path.read_text())["fwd_bwd_busy_s"])
    return 1.0


@_functools.lru_cache(maxsize=None)
def _compute_scale_of(ctx: str, cp: int, tp: int, mb: int, measured_s: float) -> float:
    import kimi_k3_step_time as st
    g = greedy_fit_row(ctx, cp, tp, 1, mb=mb)
    d = st.StepModel().step(st.Config(ctx, 1, cp, tp, rows=mb, async_tp=ASYNC_TP, **greedy_policy(g)))["detail"]
    return measured_s / (d["compute"] + d["recompute"] + d["offload"] + d["memory"] + d["weight_prep"])


def greedy_policy(g: dict) -> dict:
    """The step model's remat settings (kimi_k3_step_time.Config) of a greedy
    pick: what it recomputes, the share of MoE layers whose DistMoE keeps its
    intermediates, and whether it offloads."""
    remat = {"nothing": "none", "off": "none", "dm": "none", "attn": "attn", "full": "full"}[g["pick"]]
    keep = 1.0 if g["pick"] in ("nothing", "off") else g["back"]
    return {"remat": remat, "dm_keep": keep, "offload": g["offload"]}


def fit_configs_table(kind: str = "fsdp", context: str | None = None) -> str:
    """Each config's greedy path to under one GPU: the peak per GPU of
    every state up to the first that fits (the pick), 'not needed' after it, and
    the pick's final peak once the memory left over buys back DistMoE's buffer.
    The ranking uses each config's pick. context: only that context's rows (the
    page's context toggle switches between them)."""
    green, red = "background: rgba(0, 131, 0, 0.12);", "background: rgba(227, 73, 72, 0.12);"
    pick_style = "outline: 2px solid #2a78d6; outline-offset: -2px; font-weight: 600;"
    out = ['<table class="dtable fit-compact"><tr><th>Config</th>'
           + "".join(f"<th>{lab}</th>" for _, lab in GREEDY_STATES) + "</tr>"]
    gb = lambda v: f"{v * 2**30 / 1e9:.0f} GB"
    # kind: fsdp (no PP), zero1 (ZeRO-1 + EP 128 + TP, modeled), pp (1F1B),
    # interleaved (PP rows that fit with 1F1B, v 2 and 4); PP rows grouped by degree
    ctxs = [context] if context else ["8K", "32K"]
    rows = [((ctx, 1, tp, 1), 1, 1) for ctx in ctxs for tp in (4, 8)] if kind == "zero1" else []
    pp_order = lambda r: (r[3], r[0] != "8K", r[1] * r[2], r[2])  # PP degree, context, split, CP before TP
    fit_rows = [r for r in FIT_ROWS if r[0] in ctxs]
    for r in (fit_rows if kind == "fsdp" else sorted(fit_rows, key=pp_order) if kind != "zero1" else []):
        if kind == "fsdp" and r[3] == 1:
            rows.append((r, 1, 1))
            rows += [((ctx, cp, 1, 1), mb, 1) for (ctx, cp, mb) in FIT_MICROBATCH if (ctx, cp, 1, 1) == r]
        elif kind == "pp" and r[3] > 1:
            rows.append((r, 1, 1))
        elif kind == "interleaved" and r[3] > 1 and greedy_fit(*r)["pick"] is not None:
            rows += [(r, 1, v) for v in (2, 4)]
    zero1, last_pp = kind == "zero1", None
    for (ctx, cp, tp, pp), mb, v in rows:
        if pp > 1 and pp != last_pp:
            out.append(f'<tr><td colspan="{len(GREEDY_STATES) + 1}" style="font-weight: 600; '
                       f'background: var(--code-bg, rgba(0, 0, 0, 0.04));">PP {pp}</td></tr>')
            last_pp = pp
        # one short label (the context toggle sets the context; PP rows sit under
        # their PP group header) and one small mesh line
        label = " x ".join(x for x in (f"CP {cp}" if cp > 1 else "", f"TP {tp}" if tp > 1 else "") if x) or "no split"
        if zero1:
            label = f"TP {tp}"
        if v > 1:
            label += f", v = {v}"
        dp = 512 // (pp * cp * tp)
        mesh = " &middot; ".join([f"DP {dp}"] + ([f"CP {cp}"] if cp > 1 else [])
                                 + ([f"TP {tp}"] if tp > 1 else [])
                                 + (["EP 128", "no FSDP"] if zero1 else
                                    [f"FSDP {dp * cp}", f"EP {64 if pp == 1 else 512 // pp}"]))
        if mb > 1:
            label += f", {mb} sequences per microbatch"
        g = greedy_fit_row(ctx, cp, tp, pp, v=v, mb=mb, zero1=zero1)
        cells, done = "", False
        inline = lambda t: f' <span class="subi">{t}</span>' if t else ""
        for key, val, e, note in g["states"]:
            if done:
                cells += '<td style="color: var(--muted);">&ndash;</td>'
                continue
            if key == g["pick"]:
                txt = gb(val) if not g["back"] else f"{gb(val)} &rarr; {gb(g['final'])}"
                pnote = (f"+{g['back']:.0%}" if g["back"] else
                         "+ block offload" if (ctx, cp, tp, pp, mb) == ("32K", 1, 1, 1, 1) else "")
                cells += f'<td style="{green}{pick_style}">{txt}{inline(pnote)}</td>'
                done = True
                continue
            cells += f'<td style="{red}">{gb(val)}{inline(note)}</td>'
        tint = ' style="box-shadow: inset 4px 0 0 #2a78d6;"' if mb > 1 else ""
        label_bg = ' style="background: rgba(42, 120, 214, 0.14);"' if mb > 1 else ""
        out.append(f'<tr{tint}><td{label_bg}>{label}<span class="sub">{mesh}</span></td>{cells}</tr>')
    out.append("</table>")
    return "".join(out)


GLOBAL_TOKENS_PER_GPU = 16 * 1024 * 1024 // 512  # tokens each GPU processes per optimizer step


# Steps of the fit tree, in the order the post reaches them; each `::: tree-step
# <name>` marker in blog/*.md switches the tree to that step.
TREE_STEPS = ["dp", "zero1", "zero2", "zero3", "ep", "tp", "pp", "acts"]


def _acts_dots(ctx: str, pp: int, cp: int = 1) -> list:
    """Tree dots for 3.5: each config's peak at its greedy pick (or over the
    budget if nothing fits). pp == 1: FSDP + EP 64 at no split, CP 2 / 4, TP 2 /
    4; pp > 1: ZeRO-1 + PP 4 / 8 / 16 (with cp, only PP 8 / 16)."""
    def peak(*cfg):
        g = greedy_fit(*cfg)
        return g["final"] * 2**30 if g["pick"] else 10 * GPU_BYTES
    if pp == 1:
        return [(lab, peak(ctx, c, t, 1)) for lab, c, t in
                (("1", 1, 1), ("C2", 2, 1), ("C4", 4, 1), ("T2", 1, 2), ("T4", 1, 4))]
    degrees = (8, 16) if cp > 1 else (4, 8, 16)
    return [(str(P), peak(ctx, cp, 1, P)) for P in degrees]


def _tree_rows() -> list[dict]:
    """Rows of the fit tree (weight footprint = persistent state + working set
    per GPU, against one GPU): label, depth, step that adds it, and
    either one value or a set of TP-degree dots."""
    z = {r["label"]: sum(r["persistent"]) + sum(r["working"]) for r in zero_parts("8K")}
    tp_dots = lambda zero, ep: [(t, ep_tp_parts(zero, ep, t)["total"]) for t in (1, 2, 4, 8)]
    pp_dots = [(P, pp_weight_parts(P)["total"]) for P in (4, 8, 16)]
    return [
        {"label": "Data parallel", "depth": 0, "step": "dp", "value": z["No sharding"]},
        {"label": "ZeRO-1", "depth": 1, "step": "zero1", "value": z["ZeRO-1"]},
        {"label": "+ EP 64 + TP", "depth": 2, "step": "tp", "dots": tp_dots(1, 64)},
        {"label": "+ EP 128 + TP", "depth": 2, "step": "tp", "dots": tp_dots(1, 128)},
        {"label": "+ PP", "depth": 2, "step": "pp", "dots": pp_dots},
        {"label": "acts, 8K", "depth": 3, "step": "acts", "dots": _acts_dots("8K", 4)},
        {"label": "acts, 32K", "depth": 3, "step": "acts", "dots": _acts_dots("32K", 4)},
        {"label": "acts, 32K CP4", "depth": 3, "step": "acts", "dots": _acts_dots("32K", 4, cp=4)},
        {"label": "ZeRO-2", "depth": 1, "step": "zero2", "value": z["ZeRO-2"]},
        {"label": "ZeRO-3 / FSDP", "depth": 1, "step": "zero3", "value": z["ZeRO-3 / FSDP"]},
        {"label": "+ EP 64", "depth": 2, "step": "ep", "value": z["FSDP + EP 64"]},
        # 3.5: weights + activations, each config at its greedy pick (C = CP, T = TP)
        {"label": "acts, 8K", "depth": 3, "step": "acts", "dots": _acts_dots("8K", 1)},
        {"label": "acts, 32K", "depth": 3, "step": "acts", "dots": _acts_dots("32K", 1)},
    ]


def fit_tree(cur: str | None = None) -> str:
    """The fit tree as an SVG. cur=None: every row carries data-step and the
    page script sets each row's class (future / new / past) while scrolling;
    cur=<step>: a static snapshot at that step (the inline fallback on narrow
    screens). A row that does not fit is muted once a later step has passed."""
    rows = _tree_rows()
    order = {s: i for i, s in enumerate(TREE_STEPS)}
    w, rh, top, indent = 300, 30, 34, 16
    gx, gw = 214, 56  # gauge: x, width (one GPU = full)
    fit_c, over_c = "#008300", "#e34948"
    h = top + rh * len(rows) + 30
    out = [f'<svg class="fit-tree-svg" viewBox="0 0 {w} {h}" width="{w}" role="img" '
           'aria-label="which configs fit their weight footprint in one GPU so far">',
           _text(0, 14, "What fits so far", 13, INK, weight=700),
           _text(0, 28, "per GPU vs one GPU: weights, then + activations", 11, MUTED)]
    # branch lines: from each row up to its parent (the nearest row above with depth - 1)
    for i, r in enumerate(rows):
        if r["depth"] == 0:
            continue
        j = max(k for k in range(i) if rows[k]["depth"] == r["depth"] - 1)
        x = 4 + (r["depth"] - 1) * indent
        y0, y1 = top + rh * j + 18, top + rh * i + 12
        r["branch"] = (f'<path d="M{x} {y0} V{y1} H{x + indent - 4}" fill="none" stroke="{GRID}" '
                       'stroke-width="1.5"/>')
    for i, r in enumerate(rows):
        y = top + rh * i
        if cur is None:
            cls = "ft-row"
        else:
            st = order[r["step"]] - order[cur]
            cls = "ft-row " + ("ft-future" if st > 0 else "ft-new" if st == 0 else "ft-past")
        fits = r["value"] <= GPU_BYTES if "value" in r else any(v <= GPU_BYTES for _, v in r["dots"])
        cls += " ft-fit" if fits else " ft-over"
        out.append(f'<g class="{cls}" data-step="{r["step"]}">')
        out.append(f'<rect class="ft-hl" x="-4" y="{y - 2}" width="{w + 8}" height="{rh - 4}" rx="5" fill="transparent"/>')
        out.append(r.get("branch", ""))
        x = 4 + r["depth"] * indent
        out.append(_text(x, y + 16, r["label"], 12, INK, weight=600))
        if "value" in r:
            v = r["value"]
            out.append(f"<title>{html.escape(r['label'])}: {_dec(v)} per GPU, "
                       f"{'fits' if fits else 'over'} one GPU</title>")
            out.append(_text(gx - 8, y + 16, ("\u2713 " if fits else "\u2717 ") + _dec(v), 12,
                             fit_c if fits else over_c, "end", weight=600))
            out.append(f'<rect x="{gx}" y="{y + 7}" width="{gw}" height="8" rx="4" fill="{GRID}"/>')
            out.append(f'<rect x="{gx}" y="{y + 7}" width="{gw * min(v / GPU_BYTES, 1):.1f}" height="8" rx="4" '
                       f'fill="{fit_c if fits else over_c}"/>')
            if not fits:
                out.append(_text(gx + gw + 4, y + 16, "\u00bb", 12, over_c, weight=700))
        else:
            out.append(f"<title>{html.escape(r['label'])}: "
                       + "; ".join(f"TP {t} {_dec(v)}" for t, v in r["dots"]) + "</title>")
            for k, (t, v) in enumerate(r["dots"]):
                cx = gx - 50 + 26 * k
                ok = v <= GPU_BYTES
                out.append(f'<circle cx="{cx}" cy="{y + 11}" r="7" fill="{fit_c if ok else SURFACE}" '
                           f'stroke="{fit_c if ok else over_c}" stroke-width="1.5"/>')
                out.append(_text(cx, y + 15, str(t), 9, "#ffffff" if ok else over_c, "middle", weight=700))
        out.append("</g>")
    ly = top + rh * len(rows) + 14
    out.append(f'<circle cx="6" cy="{ly - 4}" r="5" fill="{fit_c}"/>')
    out.append(_text(15, ly, "fits", 11, INK2))
    out.append(f'<circle cx="52" cy="{ly - 4}" r="5" fill="{SURFACE}" stroke="{over_c}" stroke-width="1.5"/>')
    out.append(_text(61, ly, "over (dots: degree; C = CP, T = TP)", 11, INK2))
    out.append("</svg>")
    return "".join(out)


def fsdp_ep_parts(ctx: str = "8K", cp: int = 1, tp: int = 1) -> dict:
    """FSDP + EP 64 per GPU with each sequence split over cp x tp GPUs; same
    rules as zero_parts. CP ranks fold into FSDP; TP (with sequence
    parallelism) also splits the dense weights and the vocab-parallel LM head
    tp ways, while the routed experts fold TP into EP. The shards stay 1/512."""
    d = _data()
    P = d["persistent"]["model"]
    tot = lambda k: sum(P[k].values())
    S = d["symbols"]
    T = d["contexts"][ctx]["seq_len"]
    split = cp * tp
    full = d["contexts"][ctx]["quant"]["full"]["off"]["total"]
    dm = d["cp_sweep"][ctx][str(split)]["nopp_f4"]
    tl = T / split
    meta = MOE_LAYERS * routing_metadata(64, NUM_EXPERTS / 64, tl)
    acts = full / split + recompute_working_set(ctx, tl) + dm["saved"] + dm["output"] + dm["scratch"] + meta
    blk = {r["key"]: r["numel"] for r in d["scopes"]["kda_layer"]["stored"]}
    q_blk = dense_quantized_params()
    routed = blk["routed"] / 64
    dense = sum(blk.values()) - blk["routed"]
    layer_w = MXFP8_WEIGHT_BYTES * (q_blk / tp + routed) + 2 * (dense - q_blk) / tp
    layer_g = 4 * (dense / tp + routed)
    shards = sum(padded_shards(d, 512, expert_padding(NUM_EXPERTS / 64, 8)))
    lm = S["V"] * S["D"]
    chunk_loop = 6 * lm / tp + tl / d["chunked_loss"] * (442e3 + 4 * S["V"] / tp) + 4 * tl * S["D"]
    buffers = 2 * (layer_w + layer_g)
    seqs = d["global_tokens"] / T
    return {"cp": cp, "tp": tp, "tokens": tl, "microbatches": seqs * split / 512, "acts": acts, "meta": meta,
            "shards": shards,
            "buffers": max(buffers, chunk_loop), "loop": chunk_loop > buffers,
            "total": shards + acts + max(buffers, chunk_loop)}


def cp_table(ctx: str = "8K") -> str:
    """FSDP + EP 64 at CP 1 / 2 / 4 / 8, shaded against the row above."""
    rows = [fsdp_ep_parts(ctx, cp) for cp in (1, 2, 4)]
    head = ["FSDP + EP 64", "Tokens / GPU", "Microbatches", "Activations", "Persistent state", "Working set",
            "Total", "x GPU"]
    out = ['<table class="dtable"><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    prev = None
    for r in rows:
        sh = lambda k: ("" if prev is None or abs(r[k] - prev[k]) <= 1e-6 * max(r[k], 1) else
                        ' style="background: rgba(0, 131, 0, 0.12)"' if r[k] < prev[k]
                        else ' style="background: rgba(227, 73, 72, 0.15)"')
        fits = r["total"] <= GPU_BYTES
        buf = _dec(r["buffers"]) + f'<span class="sub">{"chunked-loss loop" if r["loop"] else "2 layers in flight"}</span>'
        out.append(f'<tr><td>CP {r["cp"]}</td><td>{r["tokens"]:,.0f}</td><td>{r["microbatches"]:g}</td>'
                   f'<td{sh("acts")}>{_dec(r["acts"])}<span class="sub">incl. {_dec(r["meta"])} DistMoE indices</span></td>'
                   f'<td>{_dec(r["shards"])}</td><td{sh("buffers")}>{buf}</td>'
                   f'<td{sh("total")}><b>{_dec(r["total"])}</b><span class="sub">{"fits" if fits else "over one GPU"}</span></td>'
                   f'<td>{r["total"] / GPU_BYTES:.2f}</td></tr>')
        prev = r
    out.append("</table>")
    return "".join(out)


def tp_table(ctx: str = "8K") -> str:
    """TP next to CP of the same degree; each TP row shaded against its CP row."""
    pairs = [(fsdp_ep_parts(ctx, cp=k), fsdp_ep_parts(ctx, tp=k)) for k in (2, 4)]
    head = ["FSDP + EP 64", "Tokens / GPU", "Activations", "Working set", "Total", "x GPU"]
    out = ['<table class="dtable"><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    for c, t in pairs:
        for r, ref in ((c, None), (t, c)):
            sh = lambda k: ("" if ref is None or abs(r[k] - ref[k]) <= 1e-3 * max(r[k], 1) else
                            ' style="background: rgba(0, 131, 0, 0.12)"' if r[k] < ref[k]
                            else ' style="background: rgba(227, 73, 72, 0.15)"')
            name = f"CP {r['cp']}" if r["tp"] == 1 else f"TP {r['tp']}"
            delta = "" if ref is None else f'<span class="sub">{_dec(ref["total"] - r["total"])} less than CP {ref["cp"]}</span>'
            buf = _dec(r["buffers"]) + f'<span class="sub">{"chunked-loss loop" if r["loop"] else "2 layers in flight"}</span>'
            out.append(f'<tr><td>{name}</td><td>{r["tokens"]:,.0f}</td><td{sh("acts")}>{_dec(r["acts"])}</td>'
                       f'<td{sh("buffers")}>{buf}</td><td{sh("total")}><b>{_dec(r["total"])}</b>{delta}</td>'
                       f'<td>{r["total"] / GPU_BYTES:.2f}</td></tr>')
    out.append("</table>")
    return "".join(out)


def split_steps(ctx: str = "8K") -> str:
    """FSDP + EP 64 per-GPU totals with each sequence split by CP or TP."""
    rows = [("FSDP + EP 64", fsdp_ep_parts(ctx), "#1baf7a"),
            ("+ CP 2", fsdp_ep_parts(ctx, cp=2), "#2a78d6"), ("+ CP 4", fsdp_ep_parts(ctx, cp=4), "#2a78d6"),
            ("+ TP 2", fsdp_ep_parts(ctx, tp=2), "#eb6834"), ("+ TP 4", fsdp_ep_parts(ctx, tp=4), "#eb6834")]
    return log2_bars([(label, r["total"], color) for label, r, color in rows],
                     f"FSDP + EP 64 per-GPU memory with CP or TP at {ctx}, log2 axis")


def rank0_chunk_layers(P: int, v: int) -> float:
    """Mean layers in rank 0's chunks: 93 layers split over P x v virtual stages,
    the first 93 % (P v) one layer longer; rank 0 runs stages 0, P, 2P, ..."""
    base, extra = divmod(93, P * v)
    sizes = [base + (1 if r * P < extra else 0) for r in range(v)]
    return sum(sizes) / v


def pp_inflight(P: int, v: int, M: int) -> int:
    """Chunk-microbatches rank 0 holds at its peak: P with 1F1B (v = 1); with
    Interleaved 1F1B (PyTorch's _get_warmup_ops), (v - 1) x P + 2 (P - 1)
    warmup forward chunks plus the steady state's next forward."""
    if v == 1:
        return P
    return min((v - 1) * P + 2 * (P - 1) + 1, M * v)


def pp_parts(ctx: str = "8K", P: int = 8, zero: int = 1, cp: int = 1, tp: int = 1, v: int = 1) -> dict:
    """Per GPU on the first PP stage (the worst one under 1F1B), as on the
    memory page but with MXFP8 compute weights and two layers in flight.
    Each stage holds ceil(93 / P) layers on 512 / P GPUs, with FSDP and EP
    (EP = the stage's GPUs) inside the stage. ZeRO-1 (FSDP's default under PP)
    keeps the stage's compute weights gathered and its gradients unsharded all
    step; ZeRO-3 reshards every microbatch. 1F1B keeps P microbatches in flight
    on the first stage."""
    d = _data()
    lay = {r["key"]: r["numel"] for r in d["layers"][0]["scope"]["stored"]}
    layer_n, routed_n = sum(lay.values()), lay["routed"]
    dense_n = layer_n - routed_n
    q_blk = dense_quantized_params()
    g = 512 // P
    ls = -(-93 // P)
    act = d["contexts"][ctx]["quant"]["full"]["off"]
    head = sum(r["bytes"] for r in act["regions"] if r["label"].startswith("Head") or r["label"] == "Embedding")
    split = cp * tp
    seqs = d["global_tokens"] / act["seq_len"]
    m = seqs * P * split / 512
    dm = d["cp_sweep"][ctx][str(split)][f"pp{P}_f4"]
    tl = act["seq_len"] / split
    # layer-microbatches in flight on rank 0: P microbatches x the stage's
    # layers with 1F1B; with interleaving, more chunks of fewer layers
    held = round(pp_inflight(P, v, int(m)) * rank0_chunk_layers(P, v))
    meta = held * routing_metadata(g, NUM_EXPERTS / g, tl)
    dm_scale = held / (P * ls)  # DistMoE's saved inputs / outputs are per layer-microbatch too
    acts = (held * (act["total"] - head) / 93 / split + recompute_working_set(ctx, tl)
            + (dm["saved"] + dm["output"]) * dm_scale + dm["scratch"] + meta)
    mo = 8 * ls * layer_n / g
    block_w = MXFP8_WEIGHT_BYTES * (q_blk / tp + routed_n / g) + 2 * (dense_n - q_blk) / tp
    block_g = 4 * (dense_n / tp + routed_n / g)
    if zero == 1:
        w, gr, temp = ls * block_w, ls * block_g, 0.0
    else:
        w, gr, temp = 0.0, 4 * ls * layer_n / g, 2 * (block_w + block_g)
    total = mo + gr + acts + w + temp
    return {"P": P,
        "v": v,
        "held": held, "v": v, "held": held, "zero": zero, "cp": cp, "tp": tp, "layers": ls, "gpus": g, "experts": 896 // g,
            "microbatches": m, "mo": mo, "grads": gr, "acts": acts, "meta": meta, "weights": w, "temp": temp,
            "working": w + gr + temp,
            "total": total,
            "valid": m >= P}


BF16_PEAK, MXFP8_PEAK = 2.5e15, 5e15
BF16_EFF, MXFP8_EFF = 0.70, 0.60
DENSE_SHAPES = "dense" if DENSE_MXFP8 else "dense_bf16"  # section of bench/shapes_GB300.json
DENSE_PEAK, DENSE_EFF = (MXFP8_PEAK, MXFP8_EFF) if DENSE_MXFP8 else (BF16_PEAK, BF16_EFF)
DENSE_PREC = "MXFP8" if DENSE_MXFP8 else "bf16"
KDA_US_PER_TOKEN = 0.45  # forward + remat forward + backward, per token per KDA layer (measured model)


def roofline_ops(ctx: str = "8K") -> list:
    """Roofline compute per GPU per step: (op, FLOPs or None, precision,
    seconds). Every GPU processes global_tokens / 512 tokens per step whatever
    the parallelism, so these are the same for every config."""
    d = _data()
    S = d["symbols"]
    sc = {k: {r["key"]: r["numel"] for r in v["stored"]} for k, v in d["scopes"].items()}
    kda, mla = sc["kda_layer"], sc["mla_layer"]
    T = 8192 if ctx == "8K" else 32768
    tg = d["global_tokens"] / 512
    dense = lambda l: l["attention"] + l["shared"] + l["others"]
    layer0 = kda["attention"] + 3 * S["D"] * S["F"]
    n_kda, n_mla = 69, 24
    dense_n = layer0 + (n_kda - 1) * dense(kda) + n_mla * dense(mla)
    expert_n = S["k"] * kda["routed"] / S["E"] * (n_kda + n_mla - 1)
    f8, b16 = MXFP8_EFF * MXFP8_PEAK, BF16_EFF * BF16_PEAK
    ops = [
        ("Dense linears", 8 * tg * dense_n, DENSE_PREC, 8 * tg * dense_n / (DENSE_EFF * DENSE_PEAK)),
        ("Routed experts", 8 * tg * expert_n, "MXFP8", 8 * tg * expert_n / f8),
        ("LM head", 6 * tg * S["V"] * S["D"], "bf16", 6 * tg * S["V"] * S["D"] / b16),
    ]
    mla_f = 4.5 * tg * T * S["H"] * (S["Dn"] + S["Dr"] + S["Dv"]) * n_mla
    ops.append(("MLA attention", mla_f, "bf16", mla_f / b16))
    ops.append(("KDA attention", None, "bf16", tg * KDA_US_PER_TOKEN * 1e-6 * n_kda))
    nm = sum(nonmatmul_bytes(ctx).values())
    ops.append(("Non-matmul (memory-bound; FSDP 512 + EP 64)", None, "HBM", nm / HBM_BW))
    return ops


def roofline_table(ctx: str = "8K") -> str:
    ops = roofline_ops(ctx)
    total = sum(o[3] for o in ops)
    head = ["Op", "TFLOPs per GPU per step", "Precision (efficiency)", "Time", "Share"]
    eff = {"MXFP8": f"MXFP8 ({MXFP8_EFF:.0%} of 5 PF)", "bf16": f"bf16 ({BF16_EFF:.0%} of 2.5 PF)"}
    out = ['<table class="dtable"><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    for name, fl, prec, t in ops:
        fl_s = f"{fl / 1e12:,.0f}" if fl else ("-" if prec == "HBM" else "measured")
        prec_s = eff[prec] if fl else ("bytes / 8 TB/s" if prec == "HBM" else "bf16 (measured time)")
        out.append(f"<tr><td>{name}</td><td>{fl_s}</td><td>{prec_s}</td>"
                   f"<td>{t:.2f} s</td><td>{t / total:.0%}</td></tr>")
    out.append(f"<tr><td><b>Total</b></td><td></td><td></td><td><b>{total:.1f} s</b></td><td></td></tr>")
    out.append("</table>")
    return "\n".join(out)


SPLITS = [(1, 1), (2, 1), (4, 1), (1, 2), (1, 4)]
_GREEN = ' style="background: rgba(0, 131, 0, 0.12)"'
_RED = ' style="background: rgba(227, 73, 72, 0.15)"'


def _bench(name: str) -> dict:
    return _json.loads((_Path(__file__).resolve().parent / "bench" / name).read_text())


def _log_interp(pts: list, x: float) -> float:
    """Piecewise-linear in log x through sorted (x, y) points, clamped at the ends."""
    import math
    if x <= pts[0][0]:
        return pts[0][1]
    if x >= pts[-1][0]:
        return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * math.log(x / x0) / math.log(x1 / x0)


@_functools.lru_cache(maxsize=None)
def distmoe_eff(tl: int, ep: int, precision: str = "mxfp8") -> float:
    """DistMoE's routed-expert kernels (grouped GEMMs with dispatch and combine
    fused in) as a fraction of peak, at tl local tokens per microbatch and EP
    ep, counting 8 FLOPs per parameter per token (forward, remat, backward).

    What sets it is the rows each expert gets: tl x 16 (top-k) / (896 / ep)
    experts per GPU, so lowering EP at the same tokens hurts like shrinking the
    tokens. Measured in the FSDP 512 + EP 64 and EP 32 fake PG
    steps (their collectives move no data, so this is the kernels alone), as
    one curve over rows per expert (the two EPs agree within a point where they
    overlap); any EP reads that curve at its own rows per expert. Below
    the lowest measured point, the bare grouped GEMM's measured drop at the
    same rows per expert extends it (bench/shapes_GB300.json: EP 32 and EP 64
    fall on one curve over rows per expert).

    precision="bf16": the same steps with bf16 experts (bench/expert_bf16/), as
    a fraction of bf16 peak."""
    import re
    S = _data()["symbols"]
    n_expert = {r["key"]: r["numel"] for r in _data()["scopes"]["kda_layer"]["stored"]}["routed"] / S["E"]
    flops = 8 * _data()["global_tokens"] / 512 * S["k"] * n_expert * 92  # per GPU per step
    bench = _Path(__file__).resolve().parent / "bench"
    folder, peak = {"mxfp8": (bench, MXFP8_PEAK), "bf16": (bench / "expert_bf16", BF16_PEAK)}[precision]
    rows_of = lambda tokens, e: tokens * 16 * e / NUM_EXPERTS
    by_rows = {}
    for f in sorted(folder.glob("step_sweep_*k_cp*_tp*.json")):
        ctx, cp, tp = re.match(r"step_sweep_(\d+)k_cp(\d)_tp(\d)", f.stem).groups()
        t = _json.loads(f.read_text())["fwd_bwd_by_class_s"]["DistMoE grouped GEMM (+fused dispatch/combine)"]
        by_rows.setdefault(rows_of(int(ctx) * 1024 // (int(cp) * int(tp)), 64), []).append(flops / t / peak)
    if precision == "mxfp8":
        for f in sorted((bench / "ep32_sweep").glob("*.json")):
            d = _json.loads(f.read_text())
            t = d["fwd_bwd_by_class_s"]["DistMoE grouped GEMM (+fused dispatch/combine)"]
            by_rows.setdefault(rows_of(d["local_tokens"], d["ep"]), []).append(flops / t / peak)
    curve = sorted((k, sum(v) / len(v)) for k, v in by_rows.items())
    rows = rows_of(tl, ep)
    if rows >= curve[0][0]:
        return _log_interp(curve, rows)
    grouped = sorted({(v["rows_per_expert"], v["gemm_eff"]) for v in _bench("shapes_GB300.json")["experts"]["data"].values()})
    return curve[0][1] * _log_interp(grouped, rows) / _log_interp(grouped, curve[0][0])


def _eff_cell(eff: float, assumed: float) -> str:
    """% of peak, green at or above the assumption, red more than 5 points below."""
    sh = _GREEN if eff >= assumed - 0.005 else _RED if eff < assumed - 0.05 else ""
    return f"<td{sh}>{eff:.0%}</td>"


def compute_eff_table(ctx: str = "8K") -> str:
    """What each compute op reaches at each split's shapes, as a share of its
    peak: dense GEMMs (bf16, the KDA and MLA layers' linears weighted by layer
    count), DistMoE's expert kernels (MXFP8, EP 64, measured in the
    fake PG steps), MLA (FA4, bf16, at the GPU's heads). KDA's
    chunked kernel has no clean FLOP count: its column is the speedup over no
    split, against the split's degree."""
    T = 8192 if ctx == "8K" else 32768
    sh = _bench("shapes_GB300.json")
    fa = _bench("mla_fa4_GB300.json")["mla_fa4"]["data"]["heads"][str(T)]
    head = ["Split", "Dense GEMMs", "DistMoE experts (EP 64)", "MLA attention", "KDA speedup (ideal = degree)"]
    out = ['<table class="dtable"><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    for cp, tp in SPLITS:
        dn = sh[DENSE_SHAPES]["data"][f"m{T // cp}_tp{tp}"]
        dense = (69 * dn["kda_layer"]["eff"] + 24 * dn["mla_layer"]["eff"]) / 93
        ex = distmoe_eff(T // (cp * tp), 64)
        mla = fa[str(96 // (cp * tp))]["fwd_bwd_tflops"] * 1e12 / BF16_PEAK
        cpf = 1.0
        if cp > 1:
            r = {x["seq_len"]: x for x in _bench(f"kda_cp_GB300_cp{cp}.json")["results"]}[T]
            cpf = r["cp_fwd_bwd_ms"] / r["local_fwd_bwd_ms"]
        deg = cp * tp
        kda = f"{deg / (cpf * tp / KDA_TP_SPEEDUP[ctx][tp]):.1f}x of {deg}" if deg > 1 else "-"
        out.append(f"<tr><td>{'no split' if deg == 1 else ('CP ' + str(cp) if cp > 1 else 'TP ' + str(tp))}</td>"
                   f"<td>{dense:.0%}</td><td>{ex:.0%}</td><td>{mla:.0%}</td><td>{kda}</td></tr>")
    out.append("</table>")
    return "".join(out)


def dense_m_chart() -> str:
    """Dense GEMM efficiency in MXFP8 (share of the MXFP8 peak, forward + both
    backward GEMMs) against M, the rows (a microbatch's
    tokens on the GPU), log2 x axis, for two linears with explicit shapes
    (bench/shapes_GB300.json, dense; measured from 2,048 rows):
    the wide q projection, the shape most of the dense work has, and MLA's
    narrowest projection wkv_b. Lines per TP degree (TP divides N), and the band
    of M our configs use."""
    import math as _m
    data = _bench("shapes_GB300.json")["dense"]["data"]
    colors = {1: "#2a78d6", 2: "#1baf7a", 4: "#eda100", 8: "#eb6834"}
    pw, gap, h, l, t, bt = 345, 50, 300, 52, 26, 222
    w = l + 2 * pw + gap + 10
    xlo, xhi, ylo, yhi = _m.log2(1500), _m.log2(80000), 0.0, 0.75
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="dense GEMM efficiency against M">']
    configs = [(4096, "8K CP 2, 64K CP 16"), (8192, "8K, 64K CP 8"), (16384, "8K 2 sequences, 64K CP 4"),
               (32768, "64K CP 2"), (65536, "64K TP 2")]
    panels = (("kda_layer", "q_proj", "Wide: q projection, K = 7,168, N = 12,288 / TP"),
              ("mla_layer", "wkv_b", "Narrow: MLA's wkv_b, K = 512, N = 24,576 / TP"))
    for pi, (scope, gemm, title) in enumerate(panels):
        x0 = l + pi * (pw + gap)
        X = lambda v: x0 + pw * (_m.log2(v) - xlo) / (xhi - xlo)
        Y = lambda v: bt - (bt - t) * (v - ylo) / (yhi - ylo)
        out.append(f'<rect x="{X(4096):.1f}" y="{t}" width="{X(65536) - X(4096):.1f}" height="{bt - t}" '
                   'fill="rgba(42, 120, 214, 0.07)"/>')
        out.append(_text(X(4096) + 4, t + 12, "our configs", 10, MUTED, "start"))
        for v in (0.0, 0.25, 0.5, 0.75):
            out.append(f'<line x1="{x0}" x2="{x0 + pw}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}"/>')
            if pi == 0:
                out.append(_text(x0 - 6, Y(v) + 4, f"{v:.0%}", 10, MUTED, "end"))
        out.append(f'<line x1="{x0}" x2="{x0 + pw}" y1="{bt}" y2="{bt}" stroke="{INK2}" stroke-width="1.2"/>')
        for v in (2048, 4096, 8192, 16384, 32768, 65536):
            out.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{bt}" y2="{bt + 4}" stroke="{INK2}"/>')
            out.append(_text(X(v), bt + 16, f"{v:,}", 10, MUTED, "middle"))
        out.append(_text(x0 + pw / 2, t - 10, title, 11, INK, "middle", weight=600))
        out.append(_text(x0 + pw / 2, bt + 32, "M (rows), log2 axis", 10, MUTED, "middle"))
        for tp, c in colors.items():
            pts = sorted((v["m"], next(g["eff"] for g in v[scope]["gemms"] if g["name"] == gemm))
                         for v in data.values() if v["tp"] == tp)
            if len(pts) >= 2:
                # solid between neighbouring measurements, dashed across gaps wider
                # than 2x in M (nothing measured there)
                for (m0, e0), (m1, e1) in zip(pts, pts[1:]):
                    dash = ' stroke-dasharray="4 4"' if m1 > 2 * m0 else ""
                    out.append(f'<line x1="{X(m0):.1f}" y1="{Y(e0):.1f}" x2="{X(m1):.1f}" y2="{Y(e1):.1f}" '
                               f'stroke="{c}" stroke-width="2"{dash}/>')
            for m, e in pts:
                out.append(f'<g><title>TP {tp}, M = {m:,}: {e:.0%} of MXFP8 peak</title>'
                           f'<circle cx="{X(m):.1f}" cy="{Y(e):.1f}" r="4" fill="{c}" stroke="#f9f9f7" stroke-width="1.5"/></g>')
        for m, name in configs:
            out.append(f'<line x1="{X(m):.1f}" x2="{X(m):.1f}" y1="{bt}" y2="{bt - 8}" stroke="{INK}" stroke-width="1.5"/>')
            out.append(f'<g><title>{name}: M = {m:,}</title><circle cx="{X(m):.1f}" cy="{bt}" r="3" fill="{INK}"/></g>')
    for k, (tp, c) in enumerate(colors.items()):
        out.append(f'<rect x="{l + 110 * k}" y="{h - 18}" width="12" height="12" rx="2" fill="{c}"/>')
        out.append(_text(l + 18 + 110 * k, h - 8, f"TP {tp}", 11, INK2, "start"))
    out.append(_text(l + 450, h - 8, "black ticks: M of our configs (8K CP 2 to 64K TP 2)", 11, INK2, "start"))
    out.append("</svg>")
    return "".join(out)


def rows_per_expert_chart() -> str:
    """DistMoE's expert kernels (share of MXFP8 peak, forward + recompute +
    backward) against a GPU's local tokens per microbatch, measured in
    fake PG steps at EP 64 (the FSDP 512 sweep) and EP 32
    (bench/ep32_sweep), one line per EP and context (solid 8K, dashed 32K: at
    the same tokens, 32K runs half the microbatches and comes out about 2
    points higher). Under the axis: the rows per expert (local tokens x 16 /
    experts per GPU) of each EP.
    log2 x axis."""
    import math as _m
    import re
    S = _data()["symbols"]
    n_expert = {r["key"]: r["numel"] for r in _data()["scopes"]["kda_layer"]["stored"]}["routed"] / S["E"]
    flops = 8 * _data()["global_tokens"] / 512 * S["k"] * n_expert * 92
    cls = "DistMoE grouped GEMM (+fused dispatch/combine)"
    bench = _Path(__file__).resolve().parent / "bench"
    by = {}
    for f in sorted(bench.glob("step_sweep_*k_cp*_tp*.json")):
        ctx, cp, tp = re.match(r"step_sweep_(\d+)k_cp(\d)_tp(\d)", f.stem).groups()
        t = _json.loads(f.read_text())["fwd_bwd_by_class_s"][cls]
        by.setdefault((64, int(ctx) * 1024), {}).setdefault(int(ctx) * 1024 // (int(cp) * int(tp)), []).append(flops / t / MXFP8_PEAK)
    for f in sorted((bench / "ep32_sweep").glob("*.json")):
        d = _json.loads(f.read_text())
        by.setdefault((32, d["context"]), {}).setdefault(d["local_tokens"], []).append(flops / d["fwd_bwd_by_class_s"][cls] / MXFP8_PEAK)
    meas = {key: sorted((tl, sum(v) / len(v)) for tl, v in pts.items()) for key, pts in by.items()}
    colors = {64: "#eb6834", 32: "#2a78d6"}
    w, h, l, r, t, bt = 700, 368, 128, 34, 24, 240
    xmin, xmax = 1700, 20000
    X = lambda v: l + (w - l - r) * (_m.log2(v) - _m.log2(xmin)) / (_m.log2(xmax) - _m.log2(xmin))
    ylo, yhi = 0.38, 0.52
    Y = lambda v: bt - (bt - t) * (v - ylo) / (yhi - ylo)
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="DistMoE efficiency against local tokens, EP 64 and EP 32, 8K and 32K">']
    for v in (0.40, 0.44, 0.48, 0.52):
        out.append(f'<line x1="{l}" x2="{w - r}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}"/>')
        out.append(_text(l - 6, Y(v) + 4, f"{v:.0%}", 10, MUTED, "end"))
    out.append(f'<line x1="{l}" x2="{w - r}" y1="{bt}" y2="{bt}" stroke="{INK2}" stroke-width="1.2"/>')
    ticks = (2048, 4096, 8192, 16384)
    for v in ticks:
        out.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{bt}" y2="{bt + 4}" stroke="{INK2}"/>')
        out.append(_text(X(v), bt + 16, f"{v // 1024}K", 11, INK2, "middle", weight=600))
    out.append(_text((l + w - r) / 2, bt + 32, "local tokens per microbatch on a GPU (rows per rank), log2 axis", 10, MUTED, "middle"))
    rows_lines = [("rows/expert, EP 64", {v: f"{v * 16 * 64 / NUM_EXPERTS / 1000:.1f}K" for v in ticks}, colors[64]),
                  ("rows/expert, EP 32", {v: f"{v * 16 * 32 / NUM_EXPERTS / 1000:.1f}K" for v in ticks}, colors[32])]
    for k, (name, m, c) in enumerate(rows_lines):
        y = bt + 54 + 16 * k
        out.append(_text(l - 6, y, name, 10, INK2, "end", weight=600))
        for v, txt in m.items():
            out.append(_text(X(v), y, txt, 10, MUTED, "middle"))
    for (ep, ctx), pts in sorted(meas.items()):
        pts = [(tl, e) for tl, e in pts if xmin <= tl <= xmax]
        c = colors[ep]
        dash = ' stroke-dasharray="6 4"' if ctx == 32768 else ""
        out.append(f'<polyline fill="none" stroke="{c}" stroke-width="2"{dash} points="'
                   + " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in pts) + '"/>')
        for x, y in pts:
            rp = x * 16 * ep / NUM_EXPERTS
            fill = c if ctx == 8192 else "#f9f9f7"
            out.append(f'<g><title>EP {ep}, {ctx // 1024}K: {x:,} local tokens, {rp:,.0f} rows per expert, {y:.1%} of peak</title>'
                       f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="5" fill="{fill}" stroke="{c}" stroke-width="2"/></g>')
            dx, anchor = (10, "start") if ctx == 32768 else (-10, "end")
            dy = -4 if ep == 64 else 12  # EP 64 labels above, EP 32 below: they meet at large tokens
            out.append(_text(X(x) + dx, Y(y) + dy, f"{y:.0%}", 10, INK2, anchor))
    lx = l - 60
    for ep, c in colors.items():
        for ctx, dash in ((8192, ""), (32768, ' stroke-dasharray="6 4"')):
            out.append(f'<line x1="{lx}" x2="{lx + 22}" y1="{h - 10}" y2="{h - 10}" stroke="{c}" stroke-width="2"{dash}/>')
            out.append(_text(lx + 28, h - 6, f"EP {ep}, {ctx // 1024}K", 11, INK2, "start"))
            lx += 120
    out.append("</svg>")
    return "".join(out)

def ideal_gap_table(ctx: str = "8K") -> str:
    """Measured time over the ideal roofline's, per compute op and split: dense
    GEMMs and routed experts (MXFP8, assumed 60%), MLA (FA4 bf16, assumed 70%),
    KDA (its CP 1, TP 1 time per token, scaled perfectly)."""
    T = 8192 if ctx == "8K" else 32768
    sh = _bench("shapes_GB300.json")
    fa = _bench("mla_fa4_GB300.json")["mla_fa4"]["data"]["heads"][str(T)]
    head = ["Split", "Dense GEMMs", "Routed experts (EP 64)", "MLA attention", "KDA attention"]
    out = [f'<table class="dtable"><caption>Slowdown against an ideal kernel at a fixed fraction of peak, at {ctx}: '
           'measured time / ideal time (1.00x: the ideal kernel is right; red: more than 5% slower)</caption><tr>'
           + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]

    def cell(x):
        # neutral within 5% of the ideal, red tint growing with the gap
        a = 0.0 if x < 1.05 else min(0.45, 0.10 + 0.35 * (x - 1.05) / 1.0)
        style = f' style="background: rgba(227, 73, 72, {a:.2f})"' if a else ""
        return f"<td{style}>{x:.2f}x</td>"

    for cp, tp in SPLITS:
        dn = sh[DENSE_SHAPES]["data"][f"m{T // cp}_tp{tp}"]
        dense = (69 * DENSE_EFF / dn["kda_layer"]["eff"] + 24 * DENSE_EFF / dn["mla_layer"]["eff"]) / 93
        ex = MXFP8_EFF / distmoe_eff(T // (cp * tp), 64)
        mla = BF16_EFF / (fa[str(96 // (cp * tp))]["fwd_bwd_tflops"] * 1e12 / BF16_PEAK)
        cpf = 1.0
        if cp > 1:
            r = {x["seq_len"]: x for x in _bench(f"kda_cp_GB300_cp{cp}.json")["results"]}[T]
            cpf = r["cp_fwd_bwd_ms"] / r["local_fwd_bwd_ms"]
        kda = cpf * tp / KDA_TP_SPEEDUP[ctx][tp]
        out.append(f"<tr><td>CP {cp}, TP {tp}</td>{cell(dense)}{cell(ex)}{cell(mla)}{cell(kda)}</tr>")
    out.append("</table>")
    return "\n".join(out)


def dense_shapes_table(ctx: str = "8K") -> str:
    """Measured dense GEMM efficiency at each split's shapes."""
    d = _bench("shapes_GB300.json")[DENSE_SHAPES]["data"]
    T = 8192 if ctx == "8K" else 32768
    head = ["Split", "<code>M</code> (tokens)", "<code>N</code> (column-parallel) or <code>K</code> (row-parallel)",
            "KDA + MoE layer", "MLA + MoE layer"]
    out = ['<table class="dtable"><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    for cp, tp in SPLITS:
        r = d[f"m{T // cp}_tp{tp}"]
        out.append(f"<tr><td>CP {cp}, TP {tp}</td><td>{T // cp:,}</td><td>{'1/' + str(tp) if tp > 1 else 'whole'}</td>"
                   + _eff_cell(r["kda_layer"]["eff"], DENSE_EFF) + _eff_cell(r["mla_layer"]["eff"], DENSE_EFF) + "</tr>")
    out.append("</table>")
    return "\n".join(out)


def expert_shapes_table(ctx: str = "8K") -> str:
    """DistMoE's routed-expert kernels per split and EP, as a fraction of MXFP8 peak."""
    d = _bench("shapes_GB300.json")["experts"]["data"]
    T = 8192 if ctx == "8K" else 32768
    head = ["Split", "Local tokens", "EP 64 (14 experts per GPU): <code>M</code> per expert", "EP 64",
            "EP 32 (28 experts per GPU): <code>M</code> per expert", "EP 32"]
    out = ['<table class="dtable"><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    for cp, tp in SPLITS:
        tl = T // (cp * tp)
        a, b = d[f"t{tl}_ep64"], d[f"t{tl}_ep32"]
        out.append(f"<tr><td>CP {cp}, TP {tp}</td><td>{tl:,}</td><td>{a['rows_per_expert']:,}</td>"
                   + _eff_cell(distmoe_eff(tl, 64), MXFP8_EFF) + f"<td>{b['rows_per_expert']:,}</td>"
                   + _eff_cell(distmoe_eff(tl, 32), MXFP8_EFF) + "</tr>")
    out.append("</table>")
    return "\n".join(out)


def mla_table(ctx: str = "8K") -> str:
    """Measured FA4 MLA efficiency at each split's heads (Ulysses CP and TP both
    split heads; the sequence stays whole)."""
    d = _bench("mla_fa4_GB300.json")["mla_fa4"]["data"]["heads"]
    T = 8192 if ctx == "8K" else 32768
    head = ["Split", "Heads per GPU", "Forward", "Forward + backward"]
    out = ['<table class="dtable"><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    for cp, tp in SPLITS:
        h = 96 // (cp * tp)
        r = d[str(T)][str(h)]
        out.append(f"<tr><td>CP {cp}, TP {tp}</td><td>{h}</td>"
                   + _eff_cell(r["fwd_tflops"] * 1e12 / BF16_PEAK, BF16_EFF)
                   + _eff_cell(r["fwd_bwd_tflops"] * 1e12 / BF16_PEAK, BF16_EFF) + "</tr>")
    out.append("</table>")
    return "\n".join(out)


HBM_BW = 8e12  # GB200 HBM3e
CTX_TOKENS = {"4K": 4096, "8K": 8192, "32K": 32768}
MX_BYTES = 2 + 1 + 1 / 32  # MXFP8 quantization: read bf16, write fp8 + one scale per 32
# (in, out, TP layout) of each MXFP8 dense linear in a KDA + MoE / MLA + MoE layer
_KDA_LIN = [(7168, 12288, "col")] * 4 + [(12288, 7168, "row"), (7168, 12288, "col"), (6144, 7168, "row"),
                                         (7168, 3584, "rep_local"), (3584, 7168, "rep_local")]
_MLA_LIN = [(7168, 1536, "rep"), (1536, 18432, "col"), (7168, 576, "rep"), (512, 24576, "col"),
            (7168, 12288, "col"), (12288, 7168, "row"), (7168, 12288, "col"), (6144, 7168, "row"),
            (7168, 3584, "rep_local"), (3584, 7168, "rep_local")]


def nonmatmul_bytes(ctx: str = "8K", cp: int = 1, tp: int = 1, ep: int = 64, P: int = 1,
                    split_weights: bool = False, *, rows: int = 1, expert_mxfp8: bool = True,
                    zero1: bool = False, detail: bool = False) -> dict:
    """HBM bytes per GPU per step of the memory-bound work, by class (summed
    over all 93 layers: with PP each GPU runs 1/P of the layers on P times the
    tokens). Full remat: forward ops run twice (forward + remat), backward
    moves about twice a forward's bytes.

    - AttnRes (TorchTitan's fused Triton kernel), per mix over n sources of
      width D: forward and remat each read the n bf16 sources and write the
      output (2n + 2 B x D); backward reads them and the output gradient and
      writes their gradients (4n + 2): (8n + 6) x D in total. Each block's first
      layer also concatenates the stack (3 passes).
    - MXFP8 quantization (MX_BYTES per element): input x three times (forward,
      remat, weight gradient), output gradient twice; weights three times per
      microbatch under ZeRO-3, once per step in both orientations under PP's
      ZeRO-1 (the gathered stage stays alive).
    - FSDP buffer copies: per gather, copy-out of the bf16 gathered weights
      (read + write 2 B); per reduce-scatter, copy-in of bf16 gradients into the
      fp32 buffer (2 + 4 B). Two gathers and one reduce-scatter per layer and
      microbatch under ZeRO-3; once per step under PP's ZeRO-1.
    - Norms (RMSNorm, KDA's L2 / gated norm, MLA's q / kv norms): 4 B per
      element forward, 6 backward: 14 B over forward + remat + backward.
    - Other elementwise, counted from the 8K trace's kernel sizes (full remat):
      about 12 bf16 adds of the whole residual stream per layer (forward,
      its remat replay, and gradient accumulation in backward; 6 B per element
      each); one add per attention-residual mix accumulating the stack's
      gradient, (stack entries) x D per token; about 10 x D elements of fp32 /
      bf16 casts per token per layer (6 B per element); the output gate (22 B x
      12,288) and the shared expert's SwiGLU (22 B x 6,144).
    detail: also report the attention residuals' mix and stack concatenation
    separately ("AttnRes mix", "AttnRes concat"; still included in "Attention
    residuals").

    split_weights: also report the weights' share of MXFP8 quantization as
    "MXFP8 quantize (weights)" (still included in "MXFP8 quantize").
    rows: sequences of ctx tokens packed into one microbatch.
    expert_mxfp8: False for bf16 routed experts (no expert weight quantization)."""
    D, k_routed = 7168, 33.030144e6
    T = CTX_TOKENS[ctx]
    tok = _data()["global_tokens"] / 512  # residual-stream tokens per GPU per step
    mb = tok * cp * tp / (T * rows)  # microbatches per GPU per step (P stages each see P x, on 1/P layers)
    layers = 93
    mixes = cats = 0
    for l in range(layers):
        b, first = l // 12, l % 12 == 0
        stack = b + 1
        n_att = stack + (0 if first else 1)
        mixes += (8 * n_att + 6) + (8 * (stack + 1) + 6)
        if first:
            cats += 2 * stack + 2 * (stack + 1)
    out = {"Attention residuals": (mixes + 3 * cats) * D * tok}
    if detail:
        out["AttnRes mix"], out["AttnRes concat"] = mixes * D * tok, 3 * cats * D * tok

    def lin_q(lins, weights_only=False):
        total = 0.0
        for k, n, lay in lins:
            t = tok * (1 if lay == "rep_local" else tp)  # rows per GPU per step
            kk, nn = (k // tp, n) if lay == "row" else (k, n // tp) if lay == "col" else (k, n)
            total += MX_BYTES * ((0 if weights_only else 3 * t * kk + 2 * t * nn) + nn * kk * w_quant)
        return total
    # Weights: ZeRO-3 re-gathers every microbatch and quantizes them three times
    # (forward, remat, input gradient); PP's ZeRO-1 keeps the gathered stage and
    # both MXFP8 orientations alive, quantizing the stage's 93 / P layers once
    # per step (summed over all layers that is 2 / P per layer).
    w_quant = 3 * mb if P == 1 and not zero1 else 2 / P  # zero1: ZeRO-1 without PP
    experts_local = 896 // ep * k_routed
    dense_q = (69 * lin_q(_KDA_LIN) + 24 * lin_q(_MLA_LIN)) * STEPS_DENSE_MXFP8
    out["MXFP8 quantize"] = dense_q + MX_BYTES * experts_local * 92 * w_quant * expert_mxfp8
    if split_weights:
        out["MXFP8 quantize (weights)"] = ((69 * lin_q(_KDA_LIN, True) + 24 * lin_q(_MLA_LIN, True)) * STEPS_DENSE_MXFP8
                                           + MX_BYTES * experts_local * 92 * w_quant * expert_mxfp8)
    d = {r["key"]: r["numel"] for r in _data()["scopes"]["kda_layer"]["stored"]}
    dm = {r["key"]: r["numel"] for r in _data()["scopes"]["mla_layer"]["stored"]}
    dense = (69 * (d["attention"] + d["shared"] + d["others"]) + 24 * (dm["attention"] + dm["shared"] + dm["others"])) / 93
    gathered = dense / tp + experts_local
    # ZeRO-3: every layer, every microbatch; PP ZeRO-1: the stage's 93 / P layers once per step
    copies = mb * layers if P == 1 and not zero1 else layers / P
    out["FSDP buffer copies"] = (2 * 4 + 6) * gathered * copies
    # Under TP + SP, the residual-stream ops (RMSNorms, residual adds) run on the
    # GPU's tok local tokens; the ops between a TP layer's GEMMs (KDA's gated
    # norm, the output gate, the shared expert's SwiGLU) on 1 / tp of the width
    # but all tp x tok gathered tokens, so their bytes per GPU do not shrink with
    # TP; MLA's q / kv norms follow the replicated low-rank projections, whole
    # width on the gathered tokens.
    norm_el = 69 * (2 * D + 12288) + 24 * (2 * D + (1536 + 512) * tp)
    out["Norms (RMSNorm, L2)"] = 14 * norm_el * tok
    stack_entries = sum(2 * (l // 12 + 1) for l in range(layers))  # per microbatch token, over both mixes
    out["Other elementwise, casts, reductions"] = (
        (12 * 6 * D + 10 * 6 * D + 22 * 12288 + 22 * 6144) * layers + 6 * D * stack_entries) * tok
    return out


_PT = "https://github.com/pytorch/pytorch/blob/13552b67c160007869f7f18b01317a6d89696153/"
_FSDP_KERNELS = [  # (role, kernel, permalink) of FSDP's copy-in / copy-out in the trace
    ("copy-out", "split_with_sizes_copy_out", _PT + "aten/src/ATen/native/cuda/TensorShape.cu#L156"),
    ("all-gather copy-in", "chunk_cat", _PT + "aten/src/ATen/native/cuda/TensorShape.cu#L381"),
    ("reduce-scatter copy-in", "chunk_cat (bf16 to fp32)", _PT + "torch/csrc/distributed/fsdp/ChunkCat.cu#L288"),
]


def nonmatmul_table() -> str:
    """Bytes model vs measured kernel time per memory-bound class, FSDP 512 + EP
    64 at 8K, full remat (bench/step_graphs_fsdp_ep64_8k_v2.json, detailed
    classes). The attention residuals show their mix alone; the stack
    concatenations (0.45 s per step, many more calls than the byte model's one
    per block) are left out of this table. Their note: the mix alone in a
    standalone benchmark, eager PyTorch vs the Triton override
    (bench/attn_res_GB300.json). The step model itself still calibrates on
    step_graphs_fsdp_ep64_8k.json's coarser classes."""
    model = nonmatmul_bytes("8K", detail=True)
    meas = _bench("step_graphs_fsdp_ep64_8k_v2.json")["fwd_bwd_by_detailed_class_s"]
    ar = _bench("attn_res_GB300.json")["impls"]
    elem = sum(v for k, v in meas.items() if k.startswith("Elementwise"))
    rows = [
        ("Attention residuals (mix)", model["AttnRes mix"], meas["Attention residuals: mix"],
         f"eager PyTorch reached {ar['native']['bw_frac']:.0%}, {ar['native']['step_s'] / ar['triton']['step_s']:.0f}x "
         "slower (standalone benchmark)"),
        ("FSDP buffer copies", model["FSDP buffer copies"], meas["FSDP buffer copies"],
         ", ".join(f'<a href="{u}">{k}</a>' for _, k, u in _FSDP_KERNELS)),
        ("MXFP8 quantize", model["MXFP8 quantize"], meas["MXFP8 quantize"], ""),
        ("Norms (RMSNorm, L2)", model["Norms (RMSNorm, L2)"], meas["Norms (RMSNorm, L2)"], ""),
        ("Elementwise: adds, casts, other", model["Other elementwise, casts, reductions"], elem,
         "residual-stream adds and their gradient accumulation, the stack's gradient adds, fp32 / bf16 casts"),
    ]
    head = ["Class", "Estimated bytes per GPU per step", "Ideal time at 8 TB/s", "Measured time",
            "Achieved bandwidth (estimated)"]
    out = ['<table class="dtable"><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    tb = tm = 0.0
    for name, b, m, note in rows:
        tb, tm = tb + b, tm + m
        sub = f'<span class="sub" style="white-space: normal;">{note}</span>' if note else ""
        out.append(f"<tr><td>{name}{sub}</td><td>{b / 1e12:.1f} TB</td><td>{b / HBM_BW:.2f} s</td>"
                   f"<td>{m:.2f} s</td><td>{b / HBM_BW / m:.0%}</td></tr>")
    out.append(f"<tr><td><b>Total</b></td><td>{tb / 1e12:.1f} TB</td><td><b>{tb / HBM_BW:.2f} s</b></td>"
               f"<td><b>{tm:.2f} s</b></td><td>{tb / HBM_BW / tm:.0%}</td></tr>")
    out.append("</table>")
    return "\n".join(out)


# KDA under TP: measured speedup over TP 1 (heads split, but the chunk kernel
# does not scale linearly), per context. TP 8 (ZeRO-1 + EP 128 + TP 8 only):
# TP 4's value times the TP 8 / TP 4 ratio of chunk_kda at 12 vs 24 heads
# (bench/kda_tp_GB300.json: 8K 4.65 / 2.87, 32K 5.75 / 3.10).
KDA_TP_SPEEDUP = {"8K": {1: 1.0, 2: 1.7, 4: 1.7}, "32K": {1: 1.0, 2: 1.8, 4: 3.0}}
for _ctx, _seq in (("8K", 8192), ("32K", 32768)):
    _ms = {r["heads"]: r["fwd_bwd_ms"] for r in _json.loads((_Path(__file__).resolve().parent / "bench"
                                                              / "kda_tp_GB300.json").read_text()) if r["seq_len"] == _seq}
    KDA_TP_SPEEDUP[_ctx][8] = KDA_TP_SPEEDUP[_ctx][4] * _ms[24] / _ms[12]
KDA_FWD_BWD_US, KDA_FWD_US = 0.40, 0.05  # per token per layer at TP 1, CP 1



def _interp(table: dict, x: float) -> float:
    import math
    pts = sorted((float(k), v) for k, v in table.items())
    if x <= pts[0][0]:
        return pts[0][1]
    if x >= pts[-1][0]:
        return pts[-1][1]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if x0 <= x <= x1:
            f = (math.log(x) - math.log(x0)) / (math.log(x1) - math.log(x0))
            return y0 + f * (y1 - y0)


def step_compute(ctx: str = "8K", P: int = 1, cp: int = 1, tp: int = 1, *, shape_aware: bool = True) -> dict:
    """Compute and memory-bound time per GPU per step (no communication, no
    bubble), by op, averaged over the stages. The ideal roofline runs every
    MXFP8 matmul at 60% and every bf16 one at 70%, and memory-bound work at
    8 TB/s. The practical roofline (shape_aware) uses the measured efficiency at
    the config's own shapes and the measured bandwidth of each memory-bound
    class."""
    d = _data()
    S = d["symbols"]
    T = 8192 if ctx == "8K" else 32768
    ep = 512 // P if P > 1 else 64
    tok = d["global_tokens"] / 512
    mb = tok * cp * tp / T  # microbatches per GPU per step, per layer it holds x P / P
    ops = {o[0]: o for o in roofline_ops(ctx)}
    out = {}
    if not shape_aware:
        for name in ("Dense linears", "Routed experts", "LM head", "MLA attention", "KDA attention"):
            out[name] = ops[name][3]
        if tp > 1:  # KDA's measured time still scales with heads per GPU at the uniform rate
            out["KDA attention"] = ops["KDA attention"][3]
        nm = nonmatmul_bytes(ctx, cp=cp, tp=tp, ep=ep, P=P)
        out["Non-matmul (memory-bound)"] = sum(nm.values()) / HBM_BW
        return out
    # dense GEMMs: measured time per layer per microbatch at (T / CP rows, TP split);
    # forward runs twice (remat)
    dense = _bench("shapes_GB300.json")[DENSE_SHAPES]["data"][f"m{T // cp}_tp{tp}"]
    per_layer = {sc: sum(2 * g["fwd"] + g["dgrad"] + g["wgrad"] for g in dense[sc]["gemms"]) * 1e-3
                 for sc in ("kda_layer", "mla_layer")}
    layer0_ffn = 8 * tok * 3 * S["D"] * S["F"] / (dense["kda_layer"]["eff"] * DENSE_PEAK)
    out["Dense linears"] = (69 * per_layer["kda_layer"] + 24 * per_layer["mla_layer"]) * mb + layer0_ffn
    # routed experts: DistMoE's kernels at the config's local tokens
    out["Routed experts"] = ops["Routed experts"][1] / (distmoe_eff(T // (cp * tp), ep) * MXFP8_PEAK)
    # LM head (bf16): measured at T / CP rows
    lm = _bench("kernels_GB300_summary.json")["linears"]["bf16"]["lm_head"]
    out["LM head"] = ops["LM head"][1] / (_interp(lm, T // cp) * 1e12)
    # MLA: forward twice (remat) + backward, at the heads per GPU
    fa = _bench("mla_fa4_GB300.json")["mla_fa4"]["data"]["heads"][str(T)][str(96 // (cp * tp))]
    f = ops["MLA attention"][1] / 4.5  # one forward
    out["MLA attention"] = f / (fa["fwd_tflops"] * 1e12) + 3.5 * f / (fa["fwd_bwd_tflops"] * 1e12)
    # KDA: measured time per token, x the measured CP slowdown, / the TP speedup
    cpf = {"fwd_bwd": 1.0, "fwd": 1.0}
    if cp > 1:
        rows = {r["seq_len"]: r for r in _bench(f"kda_cp_GB300_cp{cp}.json")["results"]}
        r = rows[T]
        cpf = {k: r[f"cp_{k}_ms"] / r[f"local_{k}_ms"] for k in cpf}
    kda_tok = tok * tp  # tokens per GPU per step through its (1 / TP of the) heads
    out["KDA attention"] = (69 * kda_tok * (KDA_FWD_BWD_US * cpf["fwd_bwd"] + KDA_FWD_US * cpf["fwd"]) * 1e-6
                            / KDA_TP_SPEEDUP[ctx][tp])
    # memory-bound: bytes at each class's measured bandwidth (FSDP 512 + EP 64, 8K run)
    meas = _bench("step_graphs_fsdp_ep64_8k.json")["fwd_bwd_by_class_s"]
    ref = nonmatmul_bytes("8K")
    nm = nonmatmul_bytes(ctx, cp=cp, tp=tp, ep=ep, P=P)
    out["Non-matmul (memory-bound)"] = sum(b / HBM_BW / (ref[k] / HBM_BW / meas[k]) for k, b in nm.items())
    return out


_HATCH = (' style="color: var(--muted); background: repeating-linear-gradient(135deg, '
          'rgba(137, 135, 129, 0.10) 0 6px, rgba(137, 135, 129, 0.22) 6px 8px)"')


def compute_table(ctx: str = "8K", P: int = 1) -> str:
    """Compute + memory-bound time per GPU per step (no communication) for one
    family of configs: the ideal and practical rooflines and the practical one's
    parts. Slowdowns against the family's no-split row are red (darker for
    larger), on the total and on the parts that drive it; configs that do not
    fit in memory are hatched."""
    if P == 1:
        label, mem = "FSDP 512, EP 64", lambda cp, tp: fsdp_ep_parts(ctx, cp, tp)
    else:
        label, mem = f"PP {P}, EP {512 // P}", lambda cp, tp: pp_parts(ctx, P, 1, cp, tp)
    head = ["Config", "At fixed efficiency", "Compute model", "Dense linears", "Routed experts",
            "Attention (MLA + KDA)", "Memory-bound"]
    out = ['<table class="dtable"><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    base = base_parts = None
    for cp, tp in SPLITS:
        fits = mem(cp, tp)["total"] <= GPU_BYTES
        u = sum(step_compute(ctx, P, cp, tp, shape_aware=False).values())
        r = step_compute(ctx, P, cp, tp)
        tot = sum(r.values())
        parts = [r["Dense linears"], r["Routed experts"], r["MLA attention"] + r["KDA attention"],
                 r["Non-matmul (memory-bound)"]]
        if base is None:
            base, base_parts = tot, parts
        delta = tot - base

        def red(d):
            # red only for slowdowns, darker with the slowdown's share of the
            # no-split total
            return "" if d < 0.05 else f' style="background: rgba(227, 73, 72, {min(0.45, 0.06 + 0.8 * d / base):.2f})"'

        sh = red(delta)
        diff = "" if abs(delta) < 0.05 else f'<span class="sub">{delta:+.1f} s vs CP 1, TP 1</span>'
        row = "" if fits else _HATCH
        sub = "" if fits else '<span class="sub">does not fit in memory</span>'
        cells = ""
        for x, x0 in zip(parts, base_parts):
            # color the parts that drive the total's growth: at least 0.2 s and a
            # quarter of it
            d = x - x0
            main = d >= max(0.2, 0.25 * delta)
            cells += f"<td{red(d) if main and fits else ''}>{x:.1f} s" + (
                f'<span class="sub">{d:+.1f} s</span>' if main else "") + "</td>"
        out.append(f"<tr{row}><td>{label}, CP {cp}, TP {tp}{sub}</td><td>{u:.1f} s</td>"
                   f"<td{sh if fits else ''}><b>{tot:.1f} s</b>{diff}</td>{cells}</tr>")
    out.append("</table>")
    return "\n".join(out)


def _v(name: str, sub: str) -> str:
    """A math variable with a subscript, e.g. t_comm."""
    return f'<i>{name}</i><sub>{sub}</sub>'


def overlap_formulas(compute_sd: float = 1.3, comm_sd: float = 1.6) -> str:
    """The overlap model as formulas: the shared overlap time, then the two
    penalties, at the given compute and collective slowdowns."""
    tc, tp, to = _v("t", "comm"), _v("t", "compute"), _v("T", "overlap")
    a, k = f"{compute_sd:g}", f"{comm_sd:g}"
    rows = [
        ("def", to, f"min({k} &times; {tc}, {a} &times; {tp})",
         "wall time the two run together, both slowed down"),
        ("pen", "Compute penalty", f"{to} &minus; {to} / {a}",
         "the extra time the overlapped compute took"),
        ("pen", "Collective penalty", f"max(0, {tc} &minus; {to} / {k}) &minus; max(0, {tc} &minus; {tp})",
         "what is left of the collective after the compute ends, beyond what would be exposed anyway"),
    ]
    out = ['<div class="formulas">']
    for kind, lhs, rhs, note in rows:
        out.append(f'<div class="f-row f-{kind}"><span class="f-lhs">{lhs}</span><span class="f-eq">=</span>'
                   f'<span class="f-rhs">{rhs}</span><span class="f-note">{note}</span></div>')
    out.append("</div>")
    return "".join(out)


def hop_formulas() -> str:
    """A PP hop across InfiniBand as formulas: always exposed, plus the compute
    slowdown on both GPUs while it runs (the overlap formulas at 1.1x)."""
    import kimi_k3_step_time as st

    th, tp, to = _v("t", "hop"), _v("t", "compute"), _v("T", "overlap")
    nic, eff = st.IB_GBPS, st.IB_P2P_EFF
    rows = [
        ("def", th, f"bytes / ({eff:g} &times; {nic:.0f} GB/s) = bytes / {eff * nic:.0f} GB/s",
         "a hop's time: one GB200 NIC at 90% of its line rate, as measured"),
        ("def", to, f"min({th}, 1.1 &times; {tp})", "the hop's time, whenever the GPU has compute to run"),
        ("pen", "Compute penalty", f"{to} &minus; {to} / 1.1", "on the sending and the receiving GPU alike"),
    ]
    out = ['<div class="formulas">']
    for kind, lhs, rhs, note in rows:
        out.append(f'<div class="f-row f-{kind}"><span class="f-lhs">{lhs}</span><span class="f-eq">=</span>'
                   f'<span class="f-rhs">{rhs}</span><span class="f-note">{note}</span></div>')
    out.append("</div>")
    return "".join(out)


def fsdp_ib_formula() -> str:
    """Time of an FSDP collective across NVLink domains: a ring per channel, one
    NIC per ring at each domain boundary."""
    import kimi_k3_step_time as st

    tc, n, k = _v("t", "comm"), "<i>n</i>", "<i>k</i>"
    moved = _v("bytes", "moved")
    nv_obs = _v("NVLink", "observed")
    rows = [
        ("def", n, "number of GPUs in the group", "FSDP 512: 512 / TP for dense weights, 8 for an expert shard"),
        ("def", k, "number of GPUs of the group in each NVL domain",
         "so the NICs it has there: 64 / TP for dense weights, 1 for an expert shard; "
         "a group inside one NVL domain (TP, CP, FSDP within a PP stage) has no NIC term: NVLink alone"),
        ("def", "<i>eff</i>", f"{st.IB_COLL_EFF:g} for <i>k</i> &gt; 1, {st.IB_COLL_EFF_ONE_NIC:g} for <i>k</i> = 1",
         "InfiniBand only: the fraction of a NIC's line rate the ring reaches, as measured"),
        ("def", nv_obs, "NCCL's measured all-gather bandwidth at the message size",
         "from about 400 GB/s at 64 MB to about 640 GB/s at 2 GB; observed, so NCCL's efficiency is already in it "
         "(no <i>eff</i>)"),
        ("def", moved, f"bytes &times; ({n} &minus; 1) / {n}",
         "what each GPU receives (all-gather) or sends (reduce-scatter): the whole tensor but its own share"),
        ("pen", tc, f"{moved} / min({nv_obs}, {k} &times; {st.IB_GBPS:.0f} GB/s &times; <i>eff</i>)",
         "the moved bytes over the slower of NVLink and the group's NICs"),
    ]
    out = ['<div class="formulas">']
    for kind, lhs, rhs, note in rows:
        out.append(f'<div class="f-row f-{kind}"><span class="f-lhs">{lhs}</span><span class="f-eq">=</span>'
                   f'<span class="f-rhs">{rhs}</span><span class="f-note">{note}</span></div>')
    out.append("</div>")
    return "".join(out)


def ep_formula() -> str:
    """EP's dispatch and combine: the bytes that leave a GPU, over NVLink, less
    the time the fake PG runs already spent moving them in HBM."""
    import kimi_k3_step_time as st

    out_b, tdir, tep = _v("bytes", "out"), _v("t", "dir"), _v("t", "EP")
    nv_peak = _v("NVLink", "peak")
    rows = [
        ("def", out_b, "local tokens &times; 16 &times; 3,584 &times; 2 B &times; (EP &minus; 1) / EP",
         "each token goes to 16 experts, sent in the 3,584-wide latent in bf16; with balanced routing, "
         "(EP &minus; 1) / EP of the rows go to other GPUs"),
        ("def", tdir, f"{out_b} / {nv_peak} &minus; {out_b} / HBM",
         f"one direction (dispatch or combine). {nv_peak}: {st.NVLINK_GBPS:.0f} GB/s per direction, since DistMoE moves "
         "tokens with its own loads and stores, not NCCL; HBM: 8 TB/s, where the fake PG runs already moved them"),
        ("def", "<i>passes</i>", "2 + the share of MoE layers that recompute",
         "forward and backward, plus DistMoE's recompute in the layers whose intermediates are not kept"),
        ("pen", tep, f"2 &times; <i>passes</i> &times; {tdir}", "dispatch and combine, per MoE layer and microbatch"),
    ]
    out = ['<div class="formulas">']
    for kind, lhs, rhs, note in rows:
        out.append(f'<div class="f-row f-{kind}"><span class="f-lhs">{lhs}</span><span class="f-eq">=</span>'
                   f'<span class="f-rhs">{rhs}</span><span class="f-note">{note}</span></div>')
    out.append("</div>")
    return "".join(out)


def ib_rule_formula() -> str:
    """The NIC rule: bandwidth of a ring across NVLink domains."""
    return ('<div class="formulas"><div class="f-row f-pen"><span class="f-lhs">Bandwidth</span>'
            '<span class="f-eq">=</span><span class="f-rhs">min(<i>NVLink</i><sub>observed</sub>, <i>k</i> &times; one NIC)</span>'
            '<span class="f-note"><i>k</i>: number of GPUs of the FSDP group in each NVL domain</span></div></div>')


def _pp_schedule(P: int, M: int, F: float, B: float, h: float, v: int = 1):
    """Simulate 1F1B (v = 1) or interleaved 1F1B (v chunks per rank) on P
    ranks, in PyTorch's op order: virtual stage q runs on rank q % P; rank r
    runs (v - 1) P + 2 (P - 1 - r) warmup forwards when interleaved (P - 1 - r
    otherwise), then alternates forward / backward. Receives are posted early,
    so a hop moves as soon as it is sent. Returns
    ops (rank, kind, microbatch, chunk, start, end, wait) and hops (src rank,
    dst rank, kind, microbatch, chunk of the receiver, sent, arrived, used)."""
    Q = P * v

    def nth(k, back):
        mb = (k // Q) * P + k % P if v > 1 else k
        c = (k // P) % v
        return mb, (v - 1 - c if back else c)

    order = []
    for r in range(P):
        n = M * v
        warm = min(n, (v - 1) * P + 2 * (P - 1 - r)) if v > 1 else min(n, P - 1 - r)
        ops = [("F",) + nth(k, False) for k in range(warm)]
        f, b = warm, 0
        while b < n:
            if f < n:
                ops.append(("F",) + nth(f, False)); f += 1
            ops.append(("B",) + nth(b, True)); b += 1
        order.append(ops)
    end, free, idx, ops_out, hops = {}, [0.0] * P, [0] * P, [], []
    done = 0
    while done < P * M * v * 2:
        progressed = False
        for r in range(P):
            if idx[r] >= len(order[r]):
                continue
            kind, mb, c = order[r][idx[r]]
            q = c * P + r
            if kind == "F":
                dep = None if q == 0 else ("F", mb, q - 1)
            else:
                dep = ("F", mb, q) if q == Q - 1 else ("B", mb, q + 1)
            if dep is not None and dep not in end:
                continue
            remote = dep is not None and dep[2] % P != r
            ready = 0.0 if dep is None else end[dep] + (h if remote else 0.0)
            start = max(free[r], ready)
            dur = (F if kind == "F" else B) / v
            end[(kind, mb, q)] = start + dur
            ops_out.append((r, kind, mb, c, start, start + dur, max(0.0, ready - free[r]) if dep else 0.0))
            if remote:
                hops.append((dep[2] % P, r, kind, mb, c, end[dep], end[dep] + h, start))
            free[r] = start + dur
            idx[r] += 1
            done += 1
            progressed = True
        if not progressed:
            raise RuntimeError("schedule deadlock")
    return ops_out, hops


def pp_hop_timeline(v: int = 1) -> str:
    """Two-stage 1F1B timeline, one color per microbatch: forwards solid,
    backwards light, hops as arrows in their microbatch's color, and the time a
    stage waits for a hop in flight as a striped box in that color."""
    P, F, B, h = 4, 1.0, 2.0, 0.5
    M = 8
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6", "#e87ba4", "#eda100", "#e34948", "#008300"]
    ops, hops = _pp_schedule(P, M, F, B, h, v)
    tmax = max(o[5] for o in ops)
    lab, lane, gap = 80, 30, 34
    top = 78 if v == 1 else 30  # room for the callout above stage 0
    # interleaved: chunks are half as wide, so a larger scale than plain 1F1B's
    # (~21 px per unit) keeps them readable; it scrolls a little
    w = 960 if v == 1 else int(lab + 20 + 30 * tmax)
    xs = lambda t: lab + (w - lab - 20) * t / tmax
    ys = lambda st: top + st * (lane + gap)
    hgt = top + P * (lane + gap) + 30
    size = 'width="100%"' if v == 1 else f'width="{w}" style="max-width: none"'
    out = [f'<svg viewBox="0 0 {w} {hgt}" {size} role="img" aria-label="pipeline timeline">',
           f'<defs><pattern id="pph-idle-{v}" width="6" height="6" patternUnits="userSpaceOnUse" '
           'patternTransform="rotate(45)"><rect width="6" height="6" fill="#f3f2ee"/>'
           '<rect width="2" height="6" fill="#d9d7cf"/></pattern>']
    for i, c in enumerate(colors):
        out.append(f'<marker id="pph-arr-{v}-{i}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" '
                   f'markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>')
        out.append(f'<pattern id="pph-wait-{v}-{i}" width="5" height="5" patternUnits="userSpaceOnUse" '
                   f'patternTransform="rotate(45)"><rect width="5" height="5" fill="#ffffff"/>'
                   f'<rect width="2.2" height="5" fill="{c}"/></pattern>')
    out.append("</defs>")
    for t in range(0, int(tmax) + 1):
        out.append(f'<line x1="{xs(t):.1f}" x2="{xs(t):.1f}" y1="{top - 8}" y2="{hgt - 26}" stroke="{GRID}"/>')
        out.append(_text(xs(t), hgt - 10, f"{t}", 11, MUTED, "middle"))
    for st in range(P):
        y = ys(st)
        out.append(_text(lab - 10, y + lane / 2 + 4, f"Stage {st}", 13, INK, "end", 600))
        out.append(f'<rect x="{lab}" y="{y}" width="{w - lab - 20}" height="{lane}" fill="url(#pph-idle-{v})" rx="3"/>')
    def tint(c, f=0.35):
        # an opaque pale version of c: f of the color over white
        r, g, b_ = (int(c[k:k + 2], 16) for k in (1, 3, 5))
        return "#" + "".join(f"{round(255 - (255 - v) * f):02x}" for v in (r, g, b_))

    for st, kind, i, ch, a0, b0, _ in ops:
        y, c = ys(st), colors[i % len(colors)]
        fill = c if kind == "F" else tint(c)
        out.append(f'<rect x="{xs(a0):.1f}" y="{y}" width="{xs(b0) - xs(a0):.1f}" height="{lane}" fill="{fill}" '
                   f'stroke="{c}" stroke-width="1.5" rx="3"/>')
        ink = "#ffffff" if kind == "F" else INK
        if v == 1:
            label, fs = f"{kind}{i}", 12
        else:  # chunks are narrow: forwards (solid) show only microbatch and chunk
            label = (f"{i}" if kind == "F" else f"B{i}") + f'<tspan font-size="7" dy="2.5">{ch}</tspan>'
            fs = 9
        out.append(f'<text x="{(xs(a0) + xs(b0)) / 2:.1f}" y="{y + lane / 2 + 4}" font-size="{fs}" fill="{ink}" '
                   f'text-anchor="middle" font-weight="600">{label}</text>')
    # the part of a stage's idle time spent waiting for a hop in flight: from
    # when it was free (or the hop left) until the hop arrives
    waits = {(st, kind, i, c): (a0, wt) for st, kind, i, c, a0, _, wt in ops}
    for src, dst, kind, i, c, sent, arr, used in hops:
        a0, wt = waits[(dst, kind, i, c)]
        lo, hi = max(a0 - wt, sent), arr
        if wt > 1e-9 and hi - lo > 1e-9:
            y = ys(dst)
            out.append(f'<rect x="{xs(lo):.1f}" y="{y + 4}" width="{xs(hi) - xs(lo):.1f}" height="{lane - 8}" '
                       f'fill="url(#pph-wait-{v}-{i % len(colors)})" stroke="{colors[i % len(colors)]}" '
                       f'stroke-width="1.2" rx="2"/>')
    for src, dst, kind, i, ch, sent, arr, used in hops:
        c = colors[i % len(colors)]
        y0 = ys(src) + (lane if dst > src else 0)
        y1 = ys(dst) + (0 if dst > src else lane)
        out.append(f'<line x1="{xs(sent):.1f}" y1="{y0}" x2="{xs(arr):.1f}" y2="{y1}" stroke="{c}" '
                   f'stroke-width="2.5" marker-end="url(#pph-arr-{v}-{i % len(colors)})"/>')
        if used - arr > 1e-6:  # arrived early: the data waits on the receiving stage until it is used
            yw = y1 + (1 if dst > src else -1) * (3 + 3 * (i % 3))  # offset per microbatch so waits don't overlap
            out.append(f'<line x1="{xs(arr):.1f}" y1="{yw}" x2="{xs(used):.1f}" y2="{yw}" stroke="{c}" '
                       f'stroke-width="1.6" stroke-dasharray="2 3" opacity="0.9"/>')
    if v == 1:
        # callout on stage 0's gap between F5 and B2: why it cannot run F6 there
        f5 = next(o for o in ops if o[0] == 0 and o[1] == "F" and o[2] == 5)
        b2 = next(o for o in ops if o[0] == 0 and o[1] == "B" and o[2] == 2)
        g0, g1, y0 = xs(f5[5]), xs(b2[4]), ys(0)
        out.append(f'<rect x="{g0 - 1:.1f}" y="{y0 - 3}" width="{g1 - g0 + 2:.1f}" height="{lane + 6}" fill="none" '
                   f'stroke="{INK}" stroke-width="2" rx="3"/>')
        tx = min(g0 - 260, w - 540)
        out.append(f'<line x1="{tx + 250:.1f}" y1="{y0 - 22}" x2="{(g0 + g1) / 2:.1f}" y2="{y0 - 4}" stroke="{INK}" '
                   f'stroke-width="1.5"/>')
        out.append(_text(tx, y0 - 50, "Stage 0 could run F6 here, but it already holds 4 microbatches,", 12, INK,
                         "start", 600))
        out.append(_text(tx, y0 - 34, "1F1B's limit: it must wait for B2, so for B2's gradient to arrive (the hop).",
                         12, INK, "start", 600))
    out.append("</svg>")
    sw = ('<span style="display: inline-block; width: 12px; height: 12px; border-radius: 2px; '
          'vertical-align: -1px; background: {bg}; border: 1.5px solid {bd}"></span>')
    items = [f'<span>{sw.format(bg=c, bd=c)}{sw.format(bg=tint(c), bd=c)} microbatch {i}</span>'
             for i, c in enumerate(colors[:M])]
    leg = ('<div style="display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 13px; '
           'color: var(--text-secondary); margin: 6px 0">' + "".join(items)
           + '<span>solid: forward (1); light: backward (2)</span>'
           '<span><span style="display: inline-block; width: 12px; height: 12px; border-radius: 2px; '
           'background: repeating-linear-gradient(45deg, #f3f2ee 0 4px, #d9d7cf 4px 6px); vertical-align: -1px">'
           '</span> idle: waiting for the other stage\'s compute</span>'
           '<span><span style="display: inline-block; width: 14px; height: 12px; border-radius: 2px; '
           'border: 1.2px solid #52514e; background: repeating-linear-gradient(45deg, #ffffff 0 2px, '
           '#52514e 2px 4px); vertical-align: -1px"></span> waiting for that microbatch\'s hop</span>'
           '<span>arrows: hops (0.5)</span>'
           '<span>dotted: arrived early, waiting to be used</span></div>')
    svg = "".join(out)
    if v > 1:
        svg = f'<div style="overflow-x: auto; padding-bottom: 6px">{svg}</div>'
    return leg + svg


def bubble_formulas() -> str:
    """Pipeline step time with even stages, as four parts per schedule (M
    microbatches, t one stage's forward + backward per microbatch, h one hop;
    from the schedule simulation), with each part's time for the timelines."""
    t, h, M, P, v = "<i>t</i>", "<i>h</i>", "<i>M</i>", "<i>P</i>", "<i>v</i>"
    Pc, Mc, tc, hc, vc = 4, 8, 3.0, 0.5, 2  # the timelines
    rows = [
        ("Work", "every microbatch's forward and backward",
         f"{M} {t}", Mc * tc, f"{M} {t}", Mc * tc),
        ("Warmup and cooldown", "stages idle while the pipeline fills and drains",
         f"({P} &minus; 1) {t}", (Pc - 1) * tc, f"({P} &minus; 1) {t} / {v}", (Pc - 1) * tc / vc),
        ("Hops, steady state", "stages waiting for hops between warmup and cooldown",
         f"2 ({P} &minus; 1) / {P} &times; {M} {h}", 2 * (Pc - 1) / Pc * Mc * hc, "0", 0.0),
        ("Hops, fill and drain", "hops while the pipeline fills and drains",
         f"2 ({P} &minus; 2) {h}", 2 * (Pc - 2) * hc, f"2 ({P}{v} &minus; 1) {h}", 2 * (Pc * vc - 1) * hc),
    ]
    head = ["Part of the step", "Plain 1F1B", "Time", "Interleaved 1F1B", "Time"]
    out = ['<table class="dtable bubble-table"><tr>' + "".join(f"<th>{x}</th>" for x in head) + "</tr>"]
    tot1 = tot2 = 0.0
    for name, what, f1, n1, f2, n2 in rows:
        tot1, tot2 = tot1 + n1, tot2 + n2
        out.append(f'<tr><td><b>{name}</b><br><span class="sub">{what}</span></td>'
                   f'<td class="f-rhs">{f1}</td><td>{n1:g}</td><td class="f-rhs">{f2}</td><td>{n2:g}</td></tr>')
    out.append(f'<tr><td><b>Step</b></td><td>the sum</td><td><b>{tot1:g}</b></td><td>the sum</td>'
               f'<td><b>{tot2:g}</b></td></tr>')
    out.append(f'<caption>Time for the timelines above: <i>P</i> = {Pc}, <i>M</i> = {Mc}, <i>t</i> = {tc:g}, '
               f'<i>h</i> = {hc:g}, <i>v</i> = {vc}</caption></table>')
    return "".join(out)


def transport_matrix() -> str:
    """Schedules x transports: which combinations TorchTitan runs today, which
    this study adds, and which drop out."""
    titan = ' style="background: rgba(0, 131, 0, 0.12)"'
    new = ' style="background: rgba(42, 120, 214, 0.12)"'
    cells = {
        ("1F1B", "chain"): (titan, "<b>In TorchTitan</b>", "Ranked"),
        ("1F1B", "cache"): (_HATCH, "<b>Not applicable</b>",
                            "A rank sees each microbatch once: nothing to cache, so it is chain"),
        ("1F1B", "direct"): (new, "<b>New in this study</b>", "Against chain, below"),
        ("Interleaved", "chain"): (_HATCH, "<b>Always worse than cache</b>",
                                   "Resends blocks the rank already holds"),
        ("Interleaved", "cache"): (titan, "<b>In TorchTitan</b>", "Ranked"),
        ("Interleaved", "direct"): (new, "<b>New in this study</b>", "Against cache, below"),
    }
    out = ['<table class="dtable tmatrix"><tr><th></th><th>chain</th><th>cache</th><th>direct</th></tr>']
    for sched in ("1F1B", "Interleaved"):
        row = "".join(f"<td{st_}>{head}<br>{note}</td>"
                      for st_, head, note in (cells[(sched, tr)] for tr in ("chain", "cache", "direct")))
        out.append(f"<tr><th>{sched if sched == '1F1B' else 'Interleaved 1F1B'}</th>{row}</tr>")
    out.append("</table>")
    return "\n".join(out)


def transport_diagram(names: tuple = ("chain", "direct", "cache")) -> str:
    """Hop transports (chain, direct, cache, or a subset) on four stages that
    each finish one attention-residual block (stage 0 also holds the embedding
    E): what every forward hop carries, and for direct the blocks sent straight
    to later stages."""
    col = {"h": INK, "E": "#898781", "A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a"}
    lab, sw, gap, top, rowh = 120, 96, 120, 20, 112
    cache_h = 236  # the cache row: two rows of stages, one column per rank
    w = lab + 4 * sw + 3 * gap + 10
    xs = [lab + i * (sw + gap) for i in range(4)]
    extra = 92  # room for the direct row's arcs
    arr = "trd-arr-" + "-".join(names)  # one marker per variant: two diagrams can share a page
    height = (top + 22 + sum(cache_h if n == "cache" else rowh for n in names)
              + (extra - 12 if "direct" in names else 0) - 20)
    out = [f'<svg viewBox="0 0 {w} {height}" width="100%" role="img" '
           f'aria-label="{", ".join(names)} transports">',
           f'<defs><marker id="{arr}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
           'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#52514e"/></marker></defs>']

    def chips(cx, cy, items):
        n, cw = len(items), 18
        x0 = cx - (n * cw - 2) / 2
        for k, it in enumerate(items):
            x = x0 + k * cw
            if it == "h":
                out.append(f'<rect x="{x:.1f}" y="{cy - 8}" width="16" height="16" rx="3" fill="#ffffff" '
                           f'stroke="{INK}" stroke-width="1.5"/>')
                out.append(_text(x + 8, cy + 4, "h", 11, INK, "middle", 700))
            else:
                out.append(f'<rect x="{x:.1f}" y="{cy - 8}" width="16" height="16" rx="3" fill="{col[it]}"/>')
                out.append(_text(x + 8, cy + 4, it, 10, "#ffffff", "middle", 700))

    rows = [
        ("chain", "plain 1F1B", [None] * 4, [["h", "E", "A"], ["h", "E", "A", "B"], ["h", "E", "A", "B", "C"]], False),
        ("direct", "plain 1F1B", [None] * 4, [["h"], ["h"], ["h"]], True),
        ("cache", "interleaved", ["rank 0", "rank 1", "rank 0", "rank 1"],
         [["h", "E", "A"], ["h", "B"], ["h", "C"]], False),
    ]
    rows = [r for r in rows if r[0] in names]
    made = [["E", "A"], ["B"], ["C"], ["D"]]
    y_next = top + 22
    def stage_box(x, y, i):
        out.append(f'<rect x="{x}" y="{y}" width="{sw}" height="40" rx="6" fill="{SURFACE}" '
                   f'stroke="#52514e" stroke-width="1.2"/>')
        out.append(_text(x + sw / 2, y + 16, f"stage {i}", 11, INK2, "middle", 600))
        if i < 3:
            out.append(_text(x + sw / 2, y + 32, "finishes " + " ".join(made[i]), 10, MUTED, "middle"))

    for name, sched, ranks, hops, arcs in rows:
        if name == "cache":
            # two ranks, two chunks each: stages 0 and 2 on rank 0 (left
            # column), 1 and 3 on rank 1 (right column)
            y = y_next + 16
            y_next += cache_h
            out.append(_text(10, y + 20, name, 15, INK, "start", 700))
            out.append(_text(10, y + 38, sched, 11, MUTED, "start"))
            y2 = y + 128
            for r in range(2):
                out.append(_text(xs[r] + sw / 2, y - 8, f"rank {r}", 11, INK2, "middle", 700))
            for i, (x, yy) in enumerate(((xs[0], y), (xs[1], y), (xs[0], y2), (xs[1], y2))):
                stage_box(x, yy, i)
            # hops: 0 -> 1 across, 1 -> 2 back down to rank 0, 2 -> 3 across
            for (xa, ya, xb, yb), items in (((xs[0] + sw + 4, y + 20, xs[1] - 4, y + 20), hops[0]),
                                            ((xs[1] - 4, y + 36, xs[0] + sw + 4, y2 + 4), hops[1]),
                                            ((xs[0] + sw + 4, y2 + 20, xs[1] - 4, y2 + 20), hops[2])):
                out.append(f'<line x1="{xa}" y1="{ya}" x2="{xb}" y2="{yb}" stroke="#52514e" '
                           f'stroke-width="1.5" marker-end="url(#{arr})"/>')
                cy = (ya + yb) / 2 - (14 if ya == yb else 0)
                chips((xa + xb) / 2 + (0 if ya == yb else 32), cy, items)
            # what each rank keeps from its first chunk, reused by its second
            for r, keep in ((0, ["E", "A"]), (1, ["E", "A", "B"])):
                cx = xs[r] + sw / 2
                bw = sw - 8
                by = y + 58
                out.append(f'<line x1="{cx}" y1="{y + 40}" x2="{cx}" y2="{by}" stroke="#52514e" '
                           f'stroke-width="1.3" stroke-dasharray="4 3"/>')
                out.append(f'<rect x="{cx - bw / 2}" y="{by}" width="{bw}" height="40" rx="5" fill="#ffffff" '
                           f'stroke="#52514e" stroke-width="1.1" stroke-dasharray="4 3"/>')
                out.append(_text(cx, by + 13, "keeps", 10, INK2, "middle", 600))
                chips(cx, by + 27, keep)
                out.append(f'<line x1="{cx}" y1="{by + 40}" x2="{cx}" y2="{y2 - 3}" stroke="#52514e" '
                           f'stroke-width="1.3" stroke-dasharray="4 3" marker-end="url(#{arr})"/>')
            continue
        # the direct row needs room above for its arcs, so it and the rows
        # below it shift down by that much
        y_next += extra - 12 if arcs else 0
        y, y_next = y_next, y_next + rowh
        out.append(_text(10, y + 20, name, 15, INK, "start", 700))
        out.append(_text(10, y + 38, sched, 11, MUTED, "start"))
        for i, x in enumerate(xs):
            out.append(f'<rect x="{x}" y="{y}" width="{sw}" height="40" rx="6" fill="{SURFACE}" '
                       f'stroke="#52514e" stroke-width="1.2"/>')
            out.append(_text(x + sw / 2, y + 16, f"stage {i}", 11, INK2, "middle", 600))
            if i < 3:
                blk = made[i]
                out.append(_text(x + sw / 2, y + 32, "finishes " + " ".join(blk), 10, MUTED, "middle"))
            if ranks[i]:
                out.append(_text(x + sw / 2, y + 54, ranks[i], 10, MUTED, "middle"))
        for i, items in enumerate(hops):
            x0, x1 = xs[i] + sw, xs[i + 1]
            out.append(f'<line x1="{x0 + 4}" y1="{y + 20}" x2="{x1 - 4}" y2="{y + 20}" stroke="#52514e" '
                       f'stroke-width="1.5" marker-end="url(#{arr})"/>')
            chips((x0 + x1) / 2, y + 6, items)
        if arcs:
            # one arc per pair of stages, carrying the blocks the later one uses
            for src, dst, blks in ((0, 3, ["E", "A"]), (0, 2, ["E", "A"]), (1, 3, ["B"]), (0, 1, ["E", "A"]),
                                   (1, 2, ["B"]), (2, 3, ["C"])):
                xa, xb = xs[src] + sw / 2 + 6, xs[dst] + sw / 2 - 6
                hgt = 22 + 26 * (dst - src) - (6 if src == 1 else 0)
                c = col[blks[-1]]
                out.append(f'<path d="M{xa:.1f},{y} C{xa:.1f},{y - hgt * 1.33:.1f} {xb:.1f},{y - hgt * 1.33:.1f} '
                           f'{xb:.1f},{y}" fill="none" stroke="{c}" stroke-width="1.6" marker-end="url(#{arr})"/>')
                chips((xa + xb) / 2, y - hgt, blks)
    out.append("</svg>")
    note = ('<p class="sub" style="color: var(--muted); font-size: 13px; margin: 4px 0 0">Above each '
            'forward hop: what it carries; <b>h</b> is the hidden state, colored squares are attention-residual blocks '
            '(E: the embedding). '
            + ('For direct, the arcs above carry each block straight to every later stage. ' if "direct" in names
               else "")
            + 'The backward mirrors each, with gradients.</p>')
    return "".join(out) + note


def overlap_examples() -> str:
    """Two worked examples of the overlap formulas (NVLink slowdowns)."""
    tc, tp, to = _v("t", "comm"), _v("t", "compute"), _v("T", "overlap")
    head = [tc, tp, to, "Compute penalty", "Collective penalty", "Total"]
    out = ['<table class="dtable"><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    for c, w in ((1.0, 10.0), (10.0, 10.0)):
        t = min(1.6 * c, 1.3 * w)
        cpen = t - t / 1.3
        qpen = max(0.0, c - t / 1.6) - max(0.0, c - w)
        out.append(f"<tr><td>{c:g} ms</td><td>{w:g} ms</td><td>{t:.2f} ms</td><td>{cpen:.2f} ms</td>"
                   f"<td>{qpen:.2f} ms</td><td><b>{w + cpen + qpen + max(0.0, c - w):.2f} ms</b></td></tr>")
    out.append("</table>")
    return "\n".join(out)


def overlap_table() -> str:
    """1 GB collectives on 16 GPUs in one NVLink domain: bus bandwidth alone,
    NCCL's SMs, the slowdown of the compute they overlap and their own."""
    bw = {r["op"]: r["busbw_GBps"] for r in _bench("nvl_collectives_GB300_4hosts.json")["rows"]
          if r["tag"] == "nvl_4hosts" and r["bytes"] == 1 << 30}
    ov = {(r["compute"], r["collective"]): r for r in _bench("overlap_GB300_nvl_4hosts.json")["rows"]
          if r["size_mb"] == 1024}
    head = ["1 GB collective", "Bus bandwidth alone", "NCCL SMs", "GEMM slowdown", "Memory-bound slowdown",
            "Collective slowdown"]
    out = ['<table class="dtable"><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    for op, key, label in (("allgather", "all_gather", "All-gather"), ("reducescatter", "reduce_scatter", "Reduce-scatter"),
                           ("alltoall", "all_to_all", "All-to-all")):
        g, m = ov[("bf16_gemm", key)], ov[("memory_bound", key)]
        lo, hi = sorted((g["comm_slowdown"], m["comm_slowdown"]))
        out.append(f"<tr><td>{label}</td><td>{bw[op]:.0f} GB/s</td><td>{g['nccl_blocks']}</td>"
                   f"<td>{g['compute_slowdown']:.2f}x</td><td>{m['compute_slowdown']:.2f}x</td>"
                   f"<td>{f'{lo:.1f}x' if f'{lo:.1f}' == f'{hi:.1f}' else f'{lo:.1f}-{hi:.1f}x'}</td></tr>")
    out.append("</table>")
    return "\n".join(out)


_MATMUL_CLASSES = ("Dense GEMM MXFP8", "Dense GEMM bf16", "DistMoE grouped GEMM (+fused dispatch/combine)", "MLA", "KDA")


def sweep_table() -> str:
    """Practical roofline vs measured fake-PG GPU time for every FSDP 512 + EP 64
    config that runs on one GB300 (8K: all splits; 32K: CP 2 / 4, TP 2 / 4;
    32K without a split needs more than the GPU's memory)."""
    rows = [("8K", 1, 1), ("8K", 2, 1), ("8K", 4, 1), ("8K", 1, 2), ("8K", 1, 4),
            ("32K", 2, 1), ("32K", 4, 1), ("32K", 1, 2), ("32K", 1, 4)]
    head = ["FSDP 512, EP 64", "Compute model", "Measured (fake PG)", "Difference"]
    out = ['<table class="dtable"><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    for ctx, cp, tp in rows:
        path = _Path(__file__).resolve().parent / "bench" / f"step_sweep_{ctx.lower()}_cp{cp}_tp{tp}.json"
        if not path.exists():
            continue
        meas = _json.loads(path.read_text())["fwd_bwd_busy_s"]
        model = sum(step_compute(ctx, 1, cp, tp).values())
        out.append(f"<tr><td>{ctx}, CP {cp}, TP {tp}</td><td>{model:.1f} s</td><td>{meas:.1f} s</td>"
                   f"<td>{model / meas - 1:+.0%}</td></tr>")
    out.append("</table>")
    return "\n".join(out)


NIC_GBPS_GB300 = 100.0  # 800 Gb/s XDR InfiniBand per GPU on the GB300 cluster


def ib_bw_table() -> str:
    """Bus bandwidth across 4 GB300 hosts (16 GPUs) over InfiniBand, per GPU,
    and as a multiple of one GPU's NIC."""
    d = _bench("ib_collectives_GB300_4hosts.json")
    rows = {(r["op"], r["bytes"]): r["busbw_GBps"] for r in d["rows"]}
    names = {"allgather": "All-gather", "reducescatter": "Reduce-scatter", "alltoall": "All-to-all",
             "sendrecv": "Send / recv (rank i to rank i + 8)"}
    sizes = (256 << 20, 1 << 30, 2 << 30)
    head = ["Collective"] + [f"{sz >> 20} MB" for sz in sizes] + ["x one NIC (at 2 GB)"]
    out = ['<table class="dtable"><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    for op, label in names.items():
        cells = "".join(f"<td>{rows[(op, sz)]:.0f} GB/s</td>" for sz in sizes)
        out.append(f"<tr><td>{label}</td>{cells}<td>{rows[(op, sizes[-1])] / NIC_GBPS_GB300:.1f}x</td></tr>")
    out.append("</table>")
    return "\n".join(out)


def xhost_overlap_table() -> str:
    """A 1 GB all-gather overlapping compute: inside an NVLink domain (16 GPUs)
    and across InfiniBand (8 GPUs)."""
    nv = {(r["compute"], r["collective"]): r for r in _bench("overlap_GB300_nvl_4hosts.json")["rows"] if r["size_mb"] == 1024}
    ib = {(r["compute"], r["collective"]): r for r in _bench("overlap_GB300_ib_2hosts.json")["rows"] if r["size_mb"] == 1024}
    head = ["1 GB collective", "NCCL SMs", "GEMM slowdown", "Memory-bound slowdown", "Collective slowdown"]
    out = ['<table class="dtable"><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    for label, d in (("All-gather, inside an NVLink domain", nv), ("All-gather, across InfiniBand", ib)):
        g, m = d[("bf16_gemm", "all_gather")], d[("memory_bound", "all_gather")]
        out.append(f"<tr><td>{label}</td><td>{g['nccl_blocks']}</td><td>{g['compute_slowdown']:.2f}x</td>"
                   f"<td>{m['compute_slowdown']:.2f}x</td><td>{min(g['comm_slowdown'], m['comm_slowdown']):.1f}-"
                   f"{max(g['comm_slowdown'], m['comm_slowdown']):.1f}x</td></tr>")
    out.append("</table>")
    return "\n".join(out)


def nvl_domain_table() -> str:
    """Bandwidth and overlap of NVLink collectives within one host (4 GPUs,
    nccl-tests) and across hosts inside one NVL72 domain (16 and 32 GPUs)."""
    import kimi_k3_step_time as st

    links = st.Links()
    ov = {4: "overlap_GB300_chdefault.json", 16: "overlap_GB300_nvl_4hosts.json", 32: "overlap_GB300_nvl_8hosts.json"}
    head = ["Scope", "All-gather, 1 GB", "All-to-all, 256 MB", "NCCL SMs", "GEMM slowdown",
            "Memory-bound slowdown", "Collective slowdown"]
    out = ['<table class="dtable"><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    for w, label in ((4, "1 host, 4 GPUs"), (16, "4 hosts, 16 GPUs"), (32, "8 hosts, 32 GPUs")):
        ag = _interp(links.by_world[w]["allgather"], 1 << 30) / 1e9
        a2a = _interp(links.by_world[w]["alltoall"], 256 << 20) / 1e9
        d = {(r["compute"], r["collective"]): r for r in _bench(ov[w])["rows"] if r["size_mb"] == 1024}
        g, m = d[("bf16_gemm", "all_gather")], d[("memory_bound", "all_gather")]
        out.append(f"<tr><td>{label}</td><td>{ag:.0f} GB/s</td><td>{a2a:.0f} GB/s</td><td>{g['nccl_blocks']}</td>"
                   f"<td>{g['compute_slowdown']:.2f}x</td><td>{m['compute_slowdown']:.2f}x</td>"
                   f"<td>{min(g['comm_slowdown'], m['comm_slowdown']):.1f}-"
                   f"{max(g['comm_slowdown'], m['comm_slowdown']):.1f}x</td></tr>")
    out.append("</table>")
    return "\n".join(out)


def _ib_scale(hosts: int):
    """The InfiniBand scaling run on `hosts` hosts (4 GPUs each), or None."""
    path = _Path(__file__).resolve().parent / "bench" / f"ib_scale_GB300_{hosts}hosts.json"
    return _json.loads(path.read_text()) if path.exists() else None


def fsdp_ib_table() -> str:
    """FSDP's all-gather and reduce-scatter across InfiniBand over every GPU:
    bandwidth at 1 GB, NCCL's channels and the overlap slowdowns, by island
    size (4 or 8 GPUs on NVLink, each GPU with its own NIC) and job size."""
    runs = [(4, 2, _ib_scale(2), 16), (4, 4, _ib_scale(4), 16), (4, 8, _ib_scale(8), 16)]
    p8 = _Path(__file__).resolve().parent / "bench" / "ib_island8_GB300_4hosts.json"
    if p8.exists():
        runs.append((8, 2, _json.loads(p8.read_text()), 32))
    head = ["Islands", "Channels", "All-gather", "Reduce-scatter", "x one NIC", "GEMM slowdown",
            "Memory-bound slowdown", "Collective slowdown"]
    out = ['<table class="dtable"><caption>1 GB collectives over every GPU; bandwidth alone, and the slowdowns '
           'while overlapping compute</caption><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    rng = lambda xs, f: (f"{min(xs):{f}}-{max(xs):{f}}x" if f"{min(xs):{f}}" != f"{max(xs):{f}}"
                         else f"{xs[0]:{f}}x")
    for size, count, d, ch in runs:
        if not d or not d.get("overlap"):
            continue
        bw = {r["op"]: r["busbw_GBps"] for r in d["rows"] if r["bytes"] == 1 << 30}
        ov = {(r["compute"], r["collective"]): r for r in d["overlap"]["rows"] if r["size_mb"] == 1024}
        g = [ov[("bf16_gemm", k)] for k in ("all_gather", "reduce_scatter")]
        m = [ov[("memory_bound", k)] for k in ("all_gather", "reduce_scatter")]
        out.append(f"<tr><td>{count} of {size} GPUs</td><td>{ch}</td><td>{bw['allgather']:.0f} GB/s</td>"
                   f"<td>{bw['reducescatter']:.0f} GB/s</td><td>{bw['allgather'] / NIC_GBPS_GB300:.1f}x</td>"
                   f"<td>{rng([r['compute_slowdown'] for r in g], '.2f')}</td>"
                   f"<td>{rng([r['compute_slowdown'] for r in m], '.2f')}</td>"
                   f"<td>{rng([r['comm_slowdown'] for r in g + m], '.1f')}</td></tr>")
    out.append("</table>")
    return "\n".join(out)


def expert_ib_table() -> str:
    """All-gather / reduce-scatter in groups with one or two GPUs per island (as
    an expert shard's FSDP replicas), all groups at once: bandwidth at 1 GB."""
    here = _Path(__file__).resolve().parent / "bench"
    runs = []
    p1 = here / "ib_rail_groups_GB300_8hosts.json"
    if p1.exists():
        rows = [r for r in _json.loads(p1.read_text())["rows"] if r["tag"] == "pxn_off"]
        runs.append(("1 per island (8 islands of 4)", 1, rows))
    p2 = here / "ib_island8_GB300_4hosts.json"
    if p2.exists():
        runs.append(("2 per island (2 islands of 8)", 2, _json.loads(p2.read_text())["rail"]))
    head = ["Group's GPUs", "All-gather", "Reduce-scatter", "x one NIC"]
    out = ['<table class="dtable"><caption>1 GB collectives in groups spread over the islands, every group at '
           'once</caption><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    for label, k, rows in runs:
        bw = {r["op"]: r["busbw_GBps"] for r in rows if r["bytes"] == 1 << 30}
        out.append(f"<tr><td>{label}</td><td>{bw['allgather']:.0f} GB/s</td><td>{bw['reducescatter']:.0f} GB/s</td>"
                   f"<td>{min(bw.values()) / NIC_GBPS_GB300:.1f}-{max(bw.values()) / NIC_GBPS_GB300:.1f}x</td></tr>")
    out.append("</table>")
    return "\n".join(out)


def ib_rule_table() -> str:
    """The NIC rule on the GB300 cluster: all-gather / reduce-scatter bandwidth
    at 1 GB for groups with k GPUs in each NVL domain, in units of one NIC."""
    here = _Path(__file__).resolve().parent / "bench"
    pts = []  # (NVL domain size, k, which GPUs, [bandwidths])
    p1 = here / "ib_rail_groups_GB300_8hosts.json"
    if p1.exists():
        rows = [r for r in _json.loads(p1.read_text())["rows"] if r["tag"] == "pxn_off" and r["bytes"] == 1 << 30]
        pts.append((4, 1, "one GPU from each of 8", [r["busbw_GBps"] for r in rows]))
    p8 = here / "ib_island8_GB300_4hosts.json"
    d8 = _json.loads(p8.read_text()) if p8.exists() else None
    if d8:
        pts.append((8, 2, "two GPUs from each of 2", [r["busbw_GBps"] for r in d8["rail"] if r["bytes"] == 1 << 30]))
    bw4 = [r["busbw_GBps"] for h in (2, 4, 8) if _ib_scale(h) for r in _ib_scale(h)["rows"]
           if r["bytes"] == 1 << 30 and r["op"] in ("allgather", "reducescatter")]
    if bw4:
        pts.append((4, 4, "every GPU of 2, 4 or 8", bw4))
    if d8:
        pts.append((8, 8, "every GPU of 2", [r["busbw_GBps"] for r in d8["rows"]
                                             if r["bytes"] == 1 << 30 and r["op"] in ("allgather", "reducescatter")]))
    head = ["NVL domain size", "FSDP group: GPUs of NVL domains", "<i>k</i> (number of GPUs of the FSDP group per NVL domain)",
            "Measured bandwidth", "NICs' worth"]
    out = ['<table class="dtable"><caption>All-gather and reduce-scatter at 1 GB, every FSDP group at once; one NIC is '
           '100 GB/s here</caption><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    for size, k, which, xs in pts:
        out.append(f"<tr><td>{size}</td><td>{which}</td><td><b>{k}</b></td><td>{min(xs):.0f}-{max(xs):.0f} GB/s</td>"
                   f"<td><b>{min(xs) / NIC_GBPS_GB300:.1f}-{max(xs) / NIC_GBPS_GB300:.1f}</b></td></tr>")
    out.append("</table>")
    return "\n".join(out)


def gb200_ib_table() -> str:
    """What the NIC rule means for GB200's 64-GPU domains."""
    import kimi_k3_step_time as st

    nvl = 640  # NVLink all-gather bandwidth at 64 GPUs
    one = st.IB_GBPS * st.IB_COLL_EFF_ONE_NIC
    rows = [
        ("FSDP 512: dense weights", "64 / TP", f"NVLink, about {nvl} GB/s", "InfiniBand is not the limit"),
        ("FSDP 512: an expert shard's 8 replicas, one per NVL domain", "1", f"one NIC, about {one:.0f} GB/s",
         f"{nvl / one:.0f}x slower than the dense weights"),
        ("PP: a hop between two stages", "1 (a pair of GPUs)",
         f"one NIC, about {st.IB_GBPS * st.IB_P2P_EFF:.0f} GB/s", "on the critical path"),
        ("PP: FSDP inside a stage", "-", "NVLink", "never leaves the NVL domain"),
    ]
    head = ["Traffic", "<i>k</i>", "Bandwidth", ""]
    out = ['<table class="dtable"><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    for t, k, b, note in rows:
        out.append(f"<tr><td>{t}</td><td>{k}</td><td>{b}</td><td>{note}</td></tr>")
    out.append("</table>")
    return "\n".join(out)


def pp_ib_table() -> str:
    """PP's hops across InfiniBand: send/recv bandwidth at 1 GB, and the
    compute slowdown on the sending and the receiving GPU of a one-way 1 GB
    transfer (rank i -> rank i + N / 2), by job size."""
    head = ["GPUs (islands of 4)", "Send / recv", "x one NIC", "NCCL SMs per side", "GEMM: sender", "GEMM: receiver",
            "Memory-bound: sender", "Memory-bound: receiver"]
    out = ['<table class="dtable"><caption>1 GB one-way transfers, each pair on a different island</caption><tr>'
           + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    for hosts in (2, 4, 8):
        d = _ib_scale(hosts)
        if not d or not d.get("oneway"):
            continue
        bw = {r["op"]: r["busbw_GBps"] for r in d["rows"] if r["bytes"] == 1 << 30}["sendrecv"]
        rows = [r for r in d["oneway"]["rows"] if r["size_mb"] == 1024]

        def mean(compute, role):
            xs = [r["compute_slowdown"] for r in rows if r["compute"] == compute and r["collective"] == role]
            return sum(xs) / len(xs)

        out.append(f"<tr><td>{4 * hosts} ({hosts})</td><td>{bw:.0f} GB/s</td><td>{bw / NIC_GBPS_GB300:.2f}x</td>"
                   f"<td>{rows[0]['nccl_blocks']}</td><td>{mean('bf16_gemm', 'send_only'):.2f}x</td>"
                   f"<td>{mean('bf16_gemm', 'recv_only'):.2f}x</td><td>{mean('memory_bound', 'send_only'):.2f}x</td>"
                   f"<td>{mean('memory_bound', 'recv_only'):.2f}x</td></tr>")
    out.append("</table>")
    return "\n".join(out)


def one_way_table() -> str:
    """Compute slowdown on the sending and the receiving GPU of a 1 GB one-way
    transfer (a PP hop): over NVLink (2 GPUs of a host) and over InfiniBand (rank
    i on one host to rank i on another), averaged over the ranks."""
    nv = _bench("overlap_GB300_oneway.json")["rows"]
    ib = _bench("overlap_GB300_oneway_ib.json")["rows"]

    def mean(rows, compute, role):
        xs = [r for r in rows if r["compute"] == compute and r["collective"] == role and r["size_mb"] == 1024]
        return sum(r["compute_slowdown"] for r in xs) / len(xs), xs[0]["nccl_blocks"]

    head = ["1 GB one-way transfer", "NCCL SMs per side", "GEMM: sender", "GEMM: receiver",
            "Memory-bound: sender", "Memory-bound: receiver"]
    out = ['<table class="dtable"><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    for label, rows in (("NVLink", nv), ("InfiniBand", ib)):
        gs, blocks = mean(rows, "bf16_gemm", "send_only")
        gr, _ = mean(rows, "bf16_gemm", "recv_only")
        ms, _ = mean(rows, "memory_bound", "send_only")
        mr, _ = mean(rows, "memory_bound", "recv_only")
        out.append(f"<tr><td>{label}</td><td>{blocks}</td><td>{gs:.2f}x</td><td>{gr:.2f}x</td>"
                   f"<td>{ms:.2f}x</td><td>{mr:.2f}x</td></tr>")
    out.append("</table>")
    return "\n".join(out)


def _rank_configs(ctx: str) -> list:
    """The configs of 3.5's tables that fit, each with its greedy pick:
    (label, family, P, v, cp, tp, rows, zero1, greedy result)."""
    out = []
    for c_, cp, tp, pp in FIT_ROWS:
        if c_ != ctx:
            continue
        if pp == 1:
            out.append((f"FSDP {512 // tp}, EP 64", "fsdp", 1, 1, cp, tp, 1, False, greedy_fit_row(ctx, cp, tp, 1)))
            for (mc, mcp, mb), src in FIT_MICROBATCH.items():
                if (mc, mcp, 1, 1) == (ctx, cp, tp, pp):
                    out.append((f"FSDP {512 // tp}, EP 64, {mb} sequences per microbatch", "fsdp", 1, 1, cp, tp, mb,
                                False, greedy_fit_row(ctx, cp, tp, 1, mb=mb)))
            continue
        for v in (1, 2, 4):
            g = greedy_fit_row(ctx, cp, tp, pp, v)
            sched = "1F1B" if v == 1 else f"interleaved v = {v}"
            out.append((f"PP {pp}, {sched}, EP {512 // pp}", "pp", pp, v, cp, tp, 1, False, g))
    for tp in (4, 8):
        out.append((f"ZeRO-1, EP 128", "zero1", 1, 1, 1, tp, 1, True, greedy_fit_row(ctx, 1, tp, 1, zero1=True)))
    return [x for x in out if x[-1]["pick"] is not None]


_PICK_LABEL = {"nothing": "no remat", "off": "offload", "dm": "offload + DistMoE recomputes",
               "attn": "recompute attention", "full": "full remat"}


def _pick_label(g: dict) -> str:
    lab = _PICK_LABEL[g["pick"]]
    if g["pick"] in ("dm", "attn") and not g["offload"]:
        lab = lab.replace("offload + ", "")
    elif g["pick"] == "attn":
        lab = "offload + " + lab
    elif g["pick"] == "full" and g["offload"]:
        lab += " + block offload"
    if g["back"]:
        lab += f", +{g['back']:.0%} DistMoE buffer"
    return lab


def _ranked(ctx: str, transports: str = "titan", overlap_tp_cp: bool = False) -> list:
    """Every config of 3.5 that fits in memory, with its greedy remat / offload
    pick, ranked by step time. PP hop transports: TorchTitan's (chain for
    1F1B, cache for interleaving); transports="all" adds direct for both."""
    import kimi_k3_step_time as st

    m = st.StepModel(overlap_tp_cp=overlap_tp_cp)
    rows = []
    for fam, kind, P, v, cp, tp, mb, zero1, g in _rank_configs(ctx):
        trs = [None] if P == 1 else ["chain" if v == 1 else "cache"] + (["direct"] if transports == "all" else [])
        for tr in trs:
            r = m.step(st.Config(ctx, P, cp, tp, v, tr, rows=mb, zero1=zero1, async_tp=ASYNC_TP,
                                 compute_scale=_compute_scale(ctx, cp, tp, mb), **greedy_policy(g)))
            split = ", ".join(x for x in (f"CP {cp}" if cp > 1 else "", f"TP {tp}" if tp > 1 else "") if x)
            name = fam + (f" ({tr})" if tr == "direct" else "") + (f", {split}" if split else "")
            rows.append({"name": name, "P": P, "v": v, "transport": tr, "cp": cp, "tp": tp, "kind": kind,
                         "rows": mb, "pick": _pick_label(g), "mem": g["final"] * 2**30, "step": r["step"],
                         "split": r["split"], "detail": r["detail"], "M": r["M"]})
    return sorted(rows, key=lambda r: r["step"])


# Ranking chart: three categories, each a hue family with its own ring color;
# segments are (detail key, label, color, style). Within communication, color
# names the parallelism: solid = exposed time, hatched = overlap penalty.
_RANK_GROUPS = [
    ("Compute", "#184f95", [
        ("compute", "GEMMs + attention", "#2a78d6", "solid"),
        ("recompute", "Recompute (remat, DistMoE)", "#2a78d6", "hatch"),
        ("offload", "Offload slowdown", "#86b6ef", "hatch"),
        ("exposed_offload", "Offload copies, exposed", "#86b6ef", "cross"),
        ("memory", "Memory-bound kernels", "#86b6ef", "solid"),
        ("weight_prep", "Weight prep: FSDP copies + weight quantization", "#184f95", "solid"),
    ]),
    ("Communication", "#a33c12", [
        ("exposed_fsdp", "FSDP, exposed", "#eb6834", "solid"),
        ("penalty_fsdp", "FSDP, compute slowdown", "#eb6834", "hatch"),
        ("penalty_fsdp_comm", "FSDP, collective slowdown", "#eb6834", "cross"),
        ("exposed_tp", "TP, exposed", "#6250d6", "solid"),
        ("penalty_tpcp", "TP / CP, overlap slowdown", "#6250d6", "hatch"),
        ("exposed_cp", "CP, exposed", "#eda100", "solid"),
        ("exposed_ep", "EP: DistMoE's dispatch + combine over the links", "#e87ba4", "solid"),
    ]),
    ("Pipeline", "#006300", [
        ("bubble", "Bubble (fill and drain)", "#b5b3ab", "solid"),
        ("hops", "Hops, exposed", "#008300", "solid"),
        ("penalty_hop", "Hops, compute slowdown", "#008300", "hatch"),
        ("zero1", "ZeRO-1 gather + reduce-scatter", "#1baf7a", "solid"),
        ("pp_overhead", "Per-chunk overhead (launches, syncs)", "#1baf7a", "hatch"),
    ]),
    ("Optimizer", "#a3302f", [
        ("optimizer", "DistMuon step", "#e34948", "solid"),
    ]),
]
_RANK_SEGS = [seg for _, _, segs in _RANK_GROUPS for seg in segs]
_RANK_AXIS_S = 32


def _rank_fill(color: str, style: str) -> str:
    """CSS background of a segment: solid, or hatched at 45 degrees."""
    if style == "solid":
        return color
    if style == "cross":
        return (f"repeating-linear-gradient(45deg, {color} 0 1.5px, transparent 1.5px 5px), "
                f"repeating-linear-gradient(135deg, {color} 0 1.5px, {color}40 1.5px 5px)")
    return (f"repeating-linear-gradient(135deg, {color} 0 2.5px, {color}55 2.5px 5px)")


def _ranked_pb(ctx: str) -> list:
    """The fit tables' configs that fit (playbook_memory.json), with the
    playbook step model's breakdown, ranked by step time."""
    rows = []
    for r in _pb()["fits"]:
        if r["ctx"] != ctx or not r.get("fits"):
            continue
        pp, v, cp, tp = r["pp"], r["v"], r["cp"], r["tp"]
        fam = (f"FSDP + EP 64" if pp == 1 else
               f"PP {pp}, " + ("1F1B" if v == 1 else f"interleaved v = {v}") + f", EP {min(64, 512 // pp)}")
        split = ", ".join(x for x in (f"CP {cp}" if cp > 1 else "", f"TP {tp}" if tp > 1 else "") if x)
        name = fam + (f", {split}" if split else "") + (f", {r['rows']} sequences per microbatch"
                                                        if r["rows"] > 1 else "")
        tot = {w: sum(x for k, x in r["shares"].items() if k.endswith(":" + w)) for w in _SHARE_COLORS}
        s_ = sum(tot.values()) or 1.0
        pick = f"GPU {tot['gpu'] / s_:.0%} / host {tot['host'] / s_:.0%} / recompute {tot['recompute'] / s_:.0%}"
        rows.append({"name": name, "P": pp, "v": v, "transport": None if pp == 1 else ("chain" if v == 1 else "cache"),
                     "cp": cp, "tp": tp, "kind": "pp" if pp > 1 else "fsdp", "rows": r["rows"], "pick": pick,
                     "mem": max(r["peaks"]), "budget": r["budget"], "step": r["step"], "detail": r["detail"],
                     "M": r["M"]})
    return sorted(rows, key=lambda r: r["step"])


def ranking_chart(ctx: str = "8K", rows: list | None = None, axis_s: float = _RANK_AXIS_S) -> str:
    """Every config that fits, ranked by step time, with TorchTitan's hop
    transports (chain for 1F1B, cache for interleaving): one stacked bar per
    config (the step by part, ringed by category) and its memory against one
    GB300; each row names its greedy remat / offload pick (3.5)."""
    rows = _ranked(ctx, "titan") if rows is None else rows
    _RANK_AXIS_S = axis_s

    def chip(key, val, label):
        return f'<button class="rk-chip on" data-key="{key}" data-val="{val}" aria-pressed="true">{label}</button>'

    out = ['<div class="rk-filters">'
           '<span>Family</span>' + '<button class="rk-chip rk-all on" data-key="fam" data-val="*" aria-pressed="true">All</button>'
           + chip("fam", "1", "FSDP + EP 64")
           + (chip("fam", "z", "ZeRO-1 + EP 128") if any(r["kind"] == "zero1" for r in rows) else "")
           + chip("fam", "4", "PP 4") + chip("fam", "8", "PP 8") + chip("fam", "16", "PP 16")
           + '<span>Schedule</span>' + chip("v", "1", "1F1B") + chip("v", "2", "interleaved v = 2")
           + chip("v", "4", "interleaved v = 4") + "</div>"]
    sorts = [("step", "Step"), ("fsdp", "Exposed FSDP"), ("tpcp", "Exposed TP + CP"), ("bubble", "Bubble"),
             ("hops", "Hops"), ("mem", "Memory")]
    out.append('<div class="rk-filters rk-sorts"><span>Sort by</span>' + "".join(
        f'<button class="rk-sort{" on" if k == "step" else ""}" data-sort="{k}">{lab}</button>'
        for k, lab in sorts) + "</div>")
    leg = []
    for gname, ring, segs in _RANK_GROUPS:
        items = "".join(f'<span class="rk-leg-item"><span class="sw" style="background: {_rank_fill(c, st_)}"></span>'
                        f'{html.escape(lab)}</span>' for _, lab, c, st_ in segs)
        leg.append(f'<div class="rk-leg-group" style="border-color: {ring}"><b style="color: {ring}">{gname}</b>'
                   f'{items}</div>')
    out.append('<div class="rk-legend">' + "".join(leg) + "</div>")
    tick = 5 if _RANK_AXIS_S <= 40 else 10
    ticks = "".join(f'<span style="left: {100 * t / _RANK_AXIS_S:.2f}%">{t} s</span>'
                    for t in range(0, int(_RANK_AXIS_S) + 1, tick))
    out.append('<div class="rk-row rk-head"><span></span><span>Config</span><span class="rk-axis">' + ticks
               + '</span><span class="r">Step</span><span>'
               + ("Memory of the budget" if "budget" in rows[0] else "Memory of one GPU") + "</span></div>")
    out.append('<div class="rk-rows">')
    pct = lambda t: 100 * min(t, _RANK_AXIS_S) / _RANK_AXIS_S
    for i, r in enumerate(rows, 1):
        d, x, groups, tip = r["detail"], 0.0, [], []
        tip.append(f"<b>{i}. {html.escape(r['name'])}</b>")
        tip.append(f"Step {r['step']:.2f} s, memory {_dec(r['mem'])}, {r['M']} microbatches per step")
        tip.append(f"Remat / offload: {html.escape(r['pick'])}")
        for gname, ring, segs in _RANK_GROUPS:
            parts = [(lab, d.get(k, 0.0), c, st_) for k, lab, c, st_ in segs if d.get(k, 0.0) > 0]
            total = sum(v for _, v, _, _ in parts)
            if total <= 0:
                continue
            x0, x1 = x, x + total
            x = x1
            if x0 < _RANK_AXIS_S:
                # the inner strip keeps the group's full length, so a group cut
                # at the axis end keeps its segments' proportions
                inner = 100 * total / (min(x1, _RANK_AXIS_S) - x0)
                segs_html = "".join(f'<span style="width: {100 * v / total:.3f}%; background: {_rank_fill(c, st_)}">'
                                    f"</span>" for _, v, c, st_ in parts)
                groups.append(f'<span class="rk-grp" style="left: {pct(x0):.3f}%; width: {pct(x1) - pct(x0):.3f}%; '
                              f'--ring: {ring}"><span class="rk-inner" style="width: {inner:.2f}%">{segs_html}'
                              f"</span></span>")
            shown = [p for p in parts if p[1] >= 0.005]
            tip.append(f'<i style="color: {ring}">{gname}: {total:.2f} s</i>')
            tip += [f'<span class="sw" style="background: {_rank_fill(c, st_)}"></span>{html.escape(lab)}: {v:.2f} s'
                    for lab, v, c, st_ in shown]
        clipped = x > _RANK_AXIS_S
        fr = r["mem"] / r.get("budget", GPU_BYTES)
        out.append(
            f'<div class="rk-row" data-fam="{"z" if r["kind"] == "zero1" else r["P"]}" '
            f'data-v="{r["v"] if r["P"] > 1 else 0}" data-tr="{r["transport"] or "none"}" '
            f'data-step="{r["step"]:.3f}" data-mem="{r["mem"]:.0f}" '
            f'data-fsdp="{d["exposed_fsdp"]:.3f}" data-tpcp="{d["exposed_tp"] + d["exposed_cp"]:.3f}" '
            f'data-bubble="{d["bubble"]:.3f}" data-hops="{d["hops"] + d["penalty_hop"]:.3f}" '
            f'data-tip="{html.escape("<br>".join(tip))}" tabindex="0">'
            f'<span class="rk-n">{i}</span><span class="rk-name">{html.escape(r["name"])}'
            f'<span class="rk-pick">{html.escape(r["pick"])}</span></span>'
            f'<span class="rk-bar{" rk-clipped" if clipped else ""}" role="img" '
            f'aria-label="{html.escape(r["name"])}: {r["step"]:.1f} s">{"".join(groups)}</span>'
            f'<span class="r"><b>{r["step"]:.1f} s</b>{" &raquo;" if clipped else ""}</span>'
            f'<span class="rk-mem"><span class="rk-gauge"><span style="width: {100 * fr:.1f}%"></span></span>'
            f'{_dec(r["mem"])}</span></div>')
    out.append("</div>")
    # table view of the same data
    head = ["#", "Config", "Remat / offload", "Memory", "Step"] + [lab for _, lab, _, _ in _RANK_SEGS]
    tbl = ['<details class="rk-table"><summary>All configs as a table</summary><table class="dtable"><tr>'
           + "".join(f"<th>{html.escape(h)}</th>" for h in head) + "</tr>"]
    for i, r in enumerate(rows, 1):
        tbl.append(f"<tr><td>{i}</td><td>{html.escape(r['name'])}</td><td>{html.escape(r['pick'])}</td>"
                   f"<td>{_dec(r['mem'])}</td>"
                   f"<td><b>{r['step']:.1f}</b></td>"
                   + "".join(f"<td>{r['detail'].get(k, 0.0):.2f}</td>" if r["detail"].get(k, 0.0) >= 0.005 else "<td>-</td>"
                             for k, _, _, _ in _RANK_SEGS) + "</tr>")
    tbl.append("</table></details>")
    return '<div class="rk-chart">' + "".join(out) + "".join(tbl) + "</div>"


def overlap_tp_cp_table() -> str:
    """What-if: TP and CP collectives overlapped (with the NVLink overlap
    penalties) instead of exposed, for the configs at the top of each context."""
    rows = []
    for ctx in ("8K", "32K"):
        base = {r["name"]: (i, r) for i, r in enumerate(_ranked(ctx, "titan"), 1)}
        over = {r["name"]: (i, r) for i, r in enumerate(_ranked(ctx, "titan", overlap_tp_cp=True), 1)}
        # the top 3 either way, and every config that gains a second or more and
        # lands in the top 8 when overlapped
        names = ({n for n, (i, _) in base.items() if i <= 3} | {n for n, (i, _) in over.items() if i <= 3}
                 | {n for n in base if base[n][1]["step"] - over[n][1]["step"] >= 1.0 and over[n][0] <= 8})
        for n in sorted(names, key=lambda n: over[n][0]):
            rows.append((ctx, n, base[n], over[n]))
    head = ["Context", "Config", "Today (async TP, CP exposed)", "TP and CP fully overlapped"]
    out = ['<table class="dtable"><caption>Step time, and in brackets the rank among TorchTitan configs'
           '</caption><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    short = lambda n: n.replace(", EP 64", "").replace(", EP 32", "")
    for ctx, n, (ib, rb), (io, ro) in rows:
        out.append(f"<tr><td>{ctx}</td><td>{short(n)}</td><td>{rb['step']:.1f} s ({ib})</td>"
                   f"<td><b>{ro['step']:.1f} s</b> ({io})</td></tr>")
    out.append("</table>")
    return "\n".join(out)


def fsdp_postmortem_table() -> str:
    """FSDP 512 + EP 64 without PP: every split that fits, the step by part."""
    import kimi_k3_step_time as st

    m = st.StepModel()
    head = ["Config", "Microbatches per GPU", "Memory", "Compute + memory-bound", "Weight prep",
            "FSDP exposed", "FSDP penalties", "TP / CP exposed", "Optimizer", "Step"]
    out = ['<table class="dtable"><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    for ctx, splits in (("8K", [(1, 1), (2, 1), (4, 1), (1, 2), (1, 4)]), ("32K", [(4, 1), (1, 4)])):
        for cp, tp in splits:
            c = st.Config(ctx, 1, cp, tp)
            r = m.step(c)
            d = r["detail"]
            mem = fsdp_ep_parts(ctx, cp, tp)["total"]
            out.append(f"<tr><td>{ctx}, CP {cp}, TP {tp}</td><td>{c.M}</td><td>{_dec(mem)}</td>"
                       f"<td>{d['compute'] + d['memory']:.1f} s</td><td>{d['weight_prep']:.1f} s</td>"
                       f"<td>{d['exposed_fsdp']:.1f} s</td><td>{d['penalty_fsdp'] + d['penalty_fsdp_comm']:.1f} s</td>"
                       f"<td>{d['exposed_tp'] + d['exposed_cp']:.1f} s</td><td>{d['optimizer']:.1f} s</td>"
                       f"<td><b>{r['step']:.1f} s</b></td></tr>")
    out.append("</table>")
    return "\n".join(out)


def pp16_vs_pp8_table() -> str:
    """PP 16 against PP 8 at the same split, schedule and transport: the step
    and where the difference comes from."""
    import kimi_k3_step_time as st

    m = st.StepModel()
    cases = [("8K", 1, 2, 1, "direct"), ("8K", 1, 2, 2, "cache"), ("8K", 1, 2, 4, "cache"), ("32K", 1, 4, 2, "cache")]
    head = ["Config", "Memory: PP 8 / PP 16", "PP 8", "PP 16", "Compute", "Bubble", "Hops + their penalty", "Other"]
    out = ['<table class="dtable"><caption>The last four columns: PP 16 minus PP 8</caption><tr>'
           + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    for ctx, cp, tp, v, tr in cases:
        r8, r16 = (m.step(st.Config(ctx, P, cp, tp, v, tr)) for P in (8, 16))
        m8, m16 = (pp_parts(ctx, P, 1, cp, tp, v)["total"] for P in (8, 16))
        d8, d16 = r8["detail"], r16["detail"]
        comp = lambda d: d["compute"] + d["memory"] + d["weight_prep"] + d["recompute"] + d["offload"]
        hop = lambda d: d["hops"] + d["penalty_hop"]
        dc, db, dh = comp(d16) - comp(d8), d16["bubble"] - d8["bubble"], hop(d16) - hop(d8)
        other = r16["step"] - r8["step"] - dc - db - dh
        sched = "1F1B" if v == 1 else f"interleaved v = {v}"
        cell = lambda x: f"<td>{x:+.1f} s</td>"
        out.append(f"<tr><td>{ctx}, {sched} ({tr}), CP {cp}, TP {tp}</td><td>{_dec(m8)} / {_dec(m16)}</td>"
                   f"<td>{r8['step']:.1f} s</td><td>{r16['step']:.1f} s</td>{cell(dc)}{cell(db)}{cell(dh)}{cell(other)}</tr>")
    out.append("</table>")
    return "\n".join(out)


def _greedy_config(ctx: str, P: int, cp: int, tp: int, v: int = 1, transport: str | None = None):
    """The step model's Config of a 3.5 config, with its greedy pick (None if
    it does not fit)."""
    import kimi_k3_step_time as st

    g = greedy_fit_row(ctx, cp, tp, P, v)
    if g["pick"] is None:
        return None, g
    return st.Config(ctx, P, cp, tp, v, transport, async_tp=ASYNC_TP, compute_scale=_compute_scale(ctx, cp, tp),
                     **greedy_policy(g)), g


def no_blocks_table() -> str:
    """What-if: Kimi K3 without attention-residual blocks (every layer's output
    its own stack entry, block size 1 instead of 12). Only the hops change in
    the model: their bytes. At 8K, each config with its greedy pick: step and
    hop cost with blocks and without them, under TorchTitan's transports."""
    import kimi_k3_step_time as st

    names = ["PP 8, 1F1B, EP 64", "PP 8, interleaved v = 2, EP 64", "PP 8, interleaved v = 4, EP 64",
             "PP 16, 1F1B, EP 32", "PP 16, interleaved v = 2, EP 32"]
    runs = {}
    block = st.BLOCK
    try:
        for b in (block, 1):
            st.BLOCK = b
            runs[b] = {r["name"]: r for r in _ranked("8K", "titan")}
    finally:
        st.BLOCK = block
    hop = lambda r: r["detail"]["hops"] + r["detail"]["penalty_hop"]
    cell = lambda r: f'{r["step"]:.1f} s <span style="color: var(--muted)">(hops {hop(r):.1f})</span>'
    out = ['<table class="dtable">'
           '<tr><th>Config</th><th>With blocks</th><th>No blocks</th></tr>']
    for n in names:
        a, b_ = runs[block][n], runs[1][n]
        out.append(f"<tr><td>{html.escape(n)}</td><td>{cell(a)}</td><td>{cell(b_)}</td></tr>")
    out.append("</table>")
    return "".join(out)


def transport_compare_table() -> str:
    """Chain, cache and direct at the same PP config (each with its greedy
    pick): step, and in brackets what the hops add (their exposed time plus
    the compute penalty they cost)."""
    import kimi_k3_step_time as st

    m = st.StepModel()
    cases = [("8K", 8, 1, 1, 1), ("8K", 8, 1, 1, 2), ("8K", 8, 1, 1, 4), ("8K", 16, 1, 1, 1), ("8K", 16, 1, 1, 2),
             ("8K", 16, 1, 1, 4), ("32K", 8, 4, 1, 1), ("32K", 8, 4, 1, 4), ("32K", 16, 4, 1, 2)]
    head = ["Config", "chain", "cache", "direct"]
    out = ['<table class="dtable"><caption>Step time, and in brackets what the hops cost (exposed time plus '
           'their compute penalty); bold: the fastest transport</caption><tr>'
           + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    for ctx, P, cp, tp, v in cases:
        res = {}
        for tr in ("chain", "cache", "direct"):
            if v == 1 and tr == "cache":
                continue
            c, _ = _greedy_config(ctx, P, cp, tp, v, tr)
            if c is None:
                break
            r = m.step(c)
            res[tr] = (r["step"], r["detail"]["hops"] + r["detail"]["penalty_hop"])
        if not res:
            continue
        best = min(res, key=lambda k: res[k][0])
        sched = "1F1B" if v == 1 else f"interleaved v = {v}"
        split = f", CP {cp}" if cp > 1 else ""
        cells = ""
        for tr in ("chain", "cache", "direct"):
            if tr not in res:
                cells += "<td>-</td>"
                continue
            t, hp = res[tr]
            txt = f"{t:.1f} s ({hp:.1f} s)"
            cells += f"<td><b>{txt}</b></td>" if tr == best else f"<td>{txt}</td>"
        out.append(f"<tr><td>{ctx}, PP {P}, {sched}{split}</td>{cells}</tr>")
    out.append("</table>")
    return "\n".join(out)


def ranking_table(ctx: str = "8K") -> str:
    """The fastest split (CP, TP) of each family, schedule and transport that
    fits, ranked by step time, with the step split into its parts."""
    rows, seen = [], set()
    for r in _ranked(ctx, "titan"):
        key = (r["P"], r["v"], r["transport"])
        if key not in seen:
            seen.add(key); rows.append(r)
    head = ["Rank", "Config", "Memory", "Compute + memory-bound", "Exposed communication",
            "Overlap penalties", "Pipeline: bubble, hops, ZeRO-1", "Optimizer", "Step"]
    out = ['<table class="dtable"><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    for i, r in enumerate(rows, 1):
        sp = r["split"]
        pipe = f"{sp['pipeline']:.1f} s" if r["P"] > 1 else "-"
        out.append(f"<tr><td>{i}</td><td>{r['name']}</td><td>{_dec(r['mem'])}</td><td>{sp['compute']:.1f} s</td>"
                   f"<td>{sp['exposed']:.1f} s</td><td>{sp['penalty']:.1f} s</td><td>{pipe}</td>"
                   f"<td>{sp['optimizer']:.1f} s</td>"
                   f"<td><b>{r['step']:.1f} s</b></td></tr>")
    out.append("</table>")
    return "\n".join(out)


def held_split(ep: int, tp: int, layers: int) -> tuple[float, float]:
    """Unsharded fp32 gradients + compute weights a GPU holds for `layers`
    layers, split into (routed experts, dense) bytes."""
    d = _data()
    lay = {r["key"]: r["numel"] for r in d["layers"][0]["scope"]["stored"]}
    routed_n = lay["routed"]
    dense_n = sum(lay.values()) - routed_n
    q_blk = dense_quantized_params()
    routed = layers * (MXFP8_WEIGHT_BYTES + 4) * routed_n / ep
    dense = layers * (MXFP8_WEIGHT_BYTES * q_blk + 2 * (dense_n - q_blk) + 4 * dense_n) / tp
    return routed, dense


def tp_dense_table() -> str:
    """How much of what a GPU holds unsharded is dense (TP's target), from no
    parallelism to PP with ZeRO-1. TP rows are shaded against the row above."""
    rows = [
        ("No parallelism (one layer)", "1", 1, 1, 1),
        ("FSDP 512", "2, in flight", 1, 1, 2),
        ("FSDP 512 + EP 64", "2, in flight", 64, 1, 2),
        ("FSDP 512 + EP 64 + TP 2", "2, in flight", 64, 2, 2),
        ("PP 8, ZeRO-1 + EP 64", "12, all step", 64, 1, 12),
        ("PP 8, ZeRO-1 + EP 64 + TP 2", "12, all step", 64, 2, 12),
    ]
    green = ' style="background: rgba(0, 131, 0, 0.12)"'
    head = ["Config", "Layers held unsharded", "Routed experts", "Dense", "Total"]
    out = ['<table class="dtable"><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    for name, held, ep, tp, layers in rows:
        r, dn = held_split(ep, tp, layers)
        pr, pd = round(100 * r / (r + dn)), round(100 * dn / (r + dn))
        pct = (lambda v: f"<b>({v}%)</b>") if ep > 1 else (lambda v: f"({v}%)")
        sh = green if tp > 1 else ""
        out.append(f"<tr><td>{name}</td><td>{held}</td><td>{_dec(r)} {pct(pr)}</td>"
                   f"<td{sh}>{_dec(dn)} {pct(pd)}</td><td{sh}>{_dec(r + dn)}</td></tr>")
    out.append("</table>")
    return "\n".join(out)


def pp_table(ctx: str = "8K", degrees=(8, 16)) -> str:
    """PP 8 / 16 under ZeRO-1 (FSDP's default with PP), with each sequence
    split by CP or TP. Cells are shaded against the same PP degree without a
    split; the total is green if it fits in one GPU, red if not."""
    splits = [(1, 1), (2, 1), (1, 2), (4, 1), (1, 4)]
    head = [f"PP {degrees[0]}, ZeRO-1 (FSDP {512 // degrees[0]}, EP {512 // degrees[0]})" if len(degrees) == 1 else "PP, ZeRO-1", "Activations",
            "Persistent state", "Working set", "Total", "x GPU"]
    green, red = ' style="background: rgba(0, 131, 0, 0.12)"', ' style="background: rgba(227, 73, 72, 0.15)"'
    out = ['<table class="dtable"><tr>' + "".join(f"<th>{h}</th>" for h in head) + "</tr>"]
    for P in degrees:
        base = pp_parts(ctx, P, 1)
        for cp, tp in splits:
            r = pp_parts(ctx, P, 1, cp, tp)
            sh = lambda k: ("" if abs(r[k] - base[k]) <= 1e-3 * max(r[k], 1) else green if r[k] < base[k] else red)
            name = f"PP {P}, CP {cp}, TP {tp}"
            fits = r["total"] <= GPU_BYTES
            out.append(f'<tr><td>{name}<span class="sub">{r["microbatches"]:g} microbatches per pipeline</span></td>'
                       f'<td{sh("acts")}>{_dec(r["acts"])}<span class="sub">incl. {_dec(r["meta"])} DistMoE indices</span></td>'
                       f'<td{sh("mo")}>{_dec(r["mo"])}<span class="sub">master + optimizer, 1/{r["gpus"]} of the stage</span></td>'
                       f'<td{sh("working")}>{_dec(r["working"])}<span class="sub">the stage, unsharded: weights + gradients</span></td>'
                       f'<td{green if fits else red}><b>{_dec(r["total"])}</b><span class="sub">{"fits" if fits else "over one GPU"}</span></td>'
                       f'<td>{r["total"] / GPU_BYTES:.2f}</td></tr>')
    out.append("</table>")
    return "".join(out)


def pp_schedule_acts_table() -> str:
    """Activations only, on the first PP rank (which holds the most): the stash of
    the layer-microbatches in flight under 1F1B and Interleaved 1F1B (v = 2, 4),
    next to no PP (one microbatch, all 93 layers). One setting: recompute
    attention at 8K (32K with CP 4 holds the same tokens per GPU, so the same)."""
    seq = _fsdp_stash("8K", "sel")
    scheds = [("1F1B", 1), ("Interleaved, v = 2", 2), ("Interleaved, v = 4", 4)]
    out = ['<table class="dtable"><tr><th>Schedule</th>' + "".join(f"<th>PP {P}</th>" for P in (4, 8, 16))
           + "</tr>", f'<tr style="color: var(--muted);"><td>No PP</td><td colspan="3" style="text-align: center;">'
           f"{_dec(seq)} (one microbatch)</td></tr>"]
    for lab, v in scheds:
        cells = "".join(f'<td>{_dec(_pp_inflight_share(P, v) * seq)}<span class="sub">'
                        f'{_pp_inflight_share(P, v):.2f}x no PP</span></td>' for P in (4, 8, 16))
        out.append(f"<tr><td>{lab}</td>{cells}</tr>")
    out.append("</table>")
    return "".join(out)


FIT_SPLITS = [(1, 1), (2, 1), (1, 2), (4, 1), (1, 4)]


def fit_map(ctx: str = "8K") -> str:
    """Every config of this section: FSDP + EP 64 and PP 8 / 16 (ZeRO-1), each
    with no split, CP 2 / 4 or TP 2 / 4. Green: fits in one GPU; red: does not."""
    green, red = ' style="background: rgba(0, 131, 0, 0.12)"', ' style="background: rgba(227, 73, 72, 0.15)"'
    name = lambda cp, tp: f"CP {cp}, TP {tp}"
    families = [("FSDP 512, EP 64", lambda cp, tp: fsdp_ep_parts(ctx, cp, tp))]
    for P in (8, 16):
        for v in (1, 2, 4):
            sched = "1F1B" if v == 1 else f"interleaved, v = {v}"
            families.append((
                f"PP {P}, {sched}<span class='sub'>ZeRO-1, FSDP {512 // P}, EP {512 // P} per stage</span>",
                lambda cp, tp, P=P, v=v: pp_parts(ctx, P, 1, cp, tp, v),
            ))
    out = ['<table class="dtable"><tr><th>Per GPU</th>' + "".join(f"<th>{name(*sp)}</th>" for sp in FIT_SPLITS) + "</tr>"]
    for label, fn in families:
        cells = []
        for cp, tp in FIT_SPLITS:
            total = fn(cp, tp)["total"]
            cells.append(f'<td{green if total <= GPU_BYTES else red}>{_dec(total)}</td>')
        out.append(f"<tr><td>{label}</td>{''.join(cells)}</tr>")
    out.append("</table>")
    return "".join(out)


def fit_count(ctx: str) -> tuple[int, int]:
    n = fits = 0
    for cp, tp in FIT_SPLITS:
        for r in [fsdp_ep_parts(ctx, cp, tp)] + [
            pp_parts(ctx, P, 1, cp, tp, v) for P in (8, 16) for v in (1, 2, 4)
        ]:
            n += 1
            fits += r["total"] <= GPU_BYTES
    return fits, n


# ---------------------------------------------------------------------------
# Sections 2 and 3 from the training playbook's memory model (one model for the
# post and the playbook). playbook_memory.json is written by the playbook's
# examples/kimi_k3/blog_export.py.

def _pb() -> dict:
    return _json.loads((_Path(__file__).resolve().parent / "playbook_memory.json").read_text())


def _log_axis_ticks(lo: float, hi: float) -> list[float]:
    ticks, e = [], 10 ** _math.floor(_math.log10(lo))
    while e <= hi * 1.001:
        for m in (1, 2, 5):
            if lo * 0.999 <= m * e <= hi * 1.001:
                ticks.append(m * e)
        e *= 10
    return ticks


def remat_offload_frontier_pb(ctx: str = "8K") -> str:
    """The per-layer greedy's path for FSDP + EP 64 (no CP): memory for
    activations (the worst moment of the step) against the seconds per update
    that recompute and exposed offload add, from no remat to under the budget.
    Blue: remat and offload; grey: remat only (no host memory); black dot: full
    remat. Log memory axis."""
    f = _pb()["frontier"][ctx]
    fixed, budget = f["fixed"], f["budget"] - f["fixed"]
    paths = [("Remat + offload (greedy)", "#2a78d6", f["greedy"]),
             ("Remat only", "#898781", f["remat_only"])]
    full = (f["full_remat"][0] - fixed, f["full_remat"][2])
    pts = [(a - fixed, s) for _, _, pts in paths for a, _, s in pts] + [full]
    lo = min(min(p[0] for p in pts), budget) * 0.8
    hi = max(p[0] for p in pts) * 1.15
    y1 = max(p[1] for p in pts) * 1.15
    w, h, l, r, t, b = 760, 400, 70, 30, 30, 116
    X = lambda v: l + (w - l - r) * (_math.log10(max(v, lo)) - _math.log10(lo)) / (_math.log10(hi) - _math.log10(lo))
    Y = lambda v: h - b - (h - t - b) * v / y1
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="per-layer greedy paths from no remat '
           f'to under the activation budget at {ctx}, FSDP + EP 64">']
    for k in _log_axis_ticks(lo, hi):
        out.append(f'<line x1="{X(k):.1f}" x2="{X(k):.1f}" y1="{t}" y2="{h - b}" stroke="{GRID}"/>')
        out.append(_text(X(k), h - b + 18, _dec(k).replace(".0 ", " "), 11, MUTED, "middle"))
    ystep = 0.5 if y1 <= 4 else 1.0 if y1 <= 8 else 2.0
    yv = 0.0
    while yv <= y1 + 1e-9:
        out.append(f'<line x1="{l}" x2="{w - r}" y1="{Y(yv):.1f}" y2="{Y(yv):.1f}" stroke="{GRID}"/>')
        out.append(_text(l - 8, Y(yv) + 4, f"{yv:.1f} s", 11, MUTED, "end"))
        yv += ystep
    out.append(_text(l + (w - l - r) / 2, h - b + 38, "memory for activations per GPU at the step's worst moment "
                     "(log scale)", 11, MUTED, "middle"))
    out.append(_text(l - 8, t - 12, "time added per update (recompute + exposed offload)", 11, MUTED, "start"))
    gx = X(budget)
    out.append(f'<line x1="{gx:.1f}" x2="{gx:.1f}" y1="{t}" y2="{h - b}" stroke="{INK}" stroke-width="1.5" '
               'stroke-dasharray="4 3"/>')
    out.append(_text(gx + 4, t + 12, f"budget: {_dec(budget)}", 11, INK))
    halo = lambda txt: txt.replace("<text ", '<text stroke="#f9f9f7" stroke-width="4" paint-order="stroke" ', 1)
    for name, c, path in paths:
        xy = [(a - fixed, s) for a, _, s in path]
        out.append(f'<polyline fill="none" stroke="{c}" stroke-width="2.2" points="'
                   + " ".join(f"{X(a):.1f},{Y(s):.1f}" for a, s in xy) + '"/>')
        a, s = xy[-1]
        ok = a <= budget * 1.001
        out.append(f'<g><title>{html.escape(name)}: {s:.2f} s added, {_dec(a)} for activations, '
                   f'{_dec(path[-1][1])} on host</title><circle cx="{X(a):.1f}" cy="{Y(s):.1f}" r="6" fill="{c}"/></g>')
    a0 = paths[0][2][0][0] - fixed
    out.append(f'<g><title>No remat: {_dec(a0)} for activations</title><circle cx="{X(a0):.1f}" cy="{Y(0):.1f}" '
               f'r="6" fill="{INK}"/></g>')
    out.append(halo(_text(X(a0) - 8, Y(0) - 10, "no remat", 12, INK, "end", weight=600)))
    fa, fs = full
    out.append(f'<g><title>Full remat: {fs:.2f} s added, {_dec(fa)} for activations</title>'
               f'<rect x="{X(fa) - 6:.1f}" y="{Y(fs) - 6:.1f}" width="12" height="12" fill="{INK}"/></g>')
    def verdict(a, s, host=None):
        if a > budget * 1.001:
            return f"stops at {_dec(a)} of activations: does not fit"
        return f"{s:.2f} s added" + (f", {_dec(host)} on host" if host and host > 1e8 else "")

    ly = h - b + 60
    for i, (name, c, path) in enumerate(paths):
        a, hst, s = path[-1]
        out.append(f'<line x1="{l}" x2="{l + 18}" y1="{ly - 4 + 16 * i}" y2="{ly - 4 + 16 * i}" stroke="{c}" '
                   f'stroke-width="3"/>')
        out.append(_text(l + 24, ly + 16 * i, f"{name}: {verdict(a - fixed, s, hst)}", 11, INK2))
    out.append(f'<rect x="{l + 4}" y="{ly + 32 - 9}" width="10" height="10" fill="{INK}"/>')
    out.append(_text(l + 24, ly + 32, f"Full remat: {verdict(fa, fs)}", 11, INK2))
    out.append(_text(l, ly + 50, f"Fixed part (weights, working set, DistMoE buffers): {_dec(fixed)}; "
                     f"{f['microbatches']} microbatches per update.", 11, MUTED))
    out.append("</svg>")
    return "".join(out)


def _nice_step(span: float, n: int = 5) -> float:
    raw = span / n
    e = 10 ** _math.floor(_math.log10(raw))
    return next(m * e for m in (1, 2, 2.5, 5, 10) if m * e >= raw)


def buyback_pb() -> str:
    """The greedy's every move on one rank (playbook memory model): 8K PP 16
    v = 2, third rank, remat only. x: memory for activations at the rank's
    worst moment, y: seconds added per update. Grey: freeing moves from no
    remat until the rank fits (the last one overshoots the budget); orange:
    buy-back moves, undoing earlier moves while the rank still fits. Each
    point carries its move number; the key below the chart says what each
    move did (layer, region, where it went) and its memory and time change."""
    e = _pb()["buyback"]
    mv, f, budget = e["moves"], e["first_fit"], e["act_budget"]
    xs, ys = [m[0] for m in mv], [m[2] for m in mv]
    W, H, l, r, t, b = 760, 400, 64, 24, 34, 58
    grey, orange = "#898781", "#eb6834"
    xlo, xhi = 100e9, _math.ceil(max(xs) / 50e9) * 50e9 + 10e9
    ylo, yhi = 0.0, _math.ceil(max(ys) / 0.5) * 0.5
    X = lambda v: l + (W - l - r) * (v - xlo) / (xhi - xlo)
    Y = lambda v: H - b - (H - t - b) * (v - ylo) / (yhi - ylo)
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="the greedy\'s moves on one pipeline '
           'rank at 8K: freeing moves until the rank fits, the last overshoots the budget, buy-back undoes two">']
    v = xlo
    while v <= xhi + 1:
        out.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{t}" y2="{H - b}" stroke="{GRID}"/>')
        out.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{H - b}" y2="{H - b + 4}" stroke="{INK2}"/>')
        out.append(_text(X(v), H - b + 17, _dec(v), 11, MUTED, "middle"))
        v += 50e9
    v = ylo
    while v <= yhi + 1e-9:
        out.append(f'<line x1="{l}" x2="{W - r}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID}"/>')
        out.append(f'<line x1="{l - 4}" x2="{l}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{INK2}"/>')
        out.append(_text(l - 8, Y(v) + 4, f"{v:.1f} s", 11, MUTED, "end"))
        v += 0.5
    out.append(f'<line x1="{l}" x2="{W - r}" y1="{H - b}" y2="{H - b}" stroke="{INK2}"/>')
    out.append(f'<line x1="{l}" x2="{l}" y1="{t}" y2="{H - b}" stroke="{INK2}"/>')
    out.append(_text(l + (W - l - r) / 2, H - b + 38,
                     "memory for activations on this rank at its worst moment", 12, INK2, "middle"))
    out.append(_text(l, t - 14, "time added per update (recompute)", 12, INK2, "start"))
    gx = X(budget)
    out.append(f'<line x1="{gx:.1f}" x2="{gx:.1f}" y1="{t}" y2="{H - b}" stroke="{INK}" stroke-width="1.5" '
               'stroke-dasharray="4 3"/>')
    out.append(_text(gx + 6, t + 12, f"budget: {_dec(budget)}", 11, INK))
    pts = [(X(a), Y(s_)) for a, s_ in zip(xs, ys)]
    poly = lambda seg, col, w: (f'<polyline fill="none" stroke="{col}" stroke-width="{w}" points="'
                                + " ".join(f"{px:.1f},{py:.1f}" for px, py in seg) + '"/>')
    # the moves around the budget, zoomed in the empty top right
    z0 = next(i for i, x in enumerate(xs) if x < budget + 40e9)
    zx = (min(xs[z0:]) - 8e9, max(xs[z0:]) + 8e9)
    zy = (min(ys[z0:]) - 0.08, max(ys[z0:]) + 0.1)
    out.append(f'<rect x="{X(zx[0]):.1f}" y="{Y(zy[1]):.1f}" width="{X(zx[1]) - X(zx[0]):.1f}" '
               f'height="{Y(zy[0]) - Y(zy[1]):.1f}" fill="none" stroke="{MUTED}" stroke-dasharray="2 2"/>')
    out.append(poly(pts[:f + 1], grey, 2))
    out.append(poly(pts[f:], orange, 2.6))
    for i, (px, py) in enumerate(pts):
        out.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{4 if i > f else 3}" fill="{orange if i > f else grey}"/>')
        if i == 0:
            out.append(_text(px - 6, py - 10, "no remat", 11, MUTED, "end"))
        elif i < z0:
            out.append(_text(px + 6, py - 7, str(i), 12, INK))
    ix0, ix1, iy0, iy1 = 420, W - r - 6, t + 6, t + 186
    XI = lambda v: ix0 + 30 + (ix1 - ix0 - 40) * (v - zx[0]) / (zx[1] - zx[0])
    YI = lambda v: iy1 - 22 - (iy1 - iy0 - 34) * (v - zy[0]) / (zy[1] - zy[0])
    out.append(f'<rect x="{ix0}" y="{iy0}" width="{ix1 - ix0}" height="{iy1 - iy0}" fill="#fff" '
               f'stroke="{MUTED}" stroke-dasharray="2 2"/>')
    out.append(f'<line x1="{X(zx[1]):.1f}" y1="{Y(zy[1]):.1f}" x2="{ix0}" y2="{iy0 + 40}" stroke="{MUTED}" '
               'stroke-dasharray="2 2"/>')
    out.append(_text(ix1 - 8, iy0 + 15, "zoomed in", 11, MUTED, "end"))
    for v in (zx[0] + (zx[1] - zx[0]) * q for q in (0.15, 0.5, 0.85)):
        out.append(_text(XI(v), iy1 - 7, _dec(v), 10, MUTED, "middle"))
    bx = XI(budget)
    out.append(f'<line x1="{bx:.1f}" x2="{bx:.1f}" y1="{iy0 + 20}" y2="{iy1 - 18}" stroke="{INK}" '
               'stroke-width="1.5" stroke-dasharray="4 3"/>')
    zp = [(XI(x), YI(y)) for x, y in zip(xs, ys)]
    out.append(poly(zp[z0:f + 1], grey, 2))
    out.append(poly(zp[f:], orange, 2.6))
    for i in range(z0, len(zp)):
        px, py = zp[i]
        out.append(f'<g><title>move {i}: {_dec(xs[i])} for activations, {ys[i]:.2f} s added</title>'
                   f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{5 if i > f else 3.5}" '
                   f'fill="{orange if i > f else grey}"/></g>')
        # freeing moves numbered above-right of the line, buy-back below-left (they retrace it)
        if i <= f:
            out.append(_text(px + 7, py - 7, f"{i}: overshoots by {_dec(budget - xs[f])}" if i == f else str(i),
                             12, INK))
        else:
            out.append(_text(px - 8, py + 17, str(i), 12, orange, "end", weight=600))
    out.append(_text(bx + 5, iy1 - 24, "budget", 10, INK))
    out.append("</svg>")
    region = {"core": "core attention", "proj": "attention projections", "ffn": "feed-forward linears",
              "moe": "DistMoE inputs"}
    where = {"recompute": "recompute", "host": "offload", "gpu": "back on the GPU"}
    key = ['<table class="bb-key"><tr><th>Move</th><th>Layer</th><th>Region</th><th>Goes to</th>'
           '<th>Memory change</th><th>Time change</th>'
           f'<th>Activations after<span class="sub">vs the {_dec(budget)} budget</span></th>'
           '<th>Total time</th></tr>',
           f'<tr><td>0</td><td colspan="5">no remat (DistMoE recomputing)</td>'
           + "".join(f'<td style="text-align: right;">{x}</td>'
                     for x in (f"{_dec(xs[0])} (+{_dec(xs[0] - budget)[:-3]})", "0.00 s")) + "</tr>"]
    for i in range(1, len(mv)):
        lay, reg, _, to = mv[i][3]
        kind = "MLA" if lay in MLA_LAYERS else "KDA"
        dm, dt = xs[i] - xs[i - 1], ys[i] - ys[i - 1]
        col = f' style="color: {orange}; font-weight: 600;"' if i > f else ""
        key.append(f"<tr{col}><td>{i}</td><td>{lay} ({kind})</td><td>{region[reg]}</td><td>{where[to]}</td>"
                   f'<td>{"+" if dm > 0 else "&minus;"}{_dec(abs(dm))}</td>'
                   f'<td>{"+" if dt > 0 else "&minus;"}{abs(dt):.2f} s</td>'
                   f'<td>{_dec(xs[i])} ({"+" if xs[i] > budget else "&minus;"}{_dec(abs(xs[i] - budget))[:-3]})</td>'
                   f"<td>{ys[i]:.2f} s</td></tr>")
    key.append("</table>")
    foot = (f'<div class="bb-foot"><span style="color: {grey};">&#9679;</span> freeing moves, until the rank fits '
            f'&nbsp; <span style="color: {orange};">&#9679;</span> buy-back moves: {ys[f]:.2f} s to {ys[-1]:.2f} s '
            f"({(ys[f] - ys[-1]) / ys[f]:.0%} less), {_dec(budget - xs[-1])} under the budget</div>")
    return "".join(out) + "".join(key) + foot


_SHARE_COLORS = {"gpu": "#1baf7a", "host": "#2a78d6", "recompute": "#eb6834"}


def _share_bar(shares: dict) -> str:
    tot = {w: sum(v for k, v in shares.items() if k.endswith(":" + w)) for w in _SHARE_COLORS}
    s = sum(tot.values()) or 1.0
    segs = "".join(f'<span style="display: inline-block; height: 9px; width: {60 * tot[w] / s:.1f}px; '
                   f'background: {c};"></span>' for w, c in _SHARE_COLORS.items() if tot[w])
    txt = " / ".join(f"{tot[w] / s:.0%}" for w in _SHARE_COLORS)
    return f'<span style="white-space: nowrap;">{segs}</span><span class="sub">{txt}</span>'


def fit_configs_pb(kind: str, ctx: str) -> str:
    """The greedy's pick per layout (playbook memory model): the worst PP rank's
    PyTorch-managed peak against its budget, host memory per GPU, the split of
    the activation regions between kept on GPU / offloaded / recomputed, the
    seconds per update that adds (recompute + exposed copies)."""
    d = _pb()
    rows = [r for r in d["fits"] if r["ctx"] == ctx and r["kind"] == kind and "error" not in r]
    green, red = "background: rgba(0, 131, 0, 0.12);", "background: rgba(227, 73, 72, 0.12);"
    head = ["Config", "Microbatches", "Activations: GPU / host / recompute", "Peak (worst rank)",
            "Host per GPU", "Added per update"]
    out = ['<table class="dtable fit-compact"><tr>' + "".join(f"<th>{x}</th>" for x in head) + "</tr>"]
    last = None
    for r in rows:
        pp, v, cp, tp, rows_ = r["pp"], r["v"], r["cp"], r["tp"], r["rows"]
        if kind == "pp" and pp != last:
            out.append(f'<tr><td colspan="{len(head)}" style="font-weight: 600; '
                       f'background: var(--code-bg, rgba(0, 0, 0, 0.04));">PP {pp}</td></tr>')
            last = pp
        label = " x ".join(x for x in (f"CP {cp}" if cp > 1 else "", f"TP {tp}" if tp > 1 else "") if x) or "no split"
        if v > 1:
            label += f", v = {v}"
        if rows_ > 1:
            label += f", {rows_} sequences per microbatch"
        ep = min(64, 512 // pp)
        dp = 512 // (pp * cp * tp)
        mesh = " &middot; ".join([f"DP {dp}"] + ([f"CP {cp}"] if cp > 1 else []) + ([f"TP {tp}"] if tp > 1 else [])
                                 + [("FSDP " if pp == 1 else "ZeRO-1 over ") + f"{dp * cp}", f"EP {ep}"])
        peak = max(r["peaks"])
        rank = (f"rank {r['worst_rank']} of {pp}, " if pp > 1 else "") + f"budget {_dec(r['budget'])}"
        cell_peak = (f'<td style="{green if r["fits"] else red}">{_dec(peak)}'
                     f'<span class="sub">{rank}</span></td>')
        host = max(r["hosts"])
        tip = html.escape(r["policy"].replace("; ", "\n"))
        out.append(f'<tr title="{tip}"><td>{label}<span class="sub">{mesh}</span></td>'
                   f'<td>{r["microbatches"]}</td><td>{_share_bar(r["shares"])}</td>{cell_peak}'
                   f'<td>{_dec(host) if host > 1e8 else "-"}</td><td>{r["added"]:.1f} s</td></tr>')
    out.append("</table>")
    return "".join(out)


def pp_inflight_table() -> str:
    """Share of one microbatch's stash (all 93 layers, equal bytes per layer)
    that each PP rank holds at its peak, from PyTorch's own Interleaved 1F1B
    order and TorchTitan's default layer split, at 8K (16.78M tokens)."""
    d = _pb()["pp_inflight"]
    by = {(r["pp"], r["v"]): r for r in d}
    out = ['<table class="dtable"><tr><th>Schedule</th>' + "".join(f"<th>PP {P}</th>" for P in (4, 8, 16))
           + "</tr>"]
    for v, lab in ((1, "1F1B"), (2, "Interleaved, v = 2"), (4, "Interleaved, v = 4")):
        cells = ""
        for P in (4, 8, 16):
            r = by.get((P, v))
            if r is None:
                cells += '<td style="color: var(--muted);">-<span class="sub">chunks without layers</span></td>'
                continue
            sh = r["share"]
            k = max(range(P), key=lambda i: sh[i])
            cells += (f"<td>{sh[k]:.2f}x<span class=\"sub\">rank {k} (rank 0: {sh[0]:.2f}x, "
                      f"last: {sh[-1]:.2f}x)</span></td>")
        out.append(f"<tr><td>{lab}</td>{cells}</tr>")
    out.append("</table>")
    return "".join(out)


def no_blocks_pb() -> str:
    """What-if: Kimi K3 without attention-residual blocks (block size 1 instead
    of 12), at 8K with each config's greedy pick: step and what the hops cost
    (exposed time plus their compute penalty), from the playbook step model."""
    out = ['<table class="dtable"><tr><th>Config, 8K</th><th>With blocks</th><th>No blocks</th></tr>']
    for r in _pb()["no_blocks"]:
        name = f"PP {r['pp']}, " + ("1F1B" if r["v"] == 1 else f"interleaved v = {r['v']}") + \
            f", EP {min(64, 512 // r['pp'])}"
        cell = lambda st_, h: f'{st_:.1f} s <span style="color: var(--muted)">(hops {h:.1f})</span>'
        out.append(f"<tr><td>{name}</td><td>{cell(r['step'], r['hops'])}</td>"
                   f"<td>{cell(r['step_no_blocks'], r['hops_no_blocks'])}</td></tr>")
    out.append("</table>")
    return "".join(out)


def tp_cp_1m_table() -> str:
    """1M context, 33.55M tokens per update (32 sequences), PP 1: each TP x CP
    split with its greedy pick (playbook memory and step models), and why the
    ones that cannot run cannot."""
    rows = _json.loads((_Path(__file__).resolve().parent / "playbook_tp_cp_1m.json").read_text())
    green, red = "background: rgba(0, 131, 0, 0.12);", "background: rgba(227, 73, 72, 0.12);"
    out = ['<table class="dtable fit-compact"><tr><th>1M, PP 1</th><th>Tokens per GPU</th>'
           '<th>Peak (budget)</th><th>Model tok/s/GPU</th><th>Why not</th></tr>']
    for r in rows:
        why = "; ".join(r.get("blockers") or [])
        ok = r["fits"] and not why
        if ok and r["tp"] >= 4:
            why = "runs, but KDA's beta stays bf16 (MXFP8 blocks don't divide it) and DistMuon needs TP; the model prices neither"
        peak = f'{_dec(r["peak"])}<span class="sub">budget {_dec(r["budget"])}</span>' if r.get("peak") else "-"
        tok = f"{r['tok_s_gpu']:,.0f}" if r.get("tok_s_gpu") and ok else "-"
        why = "" if why == "-" else why
        if not r["fits"] and not why:
            why = "does not fit"
        out.append(f'<tr><td>{html.escape(r["label"])}</td><td>{r["local_tokens"] / 1024:,.0f}K</td>'
                   f'<td style="{green if ok else red}">{peak}</td><td>{tok}</td>'
                   f'<td style="white-space: normal;">{html.escape(why) or "-"}</td></tr>')
    out.append("</table>")
    return "".join(out)


def by_context(fn, long: str = "32K"):
    """One SVG per context; the page's context toggle shows one at a time. The
    toggle's long-context button shows ``long``: 64K for the figures already
    moved to the playbook model (sections 2 and 3), 32K for the rest until
    they move too (marked on the figure)."""
    def render() -> str:
        note = ("" if long == LONG_CONTEXT else
                f'<p class="sub" style="color: #b0452a;">Shown at {long}: this figure has not moved to '
                f'{LONG_CONTEXT} yet.</p>')
        return (f'<div class="ctx-fig" data-ctx="8K">{fn("8K")}</div>'
                f'<div class="ctx-fig" data-ctx="long" hidden>{note}{fn(long)}</div>')
    return render


LONG_CONTEXT = "64K"


FIGURES.update({"memory-weights": memory_weights_bf16, "memory-by-kind": by_context(memory_by_kind, "64K"),
                "activations-distmoe": by_context(activations_distmoe, "64K"),
                "greedy-buyback": buyback_pb,
                "remat-offload-frontier": by_context(remat_offload_frontier_pb, "64K"),
                "memory-remat": by_context(memory_remat), "memory-summary": by_context(memory_summary),
                "memory-distmoe": by_context(memory_distmoe),
                "sharding-steps": by_context(sharding_steps), "zero-table": zero_table, "zero-stepper": zero_stepper,
                "zero-ep-table": lambda: zero_table("8K", ep=True),
                "working-set-flip": working_set_flip,
                "ep-tp-table": ep_tp_table,
                "pp-weight-table": pp_weight_table,
                "pp-rank-explorer": pp_rank_explorer,
                "pp-schedule-explorer": pp_schedule_explorer,
                "pp-greedy-explorer": pp_greedy_explorer,
                "fsdp-context-bars": fsdp_context_bars,
                "fit-configs": by_context(lambda c: fit_configs_pb("fsdp", c), "64K"),
                "fit-configs-pp": by_context(lambda c: fit_configs_pb("pp", c), "64K"),
                "fit-configs-interleaved": by_context(lambda c: fit_configs_table("interleaved", c)),
                "fit-configs-zero1": by_context(lambda c: fit_configs_table("zero1", c)),
                "pp-schedule-acts": pp_inflight_table,
                "cp-table": by_context(cp_table), "tp-table": by_context(tp_table),
                "split-steps": by_context(split_steps), "pp-table": by_context(pp_table),
                "pp8-table": by_context(lambda c: pp_table(c, (8,))),
                "pp16-table": by_context(lambda c: pp_table(c, (16,))),
        "tp-dense-table": tp_dense_table,
        "roofline-table": by_context(roofline_table),
        "dense-shapes": by_context(dense_shapes_table),
        "expert-shapes": by_context(expert_shapes_table),
        "mla-shapes": by_context(mla_table),
        "ideal-gap-table": by_context(ideal_gap_table),
        "compute-eff-table": by_context(compute_eff_table),
        "rows-per-expert-chart": rows_per_expert_chart,
        "dense-m-chart": dense_m_chart,
        "nonmatmul-table": nonmatmul_table,
        "overlap-table": overlap_table,
        "sweep-table": sweep_table,
        "one-way-table": one_way_table,
        "ib-bw-table": ib_bw_table,
        "xhost-overlap-table": xhost_overlap_table,
        "ranking-table": by_context(ranking_table),
        "ranking-chart": by_context(lambda c: ranking_chart(c, _ranked_pb(c), 60), "64K"),
        "tp-cp-1m": tp_cp_1m_table,
        "fsdp-postmortem-table": fsdp_postmortem_table,
        "pp16-vs-pp8-table": pp16_vs_pp8_table,
        "transport-compare-table": transport_compare_table,
        "overlap-formulas": overlap_formulas,
        "overlap-formulas-ib": lambda: overlap_formulas(1.3, 1.7),
        "hop-formulas": hop_formulas,
        "transport-diagram": transport_diagram,
        "overlap-tp-cp-table": overlap_tp_cp_table,
        "transport-diagram-titan": lambda: transport_diagram(("chain", "cache")),
        "transport-matrix": transport_matrix,
        "bubble-formulas": bubble_formulas,
        "pp-hop-timeline": pp_hop_timeline,
        "pp-hop-timeline-interleaved": lambda: pp_hop_timeline(2),
        "ib-rule-formula": ib_rule_formula,
        "fsdp-ib-formula": fsdp_ib_formula,
        "fsdp-ib-table": fsdp_ib_table,
        "ib-rule-table": ib_rule_table,
        "gb200-ib-table": gb200_ib_table,
        "expert-ib-table": expert_ib_table,
        "pp-ib-table": pp_ib_table,
        "overlap-examples": overlap_examples,
        "compute-table-fsdp": by_context(lambda c: compute_table(c, 1)),
        "compute-table-pp8": by_context(lambda c: compute_table(c, 8)),
        "compute-table-pp16": by_context(lambda c: compute_table(c, 16)), "fit-map": by_context(fit_map)})


_CHANNEL_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")


def nccl_channels_anim() -> str:
    """Animated: the ring all-gather of the previous figure, as NCCL runs it.
    Same GPUs, colors (a share, by the GPU it started on) and step timing.
    Each share is split into 4 chunks, one per channel; each channel is its
    own ring (a gray lane). In every step, each lane carries one chunk of the
    share, staggered, so the received share fills chunk by chunk. A static
    grid on the left shows the SMs the channels occupy. SMIL animation."""
    import math as _m
    n, nch, step, hold, lag = 4, 4, 1.6, 2.4, 0.15
    period = (n - 1) * step + hold
    travel = step - 0.2 - (nch - 1) * lag
    w, h = 720, 360
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" '
           'aria-label="Animation: the ring all-gather with four channels. Each share is split into four chunks that travel on four rings at once, so each received share fills chunk by chunk; 32 of a GPU\'s 152 SMs drive NCCL\'s 32 channels">']
    cx, cy, R = 470, 175, 112
    offs = [-18, -6, 6, 18]
    gw, gh = 112, 62
    ang = [_m.radians(-90 + 90 * g) for g in range(n)]

    def arc(c, g):
        r = R + offs[c]
        a1, a2 = ang[g], ang[(g + 1) % n]
        x1, y1 = cx + r * _m.cos(a1), cy + r * _m.sin(a1)
        x2, y2 = cx + r * _m.cos(a2), cy + r * _m.sin(a2)
        return f"M {x1:.1f},{y1:.1f} A {r},{r} 0 0,1 {x2:.1f},{y2:.1f}"

    # channel lanes
    for c in range(nch):
        out.append(f'<circle cx="{cx}" cy="{cy}" r="{R + offs[c]}" fill="none" stroke="{GRID}" stroke-width="4"/>')
    for c in range(nch):
        r = R + offs[c]
        out.append(_text(cx + r * _m.cos(_m.radians(-45)) + 3, cy + r * _m.sin(_m.radians(-45)) + 3, f"ch {c}", 8, MUTED))
    # GPUs: one slot per share, each slot 4 chunk strips (one per channel)
    sw, sh, strip = 21, 30, 6.0
    for g in range(n):
        x, y = cx + R * _m.cos(ang[g]), cy + R * _m.sin(ang[g])
        bx, by = x - gw / 2, y - gh / 2
        out.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{gw}" height="{gh}" rx="7" fill="{SURFACE}" stroke="{INK2}" stroke-width="1.2"/>')
        out.append(_text(x, by + 15, f"GPU {g}", 11, INK, "middle", weight=600))
        for j in range(n):
            sx, sy = bx + 9 + j * 25, by + 23
            s_arr = (g - j) % n  # the step at which share j reaches GPU g
            for c in range(nch):
                yy = sy + c * (strip + 2)
                out.append(f'<rect x="{sx:.1f}" y="{yy:.1f}" width="{sw}" height="{strip}" rx="1.5" fill="none" stroke="{GRID}" stroke-width="1"/>')
                fill = f'<rect x="{sx:.1f}" y="{yy:.1f}" width="{sw}" height="{strip}" rx="1.5" fill="{_CHANNEL_COLORS[j]}"'
                if s_arr == 0:
                    out.append(fill + "/>")
                else:
                    t = ((s_arr - 1) * step + c * lag + travel) / period
                    out.append(fill + ' opacity="0"><animate attributeName="opacity" values="0;1" '
                               f'keyTimes="0;{t:.4f}" calcMode="discrete" dur="{period}s" repeatCount="indefinite"/></rect>')
    # packets: at step s, GPU g sends share (g - s + 1) mod n to GPU g + 1, one chunk per channel
    for s_ in range(1, n):
        for c in range(nch):
            t0 = ((s_ - 1) * step + c * lag) / period
            t1 = ((s_ - 1) * step + c * lag + travel) / period
            for g in range(n):
                j = (g - s_ + 1) % n
                out.append(f'<circle r="4.5" fill="{_CHANNEL_COLORS[j]}" stroke="{SURFACE}" stroke-width="1.2" opacity="0">'
                           f'<animate attributeName="opacity" values="0;1;0" keyTimes="0;{t0:.4f};{t1:.4f}" calcMode="discrete" '
                           f'dur="{period}s" repeatCount="indefinite"/>'
                           f'<animateMotion path="{arc(c, g)}" keyPoints="0;0;1;1" keyTimes="0;{t0:.4f};{t1:.4f};1" calcMode="linear" '
                           f'dur="{period}s" repeatCount="indefinite"/></circle>')
    # step counter
    labels = ["step 1 of 3", "step 2 of 3", "step 3 of 3", "done"]
    for i, lab in enumerate(labels):
        t0 = i * step / period
        t1 = (i + 1) * step / period if i < n - 1 else 1.0
        if i == 0:
            vals, keys = "1;0", f"0;{t1:.4f}"
        elif i == n - 1:  # the last label stays when the animation freezes on its final frame
            vals, keys = "0;1", f"0;{t0:.4f}"
        else:
            vals, keys = "0;1;0", f"0;{t0:.4f};{t1:.4f}"
        out.append(f'<text x="{cx}" y="{cy + 5}" font-size="12" fill="{INK}" text-anchor="middle" font-weight="600" {FONT} opacity="{1 if i == 0 else 0}">'
                   f'{html.escape(lab)}<animate attributeName="opacity" values="{vals}" keyTimes="{keys}" '
                   f'calcMode="discrete" dur="{period}s" repeatCount="indefinite"/></text>')
    # explanation
    tx = 24
    out.append(_text(tx, 40, "The same all-gather, 4 channels", 12, INK, weight=600))
    for i, line in enumerate(["Each share is split into 4 chunks,",
                              "one per channel. Each channel is its",
                              "own ring (a gray lane), so in every",
                              "step 4 chunks move at once and the",
                              "received share fills chunk by chunk."]):
        out.append(_text(tx, 64 + 17 * i, line, 11, INK2))
    # SMs: one GPU's 152 SMs, the 32 that drive NCCL's channels dark
    gy0 = 168
    out.append(_text(tx, gy0, "Each channel runs on one SM per GPU.", 11, INK2))
    out.append(_text(tx, gy0 + 17, "NCCL runs 32: one GPU's 152 SMs,", 11, INK2))
    out.append(_text(tx, gy0 + 34, "dark = busy moving data:", 11, INK2))
    for i in range(152):
        sx = tx + (i % 19) * 9
        sy = gy0 + 46 + (i // 19) * 9
        out.append(f'<rect x="{sx}" y="{sy}" width="7" height="7" rx="1.2" fill="{INK if i < 32 else GRID}"/>')
    for j in range(n):
        out.append(f'<rect x="{tx + j * 64}" y="{h - 26}" width="11" height="11" rx="2" fill="{_CHANNEL_COLORS[j]}"/>')
        out.append(_text(tx + 15 + j * 64, h - 16, f"GPU {j}'s", 10, INK2))
    out.append(_text(tx, h - 34, "shares, by the GPU they started on:", 10, MUTED))
    out.append("</svg>")
    return "".join(out)


def nic_nvlink_anim() -> str:
    """Animated: who limits FSDP's ring across NVL domains. The data one NVL
    domain hands to the next moves over NVLink inside the domain and leaves
    through the NICs of the group's GPUs there. k = 1 (an expert shard's
    replicas, one per domain): one NIC carries everything, and packets bunch
    on the InfiniBand link. k = 8: eight NICs (8 x 100 GB/s) outrun NVLink
    (about 640 GB/s), so NVLink sets the pace. Packet speed is proportional
    to the link's bandwidth and the stream runs at the bottleneck's rate, so
    the densest stretch is the bottleneck. SMIL animation (inline SVG)."""
    w, h = 720, 440
    nv_bw, nic_bw = 6.4, 1.0  # hundreds of GB/s per GPU
    speed = 40.0  # px/s per 100 GB/s
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" '
           'aria-label="Animation: packets crossing from one NVL domain to the next through one NIC, where they bunch, and through eight NICs, where NVLink is the limit">']
    panels = [(1, 20, "k = 1 GPU of the group per NVL domain",
               "1 NIC = 100 GB/s: the NIC is the bottleneck"),
              (8, 220, "k = 8 GPUs of the group per NVL domain",
               "8 NICs = 800 GB/s > NVLink's 640: NVLink is the bottleneck")]
    l1, l2, l3 = 120.0, 240.0, 120.0  # NVLink in A, InfiniBand, NVLink in B (px)
    x0 = 70
    for k, top, title, verdict in panels:
        ph = 170
        out.append(_text(x0, top + 14, title, 12, INK, "start", weight=600))
        out.append(_text(x0, top + 30, verdict, 11, INK2))
        # domain boxes
        for dx, name in ((x0, "NVL domain A"), (x0 + l1 + l2, "NVL domain B")):
            out.append(f'<rect x="{dx - 10}" y="{top + 40}" width="{l1 + 20}" height="{ph - 46}" rx="8" fill="none" stroke="{INK2}" stroke-dasharray="4 3"/>')
            out.append(_text(dx + l1 / 2, top + ph + 6, name, 10, MUTED, "middle"))
        rate = min(nv_bw, k * nic_bw)  # the stream runs at the bottleneck's rate
        dots_per_s = 2.2 * rate
        lanes = k
        ys = [top + 52 + (ph - 64) * (i + 0.5) / lanes for i in range(lanes)]
        ymid = top + 40 + (ph - 46) / 2
        fan = 34.0  # the trunk splits into the NIC lanes this far before the NICs
        for i, y in enumerate(ys):
            # a shared NVLink trunk inside each domain (the whole stream), short
            # fans to each GPU's NIC, then one InfiniBand lane per NIC
            xa, xb = x0 + l1 - fan, x0 + l1 + l2 + fan
            path = (f"M {x0},{ymid} L {xa},{ymid} L {x0 + l1},{y} L {x0 + l1 + l2},{y} "
                    f"L {xb},{ymid} L {x0 + l1 + l2 + l3},{ymid}")
            if i == 0:
                out.append(f'<path d="M {x0},{ymid} L {xa},{ymid}" stroke="#2a78d6" stroke-width="3" fill="none" opacity="0.35"/>')
                out.append(f'<path d="M {xb},{ymid} L {x0 + l1 + l2 + l3},{ymid}" stroke="#2a78d6" stroke-width="3" fill="none" opacity="0.35"/>')
            out.append(f'<path d="M {xa},{ymid} L {x0 + l1},{y}" stroke="#2a78d6" stroke-width="2" fill="none" opacity="0.35"/>')
            out.append(f'<path d="M {x0 + l1},{y} L {x0 + l1 + l2},{y}" stroke="#eb6834" stroke-width="2" fill="none" opacity="0.35"/>')
            out.append(f'<path d="M {x0 + l1 + l2},{y} L {xb},{ymid}" stroke="#2a78d6" stroke-width="2" fill="none" opacity="0.35"/>')
            out.append(f'<rect x="{x0 + l1 - 7}" y="{y - 6}" width="14" height="12" rx="2" fill="{INK2}"/>')
            out.append(f'<rect x="{x0 + l1 + l2 - 7}" y="{y - 6}" width="14" height="12" rx="2" fill="{INK2}"/>')
            segs = [l1 - fan, (fan ** 2 + (y - ymid) ** 2) ** 0.5, l2, (fan ** 2 + (y - ymid) ** 2) ** 0.5, l3 - fan]
            spd = [nv_bw, nv_bw, nic_bw, nv_bw, nv_bw]
            times = [L / (speed * v) for L, v in zip(segs, spd)]
            T = sum(times)
            total = sum(segs)
            kp, kt, accL, accT = ["0"], ["0"], 0.0, 0.0
            for L, t in zip(segs, times):
                accL += L
                accT += t
                kp.append(f"{accL / total:.4f}")
                kt.append(f"{accT / T:.4f}")
            kp[-1], kt[-1] = "1", "1"
            lane_rate = dots_per_s / lanes
            n = max(1, int(T * lane_rate))
            for j in range(n):
                begin = -(j / lane_rate + i / dots_per_s)
                out.append(f'<circle r="3.6" fill="{INK}"><animateMotion dur="{T:.2f}s" repeatCount="indefinite" '
                           f'begin="{begin:.2f}s" path="{path}" keyPoints="{";".join(kp)}" keyTimes="{";".join(kt)}" calcMode="linear"/></circle>')
        out.append(_text(x0 + l1 + l2 / 2, top + 48 if k == 1 else top + 46, "InfiniBand, 100 GB/s per NIC", 10, MUTED, "middle"))
    # legend
    ly = h - 12
    out.append(f'<line x1="{x0}" x2="{x0 + 22}" y1="{ly - 4}" y2="{ly - 4}" stroke="#2a78d6" stroke-width="3"/>')
    out.append(_text(x0 + 28, ly, "NVLink, about 640 GB/s per GPU", 11, INK2))
    out.append(f'<line x1="{x0 + 230}" x2="{x0 + 252}" y1="{ly - 4}" y2="{ly - 4}" stroke="#eb6834" stroke-width="3"/>')
    out.append(_text(x0 + 258, ly, "InfiniBand", 11, INK2))
    out.append(f'<rect x="{x0 + 340}" y="{ly - 10}" width="12" height="10" rx="2" fill="{INK2}"/>')
    out.append(_text(x0 + 358, ly, "NIC   (densest packets = bottleneck)", 11, INK2))
    out.append("</svg>")
    return "".join(out)


ANIM_REPEATS = 1


def _finite_anim(svg: str) -> str:
    """Play an SMIL figure ANIM_REPEATS times and hold its final frame. The page
    script starts it when it scrolls into view and wires its Replay button
    (class "anim" on the root <svg>)."""
    svg = svg.replace('repeatCount="indefinite"', f'repeatCount="{ANIM_REPEATS}" fill="freeze"')
    return svg.replace("<svg ", '<svg class="anim" ', 1)


FIGURES.update({"nccl-channels-anim": lambda: _finite_anim(nccl_channels_anim()),
                "nic-nvlink-anim": lambda: _finite_anim(nic_nvlink_anim())})


_NV_BLUE, _IB_ORANGE = "#2a78d6", "#eb6834"


def _nvl_domain(out: list, x: float, y: float, gpu_fill, label: str, cell: float = 6.5) -> tuple[float, float]:
    """One 64-GPU NVL domain: an 8 x 8 grid of GPU squares in a dashed box.
    gpu_fill(i) gives each GPU's fill (i = 0..63). Returns the box's width and height."""
    pad, gap = 7.0, 2.0
    side = 8 * cell + 7 * gap
    bw, bh = side + 2 * pad, side + 2 * pad + 16
    out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="7" fill="{SURFACE}" '
               f'stroke="{INK2}" stroke-dasharray="4 3"/>')
    out.append(_text(x + bw / 2, y + 12, label, 10, INK2, "middle", weight=600))
    for i in range(64):
        gx = x + pad + (i % 8) * (cell + gap)
        gy = y + 18 + (i // 8) * (cell + gap)
        out.append(f'<rect x="{gx:.1f}" y="{gy:.1f}" width="{cell}" height="{cell}" rx="1.2" fill="{gpu_fill(i)}"/>')
    return bw, bh


def cluster_network() -> str:
    """Static: the cluster as the network sees it. 8 NVL domains of 64 GPUs,
    NVLink inside a domain, and one NIC line per GPU (its two NICs combined,
    100 GB/s per direction) into one InfiniBand fabric. An inset zooms in on
    one GPU."""
    w, h = 720, 372
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" '
           'aria-label="512 GPUs in 8 NVL domains of 64. Inside a domain GPUs talk over NVLink at up to 900 GB/s; '
           'every GPU has one 100 GB/s NIC link into an InfiniBand fabric, 64 links or 6.4 TB/s per domain. An inset zooms in on one GPU.">']
    x0, y0, gap, bw = 14.0, 30.0, 6.0, 80.0
    out.append(_text(x0, 18, "512 GPUs = 8 NVL domains x 64 GPUs", 12, INK, weight=600))
    bh = 0.0
    zoom_gpu = 0  # the GPU the inset zooms in on, in domain 0
    for d in range(8):
        _, bh = _nvl_domain(out, x0 + d * (bw + gap), y0, lambda i: _NV_BLUE, f"domain {d}")
    # outline the zoomed GPU
    cell, pad, cgap = 6.5, 7.0, 2.0
    zx, zy = x0 + pad, y0 + 18
    out.append(f'<rect x="{zx - 1.8:.1f}" y="{zy - 1.8:.1f}" width="{cell + 3.6}" height="{cell + 3.6}" rx="2" '
               f'fill="none" stroke="{INK}" stroke-width="1.4"/>')
    fab_y, fab_h = y0 + bh + 44, 22.0
    fab_w = 8 * bw + 7 * gap
    # one NIC line per GPU: 64 per domain
    for d in range(8):
        bx = x0 + d * (bw + gap)
        for j in range(64):
            lx = bx + 8 + j * (bw - 16) / 63
            out.append(f'<line x1="{lx:.1f}" y1="{y0 + bh:.1f}" x2="{lx:.1f}" y2="{fab_y:.1f}" '
                       f'stroke="{_IB_ORANGE}" stroke-width="0.7" opacity="0.85"/>')
        mid = bx + bw / 2
        out.append(f'<rect x="{mid - 25:.1f}" y="{y0 + bh + 14:.1f}" width="50" height="16" rx="3" fill="{SURFACE}"/>')
        out.append(_text(mid, y0 + bh + 26, "64 links", 10, INK, "middle", weight=600))
    out.append(f'<rect x="{x0}" y="{fab_y}" width="{fab_w:.1f}" height="{fab_h}" rx="5" fill="{_IB_ORANGE}"/>')
    out.append(_text(x0 + fab_w / 2, fab_y + 15, "InfiniBand fabric", 11, "#ffffff", "middle", weight=600))
    # inset: one GPU
    iy = fab_y + fab_h + 34
    ix, iw, ih = 140.0, 450.0, 118.0
    # dashed callout from the outlined GPU to the inset
    out.append(f'<line x1="{zx:.1f}" y1="{zy + cell + 2:.1f}" x2="{ix:.1f}" y2="{iy:.1f}" stroke="{INK2}" stroke-dasharray="3 3" stroke-width="1"/>')
    out.append(f'<rect x="{ix}" y="{iy}" width="{iw}" height="{ih}" rx="8" fill="none" stroke="{INK2}" stroke-dasharray="4 3"/>')
    out.append(_text(ix + 10, iy + 15, "zoom: one GPU", 10, INK2, weight=600))
    gx, gy, gw, gh = ix + 160, iy + 46, 100, 46
    out.append(f'<rect x="{gx}" y="{gy}" width="{gw}" height="{gh}" rx="6" fill="{_NV_BLUE}"/>')
    out.append(_text(gx + gw / 2, gy + 28, "GPU", 12, "#ffffff", "middle", weight=600))
    # NVLink to the rest of the domain (left)
    out.append(f'<line x1="{ix + 18}" y1="{gy + gh / 2}" x2="{gx}" y2="{gy + gh / 2}" stroke="{_NV_BLUE}" stroke-width="5"/>')
    out.append(_text(ix + 18, gy + gh / 2 - 10, "NVLink: 900 GB/s peak", 11, INK, weight=600))
    out.append(_text(ix + 18, gy + gh / 2 + 20, "to the other 63 GPUs", 10, INK2))
    out.append(_text(ix + 18, gy + gh / 2 + 33, "of its domain", 10, INK2))
    # one NIC (right), with its link up into the fabric
    nx, ny, nw, nh = gx + gw + 40, gy + 8, 44, 30
    out.append(f'<line x1="{gx + gw}" y1="{gy + gh / 2}" x2="{nx}" y2="{gy + gh / 2}" stroke="{INK2}" stroke-width="1.5"/>')
    out.append(f'<rect x="{nx}" y="{ny}" width="{nw}" height="{nh}" rx="5" fill="{_IB_ORANGE}"/>')
    out.append(_text(nx + nw / 2, ny + 19, "NIC", 11, "#ffffff", "middle", weight=600))
    out.append(f'<line x1="{nx + nw / 2}" y1="{ny}" x2="{nx + nw / 2}" y2="{fab_y + fab_h}" stroke="{_IB_ORANGE}" stroke-width="3"/>')
    out.append(_text(nx + nw + 10, ny + 12, "100 GB/s", 11, INK, weight=600))
    out.append(_text(nx + nw + 10, ny + 26, "per direction", 10, INK2))
    # the sum, under the inset
    sy = iy + ih + 22
    out.append(_text(w / 2, sy, "Every GPU has one such link: 64 links per domain x 100 GB/s = 6.4 TB/s into the fabric when all run together", 11, INK, "middle"))
    out.append("</svg>")
    return "".join(out)


def ring_allgather_anim() -> str:
    """Animated: a ring all-gather on 4 GPUs. Each GPU starts with its own
    share; at every step each GPU passes one share to the next GPU, all at
    once; after n - 1 = 3 steps every GPU holds all 4. SMIL animation."""
    import math as _m
    n, step, hold = 4, 1.6, 2.4
    period = (n - 1) * step + hold
    w, h = 720, 330
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" '
           'aria-label="Animation: four GPUs in a ring; at each step every GPU passes one share to the next; after three steps every GPU holds all four shares">']
    cx, cy, R = 470, 165, 112
    gw, gh = 108, 58
    pos = []
    for g in range(n):
        a = _m.radians(-90 + 90 * g)
        pos.append((cx + R * _m.cos(a), cy + R * _m.sin(a)))
    # ring arrows, clockwise
    for g in range(n):
        (x1, y1), (x2, y2) = pos[g], pos[(g + 1) % n]
        out.append(f'<path d="M {x1:.1f},{y1:.1f} A {R},{R} 0 0,1 {x2:.1f},{y2:.1f}" fill="none" stroke="{GRID}" stroke-width="7"/>')
    # GPUs with one slot per share
    for g, (x, y) in enumerate(pos):
        bx, by = x - gw / 2, y - gh / 2
        out.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{gw}" height="{gh}" rx="7" fill="{SURFACE}" stroke="{INK2}" stroke-width="1.2"/>')
        out.append(_text(x, by + 15, f"GPU {g}", 11, INK, "middle", weight=600))
        for j in range(n):
            sx, sy = bx + 9 + j * 23, by + 24
            out.append(f'<rect x="{sx:.1f}" y="{sy:.1f}" width="19" height="24" rx="3" fill="none" stroke="{GRID}" stroke-width="1.2"/>')
            s = (g - j) % n  # the step at which share j arrives at GPU g (0 = own share)
            fill = f'<rect x="{sx:.1f}" y="{sy:.1f}" width="19" height="24" rx="3" fill="{_CHANNEL_COLORS[j]}"'
            if s == 0:
                out.append(fill + "/>")
            else:
                t = s * step / period
                out.append(fill + ' opacity="0"><animate attributeName="opacity" values="0;1" '
                           f'keyTimes="0;{t:.4f}" calcMode="discrete" dur="{period}s" repeatCount="indefinite"/></rect>')
    # packets: at step s, GPU g sends share (g - s + 1) mod n to GPU g + 1
    for s in range(1, n):
        t0, t1 = (s - 1) * step / period, (s * step - 0.15) / period
        for g in range(n):
            j = (g - s + 1) % n
            (x1, y1), (x2, y2) = pos[g], pos[(g + 1) % n]
            path = f"M {x1:.1f},{y1:.1f} A {R},{R} 0 0,1 {x2:.1f},{y2:.1f}"
            out.append(f'<circle r="7" fill="{_CHANNEL_COLORS[j]}" stroke="{SURFACE}" stroke-width="1.5" opacity="0">'
                       f'<animate attributeName="opacity" values="0;1;0" keyTimes="0;{t0:.4f};{t1:.4f}" calcMode="discrete" '
                       f'dur="{period}s" repeatCount="indefinite"/>'
                       f'<animateMotion path="{path}" keyPoints="0;0;1;1" keyTimes="0;{t0:.4f};{t1:.4f};1" calcMode="linear" '
                       f'dur="{period}s" repeatCount="indefinite"/></circle>')
    # step counter
    labels = ["step 1 of 3", "step 2 of 3", "step 3 of 3", "done: every GPU holds all 4 shares"]
    for i, lab in enumerate(labels):
        t0 = i * step / period
        t1 = (i + 1) * step / period if i < n - 1 else 1.0
        if i == 0:
            vals, keys = "1;0", f"0;{t1:.4f}"
        elif i == n - 1:  # the last label stays when the animation freezes on its final frame
            vals, keys = "0;1", f"0;{t0:.4f}"
        else:
            vals, keys = "0;1;0", f"0;{t0:.4f};{t1:.4f}"
        out.append(f'<text x="{cx}" y="{cy + 5}" font-size="12" fill="{INK}" text-anchor="middle" font-weight="600" {FONT} opacity="{1 if i == 0 else 0}">'
                   f'{html.escape(lab if i < n - 1 else "done")}<animate attributeName="opacity" values="{vals}" keyTimes="{keys}" '
                   f'calcMode="discrete" dur="{period}s" repeatCount="indefinite"/></text>')
    # explanation
    tx = 24
    out.append(_text(tx, 40, "Ring all-gather, 4 GPUs", 12, INK, weight=600))
    for i, line in enumerate(["Each GPU starts with its own share.",
                              "At every step, each GPU passes one",
                              "share to the next GPU, all at once.",
                              "",
                              "After n - 1 steps every GPU holds",
                              "every share: here 3 steps.",
                              "",
                              "Each GPU sends (n - 1) / n of the",
                              "gathered data, over its own link,",
                              "so the time is that data over the",
                              "link's bandwidth."]):
        out.append(_text(tx, 64 + 17 * i, line, 11, INK2))
    for j in range(n):
        out.append(f'<rect x="{tx + j * 64}" y="{h - 26}" width="11" height="11" rx="2" fill="{_CHANNEL_COLORS[j]}"/>')
        out.append(_text(tx + 15 + j * 64, h - 16, f"GPU {j}'s", 10, INK2))
    out.append(_text(tx, h - 34, "shares, by the GPU they started on:", 10, MUTED))
    out.append("</svg>")
    return "".join(out)


def fsdp_placement() -> str:
    """Static: FSDP 512 + EP 64 has both cases of the NIC rule. Dense weights:
    FSDP group of all 512 GPUs, 64 per NVL domain, 64 NICs out of each domain:
    NVLink limits. An expert shard: FSDP group of its 8 replicas, one per NVL
    domain, one NIC out of each: InfiniBand limits."""
    import kimi_k3_step_time as st
    one = st.IB_GBPS * st.IB_COLL_EFF_ONE_NIC
    w, h = 720, 470
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" '
           'aria-label="Two FSDP groups in FSDP 512 plus EP 64: dense weights use all 64 GPUs of every NVL domain and so 64 NICs; an expert shard uses one GPU per NVL domain and so one NIC">']
    x0, gap, bw = 14.0, 6.0, 80.0
    panels = [
        (24, "Dense weights: FSDP group = all 512 GPUs, k = 64 per NVL domain",
         "64 NICs per domain = 6.4 TB/s, ten times NVLink's 640 GB/s: NVLink sets the pace",
         lambda d, i: _NV_BLUE, 6),
        (250, "An expert shard: FSDP group = its 8 replicas, k = 1 per NVL domain",
         f"one NIC per domain, about {one:.0f} GB/s: InfiniBand sets the pace, 8x slower than NVLink",
         lambda d, i: _IB_ORANGE if i == 27 else GRID, 1),
    ]
    for top, title, verdict, fill, nics in panels:
        out.append(_text(x0, top, title, 12, INK, weight=600))
        out.append(_text(x0, top + 16, verdict, 11, INK2))
        y0 = top + 26
        bh = 0.0
        for d in range(8):
            _, bh = _nvl_domain(out, x0 + d * (bw + gap), y0, (lambda dd: (lambda i: fill(dd, i)))(d), f"domain {d}")
        fab_y = y0 + bh + 40
        for d in range(8):
            bx = x0 + d * (bw + gap)
            if nics == 1:  # the one GPU of the group in this domain, down to its NIC
                gx = bx + 7 + 3 * 8.5 + 3.25
                gy = y0 + 18 + 3 * 8.5 + 6.5
                out.append(f'<line x1="{gx:.1f}" y1="{gy:.1f}" x2="{gx:.1f}" y2="{fab_y:.1f}" stroke="{_IB_ORANGE}" stroke-width="2.4"/>')
            else:
                for j in range(nics):
                    lx = bx + 12 + j * (bw - 24) / (nics - 1)
                    out.append(f'<line x1="{lx:.1f}" y1="{y0 + bh:.1f}" x2="{lx:.1f}" y2="{fab_y:.1f}" stroke="{_IB_ORANGE}" stroke-width="1.3" opacity="0.7"/>')
        out.append(f'<rect x="{x0}" y="{fab_y}" width="{8 * bw + 7 * gap:.1f}" height="18" rx="4" fill="{_IB_ORANGE}" opacity="{0.9 if nics == 1 else 0.35}"/>')
        out.append(_text(x0 + (8 * bw + 7 * gap) / 2, fab_y + 13,
                         "InfiniBand: 64 NICs per domain" if nics > 1 else "InfiniBand: 1 NIC per domain", 10,
                         "#ffffff" if nics == 1 else INK, "middle", weight=600))
    ly = h - 10
    out.append(f'<rect x="{x0}" y="{ly - 9}" width="9" height="9" rx="1.5" fill="{_NV_BLUE}"/>')
    out.append(_text(x0 + 14, ly, "GPU in the dense FSDP group", 11, INK2))
    out.append(f'<rect x="{x0 + 200}" y="{ly - 9}" width="9" height="9" rx="1.5" fill="{_IB_ORANGE}"/>')
    out.append(_text(x0 + 214, ly, "GPU holding one expert shard's replica", 11, INK2))
    out.append(f'<rect x="{x0 + 450}" y="{ly - 9}" width="9" height="9" rx="1.5" fill="{GRID}"/>')
    out.append(_text(x0 + 464, ly, "other GPUs (other shards)", 11, INK2))
    out.append("</svg>")
    return "".join(out)


FIGURES.update({"cluster-network": cluster_network, "ring-allgather-anim": lambda: _finite_anim(ring_allgather_anim()),
                "fsdp-placement": fsdp_placement})


FIGURES.update({"ep-formula": ep_formula})


FIGURES.update({"no-blocks-table": no_blocks_pb})
