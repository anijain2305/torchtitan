# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Build kimi_k3_blog.html from the Markdown drafts in blog/.

Sections are the blog/*.md files in name order (README.md excluded). Draft
conventions: `::: figure <name>` inserts an SVG from blog_figures.py;
`::: chart <name>` / `::: table <name>` lines become placeholder
boxes for the interactive charts and tables to come; `> TODO:` blockquotes are
shown as callouts; each file's `## Notes` section is shown muted as author
notes (not part of the published text).

Sections are numbered at build time (the first file is the title, appendix_*
files get letters), so files can be reordered freely. Refer to a section by its
file name without the order prefix: [[memory]] -> "Section 3", [[memory.2]] ->
"Section 3.2", linked.

Usage:
  python scripts/memory_study/kimi_k3_blog.py           # build once
  python scripts/memory_study/kimi_k3_blog.py --watch   # rebuild on save
"""

import argparse
import html
import importlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import blog_figures

import markdown
from page_common import PAGE_CSS

HERE = Path(__file__).resolve().parent
BLOG = HERE / "blog"
OUT = HERE / "kimi_k3_blog.html"

EXTRA_CSS = """
.figure { position: relative; }
.figure .replay { position: absolute; top: 6px; right: 6px; z-index: 1; font: 12px system-ui, sans-serif;
  color: #555; background: #fff; border: 1px solid #ccc; border-radius: 6px; padding: 3px 9px; cursor: pointer; }
.figure .replay:hover { color: #111; border-color: #888; }
.blog { max-width: 1100px; margin: 0 auto; font-size: 16px; line-height: 1.6;
        font-family: "IBM Plex Sans", -apple-system, system-ui, "Segoe UI", Helvetica, Arial, sans-serif; font-feature-settings: "kern", "ss01"; }
.figure svg { max-width: 860px; display: block; }
.blog h1 { font-size: 30px; margin: 40px 0 12px; }
.blog h2 { font-size: 22px; margin: 32px 0 8px; }
.blog h3 { font-size: 18px; margin: 24px 0 6px; }
.blog p, .blog li { color: var(--text-primary); }
.blog a { color: #2a78d6; }
.blog table { border-collapse: collapse; margin: 12px 0; font-size: 14px; }
.blog th, .blog td { border-bottom: 1px solid var(--grid); padding: 6px 10px; text-align: left; }
.blog blockquote { background: var(--note-bg); border-left: 3px solid #eda100; margin: 12px 0;
                   padding: 8px 14px; border-radius: 6px; color: var(--text-secondary); }
.blog code { background: var(--wash); padding: 1px 4px; border-radius: 4px; }
.figure { margin: 18px 0 8px; }
.ctx-toggle { position: fixed; top: 14px; right: 18px; z-index: 5; background: var(--surface-1);
              border: 1px solid var(--border); border-radius: 10px; padding: 6px 10px; font-size: 13px;
              color: var(--text-secondary); box-shadow: 0 1px 4px rgba(0, 0, 0, 0.06); }
.ctx-toggle button { font: inherit; border: 1px solid var(--border); background: var(--surface-1);
                     border-radius: 6px; padding: 2px 10px; margin-left: 4px; cursor: pointer; }
.ctx-toggle button.on { background: #2a78d6; color: #fff; border-color: #2a78d6; }
.rule { background: #eef4fc; border-left: 4px solid #2a78d6; border-radius: 6px; padding: 10px 16px;
        margin: 16px 0; }
.rule p { margin: 4px 0; }
.insights li { margin-bottom: 10px; }
/* ZeRO stepper (3.2.1) */
.zstep { margin: 14px 0 6px; font-size: 13px; }
.zs-controls, .zs-gpus { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-bottom: 10px; }
.zs-gpus { margin: 10px 0 0; color: var(--text-secondary); }
.zs-step, .zs-n { font: inherit; border: 1px solid var(--border); background: var(--surface-1); border-radius: 12px;
                  padding: 2px 12px; cursor: pointer; color: var(--text-secondary); }
.zs-step.on, .zs-n.on { background: #2a78d6; color: #fff; border-color: #2a78d6; }
.pr-controls { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin-bottom: 10px; color: var(--text-secondary); }
.pr-btn { font: inherit; border: 1px solid var(--border); background: var(--surface-1); border-radius: 12px;
          padding: 2px 12px; cursor: pointer; color: var(--text-secondary); }
.pr-btn.on { background: #2a78d6; color: #fff; border-color: #2a78d6; }
.pr-btn:disabled { opacity: 0.4; cursor: not-allowed; }
.pr-row { display: grid; grid-template-columns: 190px 1fr 80px; gap: 8px; align-items: center;
          font-size: 12px; padding: 2px 0; cursor: default; }
.pr-row:hover { background: var(--wash); }
.pr-lab { color: var(--text-secondary); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.pr-lab b { color: var(--text-primary); }
.pr-bar { display: flex; height: 14px; border-radius: 3px; overflow: hidden; background: var(--wash); }
.pr-bar > span { height: 100%; }
.pr-left, .sw.pr-left { background: repeating-linear-gradient(45deg, rgba(27, 175, 122, 0.25) 0 4px, rgba(27, 175, 122, 0.08) 4px 8px); }
.pr-val { color: #0f7a54; font-weight: 600; text-align: right; white-space: nowrap; }
.pr-note { margin-left: auto; font-size: 12px; }
.pr-legend { display: flex; flex-wrap: wrap; gap: 4px 14px; margin-top: 8px; font-size: 12px; color: var(--text-secondary); }
.pr-leg { display: inline-flex; align-items: center; gap: 5px; }
.pr-leg .sw { display: inline-block; width: 12px; height: 12px; border-radius: 2px; }
.ps-row { grid-template-columns: 250px 1fr 90px; }
.ps-bar { position: relative; overflow: visible; background: none; }
.ps-bar > span:first-child { border-radius: 3px 0 0 3px; }
.ps-gpu { position: absolute; top: -3px; bottom: -3px; border-left: 1.5px dashed #0b0b0b; }
.ps-gpu-leg { display: inline-block; width: 0; height: 12px; border-left: 1.5px dashed #0b0b0b; }
.pr-val.ps-over { color: #c23b3a; }
.ps-sep { width: 12px; }
.bb-key { font-size: 12.5px; margin-top: 6px; color: var(--text-secondary); border-collapse: collapse; }
.bb-key th { font-weight: 600; text-align: left; padding: 2px 12px 2px 0; vertical-align: bottom; border-bottom: 1px solid var(--border); }
.bb-key td { padding: 1px 12px 1px 0; font-variant-numeric: tabular-nums; white-space: nowrap; }
.bb-key td:nth-child(n+5), .bb-key th:nth-child(n+5) { text-align: right; }
.bb-key .sub { display: block; font-weight: 400; font-size: 11px; }
.bb-foot { font-size: 12px; color: var(--text-secondary); margin-top: 8px; }
@media (max-width: 640px) { .pr-row { grid-template-columns: 130px 1fr 70px; } .pr-note { margin-left: 0; } }
.zs-head { display: flex; gap: 12px; align-items: baseline; min-height: 40px; }
.zs-total { font-size: 18px; font-weight: 700; white-space: nowrap; }
.zs-caption { color: var(--text-secondary); }
.zs-track { position: relative; height: 34px; background: var(--wash); border-radius: 4px; margin-top: 18px; }
.zs-bar { display: flex; height: 100%; }
.zs-seg { height: 100%; flex: none; transition: width 0.7s ease; border-right: 2px solid var(--surface-1); }
.zs-seg:last-child, .zs-seg.zero { border-right: none; }
.zs-gpu { position: absolute; top: -18px; bottom: -4px; border-left: 2px dashed #e34948; transition: left 0.7s ease; }
.zs-gpu span { position: absolute; top: 0; left: 4px; white-space: nowrap; color: #b8312f; font-size: 11px; }
.zs-axis { position: relative; height: 18px; color: var(--muted); font-size: 11px; }
.zs-axis span { position: absolute; transform: translateX(-50%); transition: left 0.7s ease; white-space: nowrap; }
.zs-axis span:last-child { transform: translateX(-100%); }
.zs-legend { margin-top: 6px; color: var(--text-secondary); }
.zs-legrow { display: flex; flex-wrap: wrap; gap: 4px 14px; margin-bottom: 3px; }
.zs-group { font-weight: 600; color: var(--text-primary); }
.zs-leg { display: inline-flex; gap: 5px; align-items: center; }
.zs-leg .sw { display: inline-block; width: 12px; height: 12px; border-radius: 2px; }
.zs-val { font-weight: 600; color: var(--text-primary); }

.sec-meta { color: var(--muted); font-size: 13px; margin: -6px 0 18px; }
.sec-meta a { color: var(--muted); }
.toc-min { color: var(--muted); font-size: 12px; }
#to-top { position: fixed; right: 18px; bottom: 18px; z-index: 5; font: 13px system-ui, sans-serif;
          background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px; padding: 6px 12px;
          color: var(--text-secondary); text-decoration: none; box-shadow: 0 1px 4px rgba(0, 0, 0, 0.06); }
#to-top[hidden] { display: none; }
details.appendix > summary { cursor: pointer; list-style: none; }
details.appendix > summary::-webkit-details-marker { display: none; }
details.appendix > summary h1 { display: inline; }
details.appendix > summary::after { content: "  \\25B8  show"; font-size: 14px; color: var(--muted); }
details.appendix[open] > summary::after { content: "  \\25BE  hide"; }
.note { background: var(--wash); border-left: 4px solid var(--axis); border-radius: 6px; padding: 10px 16px;
        margin: 16px 0; font-size: 15px; color: var(--text-secondary); }
.note p { margin: 4px 0; color: var(--text-secondary); }
.note-label { color: var(--muted); font-size: 12px; font-weight: 700; text-transform: uppercase;
              letter-spacing: 0.06em; }
.caveat { background: rgba(227, 73, 72, 0.07); border-left: 4px solid #e34948; border-radius: 6px;
          padding: 10px 16px; margin: 16px 0; font-size: 15px; }
.caveat p { margin: 4px 0; }
.caveat-label { color: #c0302f; font-size: 12px; font-weight: 700; text-transform: uppercase;
                letter-spacing: 0.06em; }
.rule-label { color: #2a78d6; font-size: 12px; font-weight: 700; text-transform: uppercase;
              letter-spacing: 0.06em; }
.dtable { font-size: 13px; width: 100%; }
.formulas { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px;
            padding: 12px 18px; margin: 14px 0; }
.f-row { display: grid; grid-template-columns: 170px 18px auto; column-gap: 6px; align-items: baseline;
         padding: 6px 0; }
.f-row + .f-row { border-top: 1px solid var(--grid); }
.f-lhs { text-align: right; font-weight: 600; white-space: nowrap; }
.f-def .f-lhs { font-weight: 400; }
.f-eq { text-align: center; color: var(--text-secondary); }
.f-rhs { font-family: "Cambria Math", "STIX Two Math", Georgia, serif; font-size: 17px; }
.f-lhs i, .f-lhs sub, .f-rhs i, .dtable th i, .dtable th sub { font-family: "Cambria Math", "STIX Two Math", Georgia, serif; }
.f-def .f-lhs { font-size: 17px; }
.f-note { grid-column: 3; color: var(--muted); font-size: 13px; }
.dtable caption { caption-side: bottom; text-align: left; color: var(--text-secondary); font-size: 13px;
                  padding-top: 6px; }
.rk-chart { font-size: 12px; width: min(1180px, calc(100vw - 48px)); }  /* left edge on the text column */
.rk-filters { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin: 4px 0 8px; }
.rk-filters > span { color: var(--muted); margin: 0 2px 0 12px; }
.rk-filters > span:first-child { margin-left: 0; }
.rk-chip { font: inherit; border: 1px solid var(--border); background: var(--surface-1); border-radius: 12px;
           padding: 1px 10px; cursor: pointer; color: var(--muted); text-decoration: line-through; }
.rk-chip.on { color: var(--text-primary); border-color: var(--axis); text-decoration: none; }
.rk-chip[data-key="fam"] { text-decoration: none; }  /* Family selects, Schedule toggles */
.rk-sort { font: inherit; border: 1px solid var(--border); background: var(--surface-1); border-radius: 12px;
           padding: 1px 10px; cursor: pointer; color: var(--text-secondary); }
.rk-sort.on { background: #2a78d6; color: #fff; border-color: #2a78d6; }

.rk-legend { display: flex; flex-wrap: wrap; gap: 8px 10px; margin: 6px 0 10px; color: var(--text-secondary); }
.rk-leg-group { display: flex; flex-wrap: wrap; gap: 4px 12px; align-items: center; border: 1.5px solid;
                border-radius: 6px; padding: 4px 10px; }
.rk-leg-item { display: inline-flex; gap: 5px; align-items: center; }
.rk-chart .sw { display: inline-block; width: 12px; height: 12px; border-radius: 2px; flex: none; }
.rk-row { display: grid; grid-template-columns: 24px 330px 1fr 56px 130px; gap: 8px; align-items: center;
          padding: 1px 4px; border-radius: 4px; }
.rk-row[hidden] { display: none; }
.rk-row:not(.rk-head):hover, .rk-row:focus-visible { background: var(--wash); outline: none; }
.rk-row .r { text-align: right; white-space: nowrap; }
.rk-n { color: var(--muted); text-align: right; }
.rk-name { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; line-height: 1.25; }
.rk-pick { display: block; color: var(--muted); font-size: 11px; overflow: hidden; text-overflow: ellipsis; }
.rk-head { color: var(--muted); font-size: 11px; position: sticky; top: 0; background: var(--page); z-index: 2;
           padding-top: 4px; padding-bottom: 4px; }
.rk-axis { position: relative; height: 14px; }
.rk-axis span { position: absolute; transform: translateX(-50%); white-space: nowrap; }
.rk-axis span:first-child { transform: none; }
.rk-bar { position: relative; display: block; height: 18px;
          background: linear-gradient(to right, var(--grid) 1px, transparent 1px) 0 0 / calc(100% / 6) 100%; }
.rk-grp { position: absolute; top: 1px; bottom: 1px; overflow: hidden; border-radius: 3px;
          border-left: 2px solid var(--page); box-sizing: border-box; }
.rk-grp:first-child { border-left: 0; }
.rk-grp::after { content: ""; position: absolute; inset: 0; border-radius: 3px; box-shadow: inset 0 0 0 1.5px var(--ring); }
.rk-inner { display: flex; height: 100%; }
.rk-inner > span { height: 100%; box-shadow: inset -1px 0 0 rgba(252, 252, 251, 0.9); }
.rk-clipped .rk-grp:last-child { border-top-right-radius: 0; border-bottom-right-radius: 0; }
.rk-mem { display: flex; gap: 8px; align-items: center; color: var(--text-secondary); white-space: nowrap; }
.rk-gauge { width: 60px; height: 6px; background: var(--grid); border-radius: 3px; overflow: hidden; flex: none; }
.rk-gauge span { display: block; height: 100%; background: var(--muted); }
.rk-table { margin-top: 10px; color: var(--text-secondary); }
.rk-table summary { cursor: pointer; }
#rk-tip { position: fixed; pointer-events: none; background: #fcfcfb; border: 1px solid rgba(11, 11, 11, 0.16);
          border-radius: 8px; padding: 8px 12px; font: 12px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif;
          max-width: 420px; z-index: 10; box-shadow: 0 6px 20px rgba(0, 0, 0, 0.16); color: #0b0b0b; }
#rk-tip.pinned { position: absolute; pointer-events: auto; border-color: #2a78d6; }
#rk-tip .rk-unpin { float: right; margin: -2px -4px 4px 12px; font: 12px system-ui, sans-serif; color: #555;
                    background: #fff; border: 1px solid #ccc; border-radius: 6px; padding: 1px 8px; cursor: pointer; }
#rk-tip .rk-unpin:hover { color: #111; border-color: #888; }
.rk-row.rk-pinned { outline: 2px solid #2a78d6; outline-offset: -1px; background: var(--wash); }
.rk-row[data-tip] { cursor: pointer; }
#rk-tip i { font-style: normal; font-weight: 600; display: inline-block; margin-top: 6px; }
#rk-tip .sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 6px;
              vertical-align: -1px; }
.dtable td:not(:first-child), .dtable th:not(:first-child) { text-align: center; }
.dtable .sub { display: block; color: var(--muted); font-size: 11px; font-weight: 400; }
.dtable td { white-space: nowrap; }
.dtable th { white-space: normal; vertical-align: bottom; text-align: center !important; }
.dtable th:first-child { text-align: left !important; }
.dtable td, .dtable th { padding: 6px 8px; }
.dtable.fit-compact td { padding: 2px 8px; line-height: 1.25; }
.dtable.fit-compact .sub { font-size: 10.5px; margin: 0; }
.dtable.fit-compact td:first-child { white-space: normal; max-width: 190px; }
.dtable .subi { color: var(--muted); font-size: 11px; font-weight: 400; }
.placeholder { border: 1px dashed var(--axis); border-radius: 10px; padding: 18px; margin: 14px 0;
               color: var(--muted); text-align: center; font-size: 14px; }
.notes { border-top: 1px dashed var(--grid); margin-top: 18px; padding-top: 6px; color: var(--muted);
         font-size: 14px; }
.notes-label { font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; }
.toc ol { list-style: none; padding-left: 0; margin: 6px 0; }
.toc li { margin: 3px 0; }
.toc a { color: var(--text-primary); text-decoration: none; }
.toc a:hover { text-decoration: underline; }
.section-sep { border: 0; border-top: 1px solid var(--grid); margin: 40px 0; }
.foot { color: var(--muted); font-size: 12px; margin: 40px 0; }
/* fit tree: a sidebar that grows as the reader scrolls past `::: tree-step` markers
   (wide screens); narrow screens get inline snapshots instead */
.fit-tree { display: none; }
.ft-row { transition: opacity 0.4s; }
.ft-future { opacity: 0; }
.ft-past.ft-over { opacity: 0.5; }
.ft-new .ft-hl { fill: #eef4fc; }
.tree-inline { margin: 18px 0; }
/* EP + TP table: boxes around what TP cannot shrink, bracketed to their sum */
.tpfix-wrap { position: relative; }
.tpfix-lines { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; overflow: visible; }
.tpfix { display: inline-block; outline: 1.5px solid #c98500; background: rgba(237, 161, 0, 0.12);
         border-radius: 3px; padding: 0 4px; }
.dtable tr.tpfix-row td { border-bottom: 0; padding-top: 14px; padding-bottom: 8px; }
/* PP weight table: arrows from plain ZeRO-1's cells down to PP 8's */
.ppa-wrap { position: relative; }
.ppa-lines { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; overflow: visible; }
.ppa { display: inline-block; outline: 1.5px solid #2a78d6; background: rgba(42, 120, 214, 0.08);
       border-radius: 3px; padding: 0 4px; }
.tpfix-sum { display: inline-block; border: 1.5px solid #c98500; background: rgba(237, 161, 0, 0.12);
             border-radius: 6px; padding: 2px 10px; font-size: 12px; color: var(--text-primary); }
"""

PLACEHOLDER = re.compile(r"^:::\s*(chart|table)\s+(\S+)\s*$", re.M)
FIGURE = re.compile(r"^:::\s*figure\s+(\S+)\s*$", re.M)
# `::: tree-step <step> [snapshot]` switches the fit tree to <step> as the reader
# scrolls past it (snapshot: also an inline copy for narrow screens);
# `::: tree-end` hides the tree again
TREE_STEP = re.compile(r"^:::\s*tree-step\s+(\S+)(\s+snapshot)?\s*$", re.M)
TREE_END = re.compile(r"^:::\s*tree-end\s*$", re.M)


SECTION_KEY = re.compile(r"^(?:\d+[a-z]?_|appendix_|zz_)")
REF = re.compile(r"\[\[([a-z0-9_]+)(?:\.(\d+(?:\.\d+)?))?\]\]")



def _figure_div(body: str) -> str:
    """A figure block; animated figures get a Replay button."""
    replay = '<button class="replay" type="button">&#8635; Replay</button>' if 'class="anim"' in body else ""
    return f'\n<div class="figure">{replay}{body}</div>\n'

def section_numbers(files: list[Path]) -> dict[str, str]:
    """File key (stem without its order prefix) -> section label: the first
    file is the title (unnumbered), appendix_* files get letters, zz_* files
    (closing sections such as the thanks, sorted last) are unnumbered, the rest
    1, 2, ..."""
    labels, n, a = {}, 0, 0
    for i, p in enumerate(files):
        key = SECTION_KEY.sub("", p.stem)
        if i == 0:
            labels[key] = ""
        elif p.stem.startswith("zz_"):
            labels[key] = ""
        elif p.stem.startswith("appendix_"):
            labels[key] = f"Appendix {chr(ord('A') + a)}"
            a += 1
        else:
            n += 1
            labels[key] = str(n)
    return labels


SMALL_WORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "but",
    "nor",
    "for",
    "so",
    "yet",
    "as",
    "at",
    "by",
    "in",
    "of",
    "on",
    "to",
    "up",
    "via",
    "vs",
    "per",
    "from",
    "into",
    "with",
    "over",
    "than",
}


def title_case(text: str) -> str:
    """Capitalize each word except short prepositions, articles and
    conjunctions (unless first or last); words already containing a capital
    or digit (KDA, GB200, 192) are left as written."""
    words = text.split(" ")
    out = []
    for i, w in enumerate(words):
        core = w.strip("()[],:;.?!\"'")
        if not core or any(c.isupper() or c.isdigit() for c in core):
            out.append(w)
        elif core.lower() in SMALL_WORDS and 0 < i < len(words) - 1:
            out.append(w.lower())
        else:
            j = w.index(core[0])
            out.append(w[:j] + w[j].upper() + w[j + 1 :])
    return " ".join(out)


def number_headings(body: str, key: str, label: str) -> tuple[str, str]:
    """Prefix the file's '#' heading with its number, its '##' headings with
    number.sub, its '###' headings with number.sub.subsub and its '####'
    headings one level further; returns the body
    and the section title (for the contents)."""
    title, sub, subsub, sub3, out = "", 0, 0, 0, []
    for line in body.split("\n"):
        if line.startswith("# ") and not title:
            title = title_case(line[2:].strip())
            head = (
                f"{label}. {title}"
                if label and not label.startswith("Appendix")
                else (f"{label}: {title}" if label else title)
            )
            line = f'<h1 id="sec-{key}">{html.escape(head)}</h1>'
        elif line.startswith("## ") and label:
            sub += 1
            num = (
                f"{label}.{sub}"
                if not label.startswith("Appendix")
                else f"{label[-1]}.{sub}"
            )
            line = f'<h2 id="sec-{key}-{sub}">{html.escape(num + " " + title_case(line[3:].strip()))}</h2>'
            subsub = 0
        elif line.startswith("### ") and label and not label.startswith("Appendix") and sub:
            subsub += 1
            sub3 = 0
            num = f"{label}.{sub}.{subsub}"
            line = f'<h3 id="sec-{key}-{sub}-{subsub}">{html.escape(num + " " + title_case(line[4:].strip()))}</h3>'
        elif line.startswith("#### ") and label and not label.startswith("Appendix") and subsub:
            sub3 += 1
            num = f"{label}.{sub}.{subsub}.{sub3}"
            line = (f'<h4 id="sec-{key}-{sub}-{subsub}-{sub3}">'
                    f'{html.escape(num + " " + title_case(line[5:].strip()))}</h4>')
        out.append(line)
    return "\n".join(out), title


def resolve_refs(body: str, labels: dict[str, str], as_html: bool = False) -> str:
    """[[memory]] -> a link 'Section 3'; [[memory.2]] -> 'Section 3.2';
    [[memory.2.1]] -> 'Section 3.2.1'. as_html: emit <a> tags (inside figures,
    which markdown does not touch) instead of markdown links."""

    def ref(m):
        key, sub = m.group(1), m.group(2)
        if key not in labels:
            return f"**[unknown section: {key}]**"
        lab = labels[key]
        word = lab if lab.startswith("Appendix") else f"Section {lab}"
        if sub:
            word += f".{sub}"
        href = f"#sec-{key}{'-' + sub.replace('.', '-') if sub else ''}"
        return f'<a href="{href}">{word}</a>' if as_html else f"[{word}]({href})"

    return REF.sub(ref, body)


RULE_LABEL = "Nugget"
BOXES = {"> RULE:": "rule", "> INSIGHT:": "rule", "> NUGGET:": "rule", "> NOTE:": "note", "> CAVEAT:": "caveat"}
BOX_LABELS = {"rule": RULE_LABEL, "note": "Side note", "caveat": "Caveat"}


def rule_boxes(body: str, key: str, insights: list[tuple[str, str, str]]) -> str:
    """A blockquote starting with '> INSIGHT:' (or '> RULE:') becomes a highlighted
    insight box, also collected for the insights appendix; '> NOTE:' becomes a
    side note; '> CAVEAT:' becomes a red caveat box."""
    lines, out, i, n = body.split("\n"), [], 0, 0
    while i < len(lines):
        kind = next((v for k, v in BOXES.items() if lines[i].startswith(k)), None)
        if kind:
            block = [lines[i].split(":", 1)[1].strip()]
            i += 1
            while i < len(lines) and lines[i].startswith(">"):
                block.append(lines[i][1:].strip())
                i += 1
            inner = markdown.markdown(" ".join(block))
            attr = ""
            if kind == "rule":
                n += 1
                anchor = f"insight-{key}-{n}"
                attr = f' id="{anchor}"'
                insights.append((key, anchor, inner))
            out.append(
                f'\n<div class="{kind}"{attr}><div class="{kind}-label">{BOX_LABELS[kind]}</div>{inner}</div>\n'
            )
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out)


INSIGHTS_MARK = "<!-- insights list -->"


def insights_list(insights: list[tuple[str, str, str]], labels: dict[str, str]) -> str:
    """Every insight box in reading order, each linked back to where it appears."""
    items = []
    for key, anchor, inner in insights:
        lab = labels[key]
        where = lab if lab.startswith("Appendix") else f"Section {lab}"
        text = inner.removeprefix("<p>").removesuffix("</p>")
        items.append(f'<li>{text} <a href="#{anchor}">({where})</a></li>')
    return f'<ol class="insights">{"".join(items)}</ol>'


def render_section(
    text: str, key: str, labels: dict[str, str], insights: list[tuple[str, str, str]]
) -> tuple[str, str]:
    body, _, notes = text.partition("\n## Notes")
    body = re.sub(r"<!--.*?-->\s*", "", body, flags=re.S)  # authoring comments stay out of the page
    body, title = number_headings(body, key, labels[key])
    body = resolve_refs(body, labels)
    body = rule_boxes(body, key, insights)
    body = re.sub(r"^:::\s*insights\s*$", INSIGHTS_MARK, body, flags=re.M)
    # figures are raw HTML blocks, so markdown leaves them alone
    body = FIGURE.sub(
        lambda m: _figure_div(resolve_refs(blog_figures.FIGURES[m.group(1)](), labels, as_html=True))
        if m.group(1) in blog_figures.FIGURES
        else f'<div class="placeholder">figure: {m.group(1)} (unknown)</div>',
        body,
    )
    body = TREE_STEP.sub(
        lambda m: f'\n<div class="tree-step" data-step="{m.group(1)}"></div>\n'
        + (f'<div class="figure tree-inline">{blog_figures.fit_tree(m.group(1))}</div>\n' if m.group(2) else ""),
        body,
    )
    body = TREE_END.sub('\n<div class="tree-end"></div>\n', body)
    body = PLACEHOLDER.sub(
        lambda m: f'<div class="placeholder">{m.group(1)}: {html.escape(m.group(2))} (to come)</div>',
        body,
    )
    out = markdown.markdown(body, extensions=["tables", "fenced_code", "sane_lists"])
    notes = notes.strip()
    if notes:
        out += (
            '<div class="notes"><div class="notes-label">Author notes (not published)</div>'
            + markdown.markdown(
                resolve_refs(notes, labels), extensions=["tables", "sane_lists"]
            )
            + "</div>"
        )
    return out, title


def build() -> None:
    importlib.reload(blog_figures)  # pick up figure edits in --watch mode
    files = sorted(p for p in BLOG.glob("*.md") if p.name not in ("README.md", "TODO.md"))
    labels = section_numbers(files)
    insights: list[tuple[str, str, str]] = []
    rendered = [
        (
            SECTION_KEY.sub("", p.stem),
            *render_section(p.read_text(), SECTION_KEY.sub("", p.stem), labels, insights),
        )
        for p in files
    ]
    rendered = [(k, h.replace(INSIGHTS_MARK, insights_list(insights, labels)), t) for k, h, t in rendered]
    words = {SECTION_KEY.sub("", p.stem): len(re.sub(r"^:::.*$", "", p.read_text().split("\n## Notes")[0],
                                                     flags=re.M).split()) for p in files}
    mins_of = lambda k: max(1, round(words.get(k, 0) / 230))
    toc = "".join(
        f'<li><a href="#sec-{k}">{html.escape((labels[k] + (": " if labels[k].startswith("Appendix") else ". ") if labels[k] else "") + t)}</a>'
        + (f' <span class="toc-min">{mins_of(k)} min</span>' if labels[k] and mins_of(k) >= 2 else "") + "</li>"
        for k, _, t in rendered[1:]
    )
    # blog/TODO.md: the author's to-do list, shown at the very top as notes (never published)
    todo = BLOG / "TODO.md"
    todo_html = ""
    if todo.exists():
        items = markdown.markdown(todo.read_text().split("\n", 1)[1]) if "\n" in todo.read_text() else ""
        todo_html = ('<div class="notes"><div class="notes-label">Author to-dos (not published)</div>'
                     f'{items}</div>')
    parts = [
        todo_html + rendered[0][1],
        f'<nav class="toc" id="toc"><div class="notes-label">Contents</div><ol>{toc}</ol></nav>',
    ]

    def meta(k: str, body: str) -> str:
        # under each section heading: reading time (about 230 words a minute) and a link back up
        # no reading time for unnumbered sections (thanks) or ones under 2 minutes
        read = f"{mins_of(k)} min read &middot; " if labels[k] and mins_of(k) >= 2 else ""
        line = f'<div class="sec-meta">{read}<a href="#toc">&#8593; Contents</a></div>'
        return re.sub(r"(<h1 [^>]*>.*?</h1>)", lambda m: m.group(1) + line, body, count=1, flags=re.S)

    rendered = [rendered[0]] + [(k, meta(k, h), t) for k, h, t in rendered[1:]]

    def collapse(k: str, body: str) -> str:
        # appendices start collapsed: the heading is the summary
        if not labels[k].startswith("Appendix"):
            return body
        m = re.search(r"<h1 [^>]*>.*?</h1>", body, flags=re.S)
        if not m:
            return body
        return (f'<details class="appendix"><summary>{m.group(0)}</summary>'
                f'{body[:m.start()]}{body[m.end():]}</details>')

    parts += [collapse(k, h) for k, h, _ in rendered[1:]]
    sections = '\n<hr class="section-sep">\n'.join(parts)
    tree = (f'<aside class="fit-tree" aria-hidden="true">{blog_figures.fit_tree()}</aside>'
            if 'class="tree-step"' in sections else "")
    OUT.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>What Is the Fastest Way to Train Kimi K3 on 512 GB300s?</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:ital,wght@0,400;0,600;0,700;1,400;1,600&display=swap">
<style>
{PAGE_CSS}
{EXTRA_CSS}
</style>
</head>
<body>
<div class="viz-root"><div class="wrap"><div class="blog">
<div class="ctx-toggle">Charts at <button data-ctx="8K" class="on">8K</button><button data-ctx="long">64K</button></div>
{sections}
{tree}
<p class="foot">Draft built {time.strftime("%Y-%m-%d %H:%M")} by scripts/memory_study/kimi_k3_blog.py from blog/*.md.</p>
</div></div></div>
<a id="to-top" href="#toc" hidden>&#8593; Contents</a>
<script>
// back-to-contents button: shown once the contents have scrolled out of view
{{
  const toc = document.getElementById("toc"), btn = document.getElementById("to-top");
  if (toc && btn) new IntersectionObserver(es => {{ btn.hidden = es[0].isIntersecting || es[0].boundingClientRect.top > 0; }})
    .observe(toc);
}}
// ZeRO stepper: change the pieces at the old scale, then zoom the axis to the new total
for (const box of document.querySelectorAll(".zstep")) {{
  const D = JSON.parse(box.dataset.steps), bar = box.querySelector(".zs-bar"), axis = box.querySelector(".zs-axis");
  const gpuLine = box.querySelector(".zs-gpu"), gpus = box.querySelector(".zs-gpus");
  const segs = D.colors.map(c => {{ const d = document.createElement("div"); d.className = "zs-seg";
    d.style.background = c; bar.append(d); return d; }});
  const fmt = gb => gb >= 1000 ? (gb / 1000).toFixed(gb >= 10000 ? 1 : 2) + " TB" : gb.toFixed(gb >= 100 ? 0 : 1) + " GB";
  const tick = v => v === 0 ? "0" : v >= 1000 ? +(v / 1000).toFixed(1) + " TB" : +v.toFixed(0) + " GB";
  let scale = 0, cur = 0, n = 512, timer = null;
  const partsOf = (i, n) => {{  // at ZeRO-3, n GPUs share the persistent state (n = 0: infinitely many)
    const p = D.steps[i].parts.slice();
    if (i === 3) for (const k of [0, 1, 2]) p[k] = n ? p[k] * 512 / n : 0;
    return p;
  }};
  const niceMax = t => {{ const m = Math.max(t, D.gpu) * 1.08, e = Math.pow(10, Math.floor(Math.log10(m)));
    return Math.ceil(m / e * 2) / 2 * e; }};
  const drawAxis = () => {{
    const e = Math.pow(10, Math.floor(Math.log10(scale))), step = scale / e > 5 ? e : e / 2;
    axis.innerHTML = "";
    for (let v = 0; v <= scale + 1e-9; v += step) {{
      const s = document.createElement("span"); s.style.left = (100 * v / scale) + "%"; s.textContent = tick(v);
      axis.append(s);
    }}
  }};
  const paint = p => {{
    p.forEach((v, k) => {{ segs[k].style.width = (100 * v / scale) + "%"; segs[k].title = D.names[k] + ": " + fmt(v);
      segs[k].classList.toggle("zero", v < 1e-6); }});
    gpuLine.style.left = (100 * D.gpu / scale) + "%";
    box.querySelectorAll(".zs-val").forEach(b => b.textContent = " " + fmt(p[+b.dataset.k]));
    const t = p.reduce((a, b) => a + b, 0);
    box.querySelector(".zs-total").textContent = fmt(t) + " per GPU";
    return t;
  }};
  const show = (i, nn) => {{
    clearTimeout(timer); cur = i; n = nn;
    const p = partsOf(i, n), t = p.reduce((a, b) => a + b, 0);
    box.querySelector(".zs-caption").textContent = i === 3 && n !== 512
      ? (n ? n.toLocaleString() + " GPUs: " : "Infinitely many GPUs: ") + "the persistent state keeps shrinking, but the working set stays, above one GPU."
      : D.steps[i].caption;
    gpus.hidden = i !== 3;
    if (!scale) {{ scale = niceMax(t); drawAxis(); paint(p); return; }}
    paint(p);                                   // phase 1: the pieces change at the old scale
    const target = i === 3 ? niceMax(partsOf(3, 512).reduce((a, b) => a + b, 0)) : niceMax(t);
    if (Math.abs(target - scale) / scale > 0.01)
      timer = setTimeout(() => {{ scale = target; drawAxis(); paint(p); }}, 750);  // phase 2: zoom
  }};
  for (const b of box.querySelectorAll(".zs-step")) b.addEventListener("click", () => {{
    for (const x of box.querySelectorAll(".zs-step")) x.classList.toggle("on", x === b);
    for (const x of box.querySelectorAll(".zs-n")) x.classList.toggle("on", x.dataset.n === "512");
    show(+b.dataset.i, 512);
  }});
  for (const b of box.querySelectorAll(".zs-n")) b.addEventListener("click", () => {{
    for (const x of box.querySelectorAll(".zs-n")) x.classList.toggle("on", x === b);
    show(3, +b.dataset.n);
  }});
  show(0, 512);
}}
// PP rank explorers: one panel per PP degree (and schedule, when the figure has one)
for (const box of document.querySelectorAll(".pr-explorer")) {{
  const sel = {{}};
  for (const b of box.querySelectorAll(".pr-btn.on")) for (const k in b.dataset) sel[k] = b.dataset[k];
  const update = () => {{
    let any = false;
    for (const p of box.querySelectorAll(".pr-panel")) {{
      p.hidden = !Object.keys(sel).every(k => p.dataset[k] === undefined || p.dataset[k] === sel[k]);
      any = any || !p.hidden;
    }}
    for (const b of box.querySelectorAll(".pr-btn")) {{
      const k = Object.keys(b.dataset)[0], trial = {{...sel, [k]: b.dataset[k]}};
      b.disabled = ![...box.querySelectorAll(".pr-panel")].some(p =>
        Object.keys(trial).every(kk => p.dataset[kk] === undefined || p.dataset[kk] === trial[kk]));
    }}
  }};
  for (const b of box.querySelectorAll(".pr-btn")) b.addEventListener("click", () => {{
    const k = Object.keys(b.dataset)[0];
    sel[k] = b.dataset[k];
    for (const x of box.querySelectorAll(".pr-btn")) if (Object.keys(x.dataset)[0] === k) x.classList.toggle("on", x === b);
    update();
  }});
  update();
}}
// collapsed appendix: open it when a link (or the page URL) points inside it
const openFor = id => {{
  const el = id && document.getElementById(id);
  const d = el && el.closest("details.appendix");
  if (d && !d.open) d.open = true;
  if (el) el.scrollIntoView();
}};
for (const a of document.querySelectorAll('a[href^="#"]'))
  a.addEventListener("click", () => openFor(a.getAttribute("href").slice(1)));
window.addEventListener("hashchange", () => openFor(location.hash.slice(1)));
if (location.hash) openFor(location.hash.slice(1));
// animations: play a fixed number of times once scrolled into view; Replay restarts
for (const svg of document.querySelectorAll("svg.anim")) {{
  svg.pauseAnimations();
  svg.setCurrentTime(0);
  const play = () => {{ svg.setCurrentTime(0); svg.unpauseAnimations(); }};
  new IntersectionObserver((entries, obs) => {{
    if (entries.some(e => e.isIntersecting)) {{ play(); obs.disconnect(); }}
  }}, {{threshold: 0.5}}).observe(svg);
  svg.parentElement.querySelector(".replay")?.addEventListener("click", play);
}}
// context toggle: show each context-dependent chart at the selected context
for (const btn of document.querySelectorAll(".ctx-toggle button"))
  btn.addEventListener("click", () => {{
    for (const b of document.querySelectorAll(".ctx-toggle button")) b.classList.toggle("on", b === btn);
    for (const f of document.querySelectorAll(".ctx-fig")) f.hidden = f.dataset.ctx !== btn.dataset.ctx;
  }});
// fit tree: the step is the last marker above the middle of the screen; rows of
// later steps stay hidden, the current step's rows are highlighted
const treeBox = document.querySelector(".fit-tree");
if (treeBox) {{
  const order = {json.dumps(blog_figures.TREE_STEPS)};
  // steps and ends in document order; the tree shows while the last one passed is a step
  const marks = [...document.querySelectorAll(".tree-step, .tree-end")];
  const markers = marks.filter(m => m.classList.contains("tree-step"));
  const update = () => {{
    const mid = window.innerHeight * 0.5;
    const passedAll = marks.filter(m => m.getBoundingClientRect().top < mid);
    const last = passedAll[passedAll.length - 1];
    treeBox.classList.toggle("on", !!last && last.classList.contains("tree-step"));
    const passed = markers.filter(m => m.getBoundingClientRect().top < mid);
    if (!passed.length) return;
    const cur = order.indexOf(passed[passed.length - 1].dataset.step);
    for (const row of treeBox.querySelectorAll(".ft-row")) {{
      const k = order.indexOf(row.dataset.step);
      row.classList.toggle("ft-future", k > cur);
      row.classList.toggle("ft-new", k === cur);
      row.classList.toggle("ft-past", k < cur);
    }}
  }};
  let queued = false;
  window.addEventListener("scroll", () => {{
    if (!queued) {{ queued = true; requestAnimationFrame(() => {{ queued = false; update(); }}); }}
  }});
  update();
}}
// EP + TP table: a bracket from each boxed part down to its group's sum
const drawBrackets = () => {{
  for (const wrap of document.querySelectorAll(".tpfix-wrap")) {{
    const svg = wrap.querySelector(".tpfix-lines"), base = wrap.getBoundingClientRect();
    if (!base.width) continue;  // hidden (other context)
    let paths = "";
    for (const sum of wrap.querySelectorAll(".tpfix-sum")) {{
      const s = sum.getBoundingClientRect(), y = s.top - base.top - 7, sx = s.left + s.width / 2 - base.left;
      const xs = [sx];
      for (const box of wrap.querySelectorAll(`.tpfix[data-g="${{sum.dataset.g}}"]`)) {{
        const b = box.getBoundingClientRect(), x = b.left + b.width / 2 - base.left;
        xs.push(x);
        paths += `M${{x}} ${{b.bottom - base.top + 1}} V${{y}} `;
      }}
      paths += `M${{Math.min(...xs)}} ${{y}} H${{Math.max(...xs)}} M${{sx}} ${{y}} V${{s.top - base.top}} `;
    }}
    svg.innerHTML = `<path d="${{paths}}" fill="none" stroke="#c98500" stroke-width="1.5"/>`;
  }}
}};
drawBrackets();
window.addEventListener("resize", drawBrackets);
// PP weight table: an elbow arrow down each column's left margin, from the
// "from" box to the "to" box, labeled at its head
const drawArrows = () => {{
  for (const wrap of document.querySelectorAll(".ppa-wrap")) {{
    const svg = wrap.querySelector(".ppa-lines"), base = wrap.getBoundingClientRect();
    if (!base.width) continue;
    let out = '<defs><marker id="ppa-head" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">'
            + '<path d="M0 0 L8 4 L0 8 z" fill="#2a78d6"/></marker></defs>';
    for (const from of wrap.querySelectorAll('.ppa[data-role="from"]')) {{
      const to = wrap.querySelector(`.ppa[data-role="to"][data-g="${{from.dataset.g}}"]`);
      if (!to) continue;
      const a = from.getBoundingClientRect(), b = to.getBoundingClientRect();
      const x = from.closest("td").getBoundingClientRect().left - base.left + 5;  // the column's left edge
      const y0 = a.top + a.height / 2 - base.top, y1 = b.top + b.height / 2 - base.top;
      out += `<path d="M${{a.left - base.left - 2}} ${{y0}} H${{x}} V${{y1}} H${{b.left - base.left - 3}}" fill="none" `
           + 'stroke="#2a78d6" stroke-width="1.5" marker-end="url(#ppa-head)"/>';
      out += `<text x="${{x - 4}}" y="${{(y0 + y1) / 2 + 4}}" text-anchor="end" font-size="11" font-weight="600" `
           + `fill="#2a78d6" stroke="#f9f9f7" stroke-width="3" paint-order="stroke">${{to.dataset.label}}</text>`;
    }}
    svg.innerHTML = out;
  }}
}};
drawArrows();
window.addEventListener("resize", drawArrows);
for (const btn of document.querySelectorAll(".ctx-toggle button")) btn.addEventListener("click", drawBrackets);
// ranking chart: hover tooltip and filters (FSDP rows follow the family filter only)
const tip = document.createElement("div");
tip.id = "rk-tip"; tip.hidden = true; document.body.append(tip);
// click a row to pin its breakdown (it stays, scrolls with the page, ignores hover); Unpin, Esc,
// or clicking the row again releases it
let pinned = null;
const place = (row, e) => {{
  const r = row.getBoundingClientRect(), x = e && e.clientX ? e.clientX : r.left + r.width / 2;
  const left = Math.min(x + 16, window.innerWidth - tip.offsetWidth - 8);
  const top = r.bottom + 6 + tip.offsetHeight > window.innerHeight ? r.top - tip.offsetHeight - 6 : r.bottom + 6;
  const dx = pinned ? window.scrollX : 0, dy = pinned ? window.scrollY : 0;  // pinned: page coordinates
  tip.style.left = (left + dx) + "px"; tip.style.top = (top + dy) + "px";
}};
const unpin = () => {{
  if (!pinned) return;
  pinned.classList.remove("rk-pinned"); pinned = null;
  tip.classList.remove("pinned"); tip.hidden = true;
}};
const pin = (row, e) => {{
  if (pinned) pinned.classList.remove("rk-pinned");
  pinned = row; row.classList.add("rk-pinned");
  tip.innerHTML = '<button class="rk-unpin" type="button">&#10005; Unpin</button>' + row.dataset.tip;
  tip.classList.add("pinned"); tip.hidden = false;
  tip.querySelector(".rk-unpin").addEventListener("click", unpin);
  place(row, e);
}};
document.addEventListener("keydown", e => {{ if (e.key === "Escape") unpin(); }});
for (const row of document.querySelectorAll(".rk-row[data-tip]")) {{
  const show = e => {{
    if (pinned) return;
    tip.innerHTML = row.dataset.tip; tip.hidden = false;
    place(row, e);
  }};
  const hide = () => {{ if (!pinned) tip.hidden = true; }};
  row.addEventListener("mousemove", show); row.addEventListener("focus", () => show());
  row.addEventListener("mouseleave", hide); row.addEventListener("blur", hide);
  row.addEventListener("click", e => pinned === row ? unpin() : pin(row, e));
  row.addEventListener("keydown", e => {{
    if (e.key === "Enter" || e.key === " ") {{ e.preventDefault(); pinned === row ? unpin() : pin(row); }}
  }});
}}
// sort ascending, the biggest last; both contexts' charts follow the same choice
for (const btn of document.querySelectorAll(".rk-sort"))
  btn.addEventListener("click", () => {{
    const key = btn.dataset.sort;
    for (const b of document.querySelectorAll(".rk-sort")) b.classList.toggle("on", b.dataset.sort === key);
    for (const box of document.querySelectorAll(".rk-rows")) {{
      const rows = [...box.children];
      rows.sort((a, b) => (parseFloat(a.dataset[key]) - parseFloat(b.dataset[key]))
                          || parseFloat(a.dataset.step) - parseFloat(b.dataset.step));
      for (const r of rows) box.append(r);
    }}
  }});
const rkOn = (key, val) => document.querySelector(`.rk-chip[data-key="${{key}}"][data-val="${{val}}"]`).classList.contains("on");
const rkApply = () => {{
  for (const row of document.querySelectorAll(".rk-row[data-fam]"))
    row.hidden = !rkOn("fam", row.dataset.fam) ||
      (row.dataset.v !== "0" && !rkOn("v", row.dataset.v));
}};
const rkSet = (key, val, on) => {{
  for (const c of document.querySelectorAll(`.rk-chip[data-key="${{key}}"][data-val="${{val}}"]`)) {{
    c.classList.toggle("on", on); c.setAttribute("aria-pressed", on);
  }}
}};
const famVals = [...new Set([...document.querySelectorAll('.rk-chip[data-key="fam"]')]
  .map(c => c.dataset.val).filter(v => v !== "*"))];
for (const chip of document.querySelectorAll(".rk-chip"))
  chip.addEventListener("click", () => {{
    const key = chip.dataset.key, val = chip.dataset.val;
    if (key === "fam") {{
      // Family selects: a click shows only that family; clicking it again, or All, shows every family
      const solo = val !== "*" && !(rkOn("fam", val) && famVals.filter(v => rkOn("fam", v)).length === 1);
      for (const v of famVals) rkSet("fam", v, !solo || v === val);
      rkSet("fam", "*", !solo);
    }} else {{
      rkSet(key, val, !chip.classList.contains("on"));  // Schedule toggles
    }}
    rkApply();
  }});
</script>
</body>
</html>
"""
    )
    print(f"Wrote {OUT}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--watch", action="store_true", help="rebuild whenever a blog/*.md file changes"
    )
    parser.add_argument(
        "--blog",
        type=Path,
        default=None,
        help="after each build, import the page into this Hugo blog repo's page "
        "bundle (e.g. ~/local/blog), so its local preview stays current; "
        "publishing (commit, push) stays a separate step, see the repo's AGENTS.md",
    )
    args = parser.parse_args()

    def build_and_import() -> None:
        build()
        if args.blog:
            blog = args.blog.expanduser()
            subprocess.run(
                [sys.executable, str(blog / "scripts" / "import_article.py"), str(OUT),
                 str(blog / "content" / "posts" / "kimi-k3-roofline")],
                check=True,
            )

    build_and_import()
    if args.watch:
        seen = {}
        me = Path(__file__).resolve()
        # the builder and the modules the figures import: restart on any change,
        # so no stale module survives
        code = [me, HERE / "blog_figures.py", HERE / "kimi_k3_step_time.py"]
        started = [p.stat().st_mtime for p in code]
        while True:
            if [p.stat().st_mtime for p in code] != started:
                os.execv(sys.executable, [sys.executable, str(me), *sys.argv[1:]])
            now = {p: p.stat().st_mtime for p in BLOG.glob("*.md")}
            if seen and now != seen:
                build_and_import()
            seen = now
            time.sleep(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
