# Kimi K3 on 512 GB300s -- blog drafts

**Published.** The article is live at
https://anijain2305.github.io/posts/kimi-k3-roofline/. These files stay the
source of truth; `kimi_k3_blog.py --blog ~/local/blog` (or `--watch --blog
~/local/blog`) regenerates the page and imports it into the Hugo repo's page
bundle. Publishing (lastmod, errata, build check, commit, push, verify) follows
`~/local/blog/AGENTS.md`. Author notes (`## Notes`) are dropped on import.

One file per section of the blog, in reading order. Write freely; the drafts
below are a starting point and will be revised as round two goes deeper.

Conventions (for when these files get built into the page):

- `{{name}}` -- a number that will come from the model or a benchmark (for now
  most numbers are written out literally, with their source in brackets).
- `::: chart <name>` / `::: table <name>` -- where an interactive chart or table
  from the current pages goes.
- `> TODO:` -- open questions or measurements still needed.
- Sections are numbered automatically at build time (don't type numbers in
  headings). Refer to another section by its file name without the order
  prefix: `[[weights]]` -> "Section 2", `[[weights.2]]` -> "Section 2.2" (a link).
- Headings are title-cased at build time (small words stay lowercase;
  acronyms and numbers are left as written).
- `::: figure <name>` -- an SVG figure from ../blog_figures.py.
- `> NUGGET: ...` (a blockquote, may span lines) -- a highlighted "Nugget" box:
  a short conceptual takeaway worth internalizing for any roofline exercise.
- `> CAVEAT: ...` -- a red caveat box (a limitation or deliberate choice the
  reader should keep in mind).
- `## Notes` at the end of each file -- scratch space, not published.

Files:

| File | Section |
|---|---|
| 00_intro.md | Why this study; the playbook in four steps |
| 01_setup.md | Setup: Kimi K3 at a glance (attention, MoE, attention residuals, parameter split), the cluster and the training run |
| 02_weights.md | Fitting the weights: the memory footprint, sharding persistent state with ZeRO/FSDP, EP, TP and PP |
| 03_activations.md | Fitting the activations: their size, remat and offload, CP/TP, PP schedules, which configs fit in one GPU |
| 04_latency.md | The latency model: compute (measured compute-bound ops, roofline-style memory-bound ops), communication (links, collectives, overlap), pipelines (hops, schedules) and how they combine into one step time |
| 05_ranking.md | The ranking, and why: FSDP vs PP, PP 8 vs PP 16, interleaving, transports, overlapped TP / CP |
| 06_closing.md | Closing thoughts: the takeaway, and the playbook |
| appendix_methodology.md | How each number was obtained |
