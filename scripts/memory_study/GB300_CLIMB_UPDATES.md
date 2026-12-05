# Blog updates from the 512-GB300 climb

Running note: what Shuhua Yu's 512-GB300 Kimi K3 climb ("Kimi K3 on 512 GB300: Experiments (4K to 1M)", 67
full-scale runs, 56 completed) teaches that the post does not yet say. Scope:
GB300 and Kimi K3 only. One entry per finding, grouped by post section, each
with the evidence (doc section or run) and the proposed change. Nothing here
is edited into the post until agreed.

Status tags: [proposed] not yet agreed, [agreed] to do, [done] in the post,
[dropped] decided against.

## Plan for sections 2 and 3 [proposed]

Sections 2 and 3 are the memory half of the model. Their changes come down
to one job: a memory fit that matches the climb's measured peaks, OOMs and
host use. Then the prose and figures follow from it. The fits feed the
ranking, so section 5's numbers move too; regenerate them after the section 4
review, not before.

### Decisions needed first

- D1. Contexts. [decided 2026-12-04: 8K and 64K] The post teaches at 8K (speed) and 32K (memory), 16.78M
  tokens/update. The climb measured 8K (6 runs, 16.78M) but never 32K; its
  long-context data is 64K, 256K and 1M at 33.55M. Recommendation: keep 8K,
  replace 32K with 64K (11 runs, PP + CP, the richest memory story). Option:
  move everything to the climb's 33.55M setting.
- D2. One model. The post's figures come from `scripts/memory_study`
  (`blog_figures.py`); the playbook (`experiments/training_playbook`) is a
  separate copy that reproduces them. Recommendation: make the changes once,
  in the playbook, and have the affected figures read from it. The
  alternative is changing both.

### Step 0: measurements (local GB300, one node, no MAST)

- 0a. DistMuon Newton-Schulz scratch: peak over the optimizer step on one
  GPU, for the stage shapes we use (eager and with a CUDA-graphed
  forward-backward holding its pool). Feeds 2.2.
- 0b. Non-PyTorch memory: NCCL buffers and CUDA context per communicator on 4
  GPUs, to turn the climb's 20 / 48 GiB into a per-layout formula (number of
  communicators, all-to-all buffers). Fallback: take the climb's numbers as
  constants. Feeds 2.1.
- 0c. 8K offload ramp: offload a few 8K layers on one GPU, 12+ updates, and
  check whether throughput ramps (pinned-host allocation, block rounding).
  Decides whether 3.1 is a model term or a bug to fix (it may tie into the
  host allocator side project). Feeds 3.1.
- 0d. Dist-MoE sizes vs tokens per rank (saved inputs, fixed buffer), one
  GPU, to check the climb's 1.03 GiB per layer and 40.8 GiB at 32K tokens per rank.
  Feeds 3.2.

### Step 1: memory model (playbook)

1. Budget: 276.6 GiB usable minus non-PyTorch memory (0b); host budget
   205 GiB per GPU with pinned-block rounding (2.1, 3.1).
2. Optimizer scratch with CUDA-graph pool semantics (2.2, 0a).
3. Activation inventory split: attention projections / core attention /
   Ulysses all-to-all buffers; Dist-MoE saved inputs as an offloadable item;
   Dist-MoE fixed buffer scaling with tokens per rank (3.2, 3.4).
4. Per-layer greedy over `LayerPolicy`: steps priced per layer by cost per
   byte and by lifetime (late and chunk-last layers are cheaper to keep);
   chunk-last never offloaded; buy-back per layer instead of the Dist-MoE
   buffer (3.1, 3.3).
5. Fit every PP stage, with the MLA-balanced split; per-stage policies
   (3.5). Recheck the interleaved model against 8K VPP4 OOM and 64K VPP4.
6. Offload efficiency: a calibrated penalty from 4K (0.44 vs 0.49 of
   ceiling); the 8K ramp per 0c.
7. TP constraints: TP4/TP8 keep KDA `beta` in bf16; DistMuon TP needs PR
   #5678 (2.3).

### Step 2: validate the fit against the climb

- Data: every peak the doc reports (per stage where given), every HBM and
  host OOM, every fake dry run (PyTorch peak and host RSS), about 40 points.
- Target: within 10 GiB of measured peaks, and every measured OOM / fit
  called correctly. Add this as a memory table in `validate_runs`.
- Then rerun the config search with the trusted fit (it replaces the
  shape-matching filter).

### Step 3: post text and figures

- Section 2:
  - A non-PyTorch row and the smaller budget line in zero-table,
    zero-ep-table, ep-tp-table and pp-weight-table.
  - An optimizer scratch paragraph.
  - TP blockers and the measured TP2 tie (2.3).
  - The PP qualifier (2.4).
  - Confirmations as notes (2.5).
- Section 3:
  - Rework remat-offload-frontier (per-layer greedy, no buffer buy-back).
  - Qualify the offload nugget; add a host budget.
  - Dist-MoE saved-state offload in activations-distmoe.
  - Split attention into three steps.
  - Fit every stage; per-stage policies.
  - The CP limit sentence.
  - A dry-run methodology paragraph.
  - Regenerate fit-configs*.
- Cite climb runs as the evidence for each nugget, as the post already does
  with its own measurements.

### Order

D1, D2 -> step 0 (0a-0d can run in parallel on the 4 local GPUs) -> step 1
-> step 2 -> pause for section 4 and 5 review -> step 3 together with those
sections' changes, then one regeneration of the figures.

## Status (2026-12-04)

- Step 0b done: non-PyTorch memory measured and explained (NCCL connection
  buffers; the NCCL memory probes (scripts/memory_study/nccl_memory)). Model: CUDA context + 1.0 GiB per communicator +
  0.38 GiB per NVLink all-to-all peer + ~18 GiB Dist-MoE symmetric buffers
  (fit to the climb's 29 / 21.6 GiB with Dist-MoE).
- Steps 1 and 2 (memory model + validation) done in the playbook, commit
  1fad00b83 (`examples/kimi_k3/memory_model.py`, `calibrate_memory.py`):
  - Per-layer, per-PP-rank: weights per rank; live chunk-microbatches from
    PyTorch's own Interleaved 1F1B order; regions (core / attention
    projections / FFN linears) on GPU, host or recomputed; Ulysses buffers
    with MLA core; Dist-MoE saved state (offloadable) and buffers; backward
    working set; loss on the last rank; chunk-last layers kept on GPU.
  - Fit on 79 per-rank peaks of 23 real runs (4K-1M): mean abs error 3.3 GiB,
    max 11.5. Leave one context out: 1.0-7.1 GiB for 4K-256K; 1M must stay in
    the fit (it alone pins the working set).
  - Fit / OOM calls: 7 of 10 right. Misses: 8K VPP4 (12 GiB of extra CUDA
    graph pools the model lacks), a borderline 4K rows2 run (model ~10 GiB
    high at the ceiling), the 8K recipe C host OOM (host model lacks the
    process baseline and pinned-block rounding).
  - Findings used in the fit: TorchTitan's default layer split (embedding 1
    unit, norm + head 2) explains the stage-to-stage slope the climb's own
    model got wrong; PP4 stages need ~22% of their unsharded weights +
    gradients on top (reduction buffers); main's recipe (compiled fp32
    AttnRes) saves more than the model assumes (held out).
- Still open: optimizer scratch under CUDA graphs (2.2); host memory model
  (baseline, rounding); per-layer greedy in the search (step 1.4); the
  offload penalty (step 1.6); 8K offload ramp (0c); post text (step 3). D1
  decided: the post teaches at 8K and 64K (replacing 32K).
- The non-PyTorch row (2.1) is in the model (`non_pytorch_bytes`, used by
  `fits()`). TODO: count TorchTitan's actual process groups per layout
  instead of assuming 8; measure whether Dist-MoE's symmetric buffers bypass
  PyTorch's allocator (the ~18 GiB term is fit, not measured).
- Nugget candidate: on GB300 every NVLink all-to-all peer costs ~0.4 GiB of
  HBM in NCCL buffers (32 channels per peer), before any activation.

## Greedy search status (2026-12-04)

- Playbook `examples/kimi_k3/layer_greedy.py` (commits 8c466516d, 935c6e275):
  - Per layer: core attention, attention projections and FFN linears each go
    to GPU, host or recompute; Dist-MoE saved state to GPU or host.
  - Per PP rank: own budget (usable HBM - non-PyTorch - 10 GiB margin;
    160 GiB host).
  - Order: cheapest seconds per byte of peak freed first, the peak being the
    max over the schedule's live sets. Host conflicts evict the cheapest host
    items to recompute. Then a buy-back pass.
  - Offload rules: never the last layer without PP; with PP the chunk-last
    layer stays on GPU, or with microbatch prefetch it hides its reload.
- Check against the climb's hand-tuned policies (same model, same layout):
  greedy +1.7% to +3.3% at 4K-256K; 1M -1.9% (bound by the 160 GiB host
  budget; the climb ran at ~199 GiB per process). Within the model's error,
  so the claim is "at least as good", not "better".
- Search, TP <= 2:
  - 8K / 16.78M: 331 of 436 layouts fit. Top PP1 rows2 1,765, PP8 v2 1,721
    (the climb's 8K best layout, #2; measured 1,546 with the climb's
    no-offload policy), PP4 v2 1,704.
  - 64K / 33.55M: 225 of 416 fit. Top PP1 TP2 1,493 (unmeasured shape; the
    model favours TP over CP because KDA under CP costs 2-3x), then PP1 CP2
    1,380. The climb's A layout ranks #5 (1,350 vs 1,327 measured), its best
    layout #43 (1,278 vs 1,394 measured): the model still separates the two
    64K families by 5.6% where measurements tie.
  - 64K / 16.78M: same top layouts.
- Microbatch-prefetch offload (a PP feature that doesn't exist): 8K best PP
  layout +7.6% (1,721 -> 1,851, which would beat PP1), max +10.3% (PP8 v4);
  64K +0.3% (median +0.9%, 8 more layouts fit). Caveat: offload measured badly
  at 8K in the climb (12-update ramp), which the model doesn't capture.
- Open: the 8K offload ramp (0c) decides whether the 8K offload-heavy picks
  are real; the PP1 TP2 64K pick needs a dry run; host budget (160 GiB rule)
  is binding at 1M.

## Post at 32M tokens; greedy with and without offload (2026-12-04)

- Decision (user): both 8K and 64K at 33.55M tokens/update (post's "32M").
- Greedy fix: `best_plan` runs the greedy with and without offload and keeps
  the faster by the step model. Found when 8K PP8 v2 (16.78M) scored 1,756
  without offload vs 1,721 with it. TODO: make the greedy's offload price match
  the step model's.
- Climb policies vs greedy, same model (moe_capacity_ptrs=False): 4K +2.8%,
  16K +2.4%, 64K +3.3%, 256K +1.7%, 1M -1.9% (climb's 1M policy breaks the
  160 GiB host cap). Inside the model's error: "as good as hand-tuned".
- Picks don't depend on the Dist-MoE fix: 8K PP1 rows2 1,765 -> 1,752 without
  it, 64K PP1 TP2 1,493 -> 1,472.
- Model vs measured at the 8K climb layout without offload: 1,756 vs 1,546
  (+14%, 16.78M): the latency model is high at 8K.
- Search at 33.55M, TP <= 2:
  - 8K: 331 of 436 fit. Top PP8 v4 1,860 and PP8 v2 1,858 (the climb's 8K
    layout, #2), PP4 v4 1,822, all without offload; PP1 rows2 1,805 (#7, 160
    GiB host). So the 8K ramp question no longer decides the top picks. VPP4
    OOMed at 8K in the climb (graph pools, not modeled), so PP8 v2 is the pick.
  - 64K: unchanged: PP1 TP2 1,493 (unmeasured), PP1 CP2 1,380, PP8 CP16
    1,375; the climb's A layout (PP4 v2 CP16) #5 at 1,350, its measured best
    (PP8 v2 CP8) #42 at 1,283.
- Post sections 2 and 3 now read playbook_memory.json (playbook
  `blog_export.py`); sections 4 and 5 and the setup's batch paragraph are
  still at 16M tokens and 32K.

## Section 2: Fitting the weights

### 2.1 The memory budget is smaller than 288 GB [proposed] (must change)

- Evidence: the doc's "Setup common to all runs" table: 276.6 GiB usable per GPU.
  Memory PyTorch doesn't manage: about 20 GiB (NCCL buffers, CUDA context)
  in most runs. At 1M, PP1/CP32 Ulysses a2a: about 48 GiB (savemla10 OOM at
  224.0 GiB allocated, 272.7 GiB in use). The 1M run-2 stage-0 OOM:
  254.6 GiB allocated + 21.6 GiB non-PyTorch. The climb's own sweeps used a
  38 GiB reserve, then a "<= 240 GiB" rule after the 4K OOMs.
- So PyTorch's real ceiling is about 229-257 GiB. The post and the playbook use
  288e9 bytes (268 GiB) as the budget: 10-40 GiB too generous.
- Where the non-PyTorch memory goes (measured 2026-12-04, the NCCL memory probes (scripts/memory_study/nccl_memory)): NCCL
  P2P connection buffers in HBM. GB300 NVLink peers get 32 channels each
  (`ncclTopoGetNchannels`: 2 x 18 links, capped at 32), and NCCL only lowers
  that when a communicator spans more than one NVLink domain. On 4 GPUs:
  - ~1.0 GiB of ring/tree buffers per communicator;
  - ~0.38 GiB per all-to-all peer;
  - 0.7 GiB CUDA context;
  - CUDA graph capture adds ~0.
  Predicted for the climb: EP64 a2a ~24 GiB + CP32 Ulysses ~12 GiB + rings
  ~5-8 GiB, which matches the measured ~48 GiB at 1M D2. The mechanism is known
  (an internal GB200 study: NCCL_MAX_NCHANNELS=8 freed 23 GB);
  its share of the climb's budget was not.
- Lever: per-group `ProcessGroupNCCL.Options().config.max_ctas` (8: 1.91 ->
  0.43 GiB per communicator, but a2a 413 -> 130 GB/s on 4 ranks). Cap the
  groups off the critical path. Bandwidth at 31-63 peers is untested.
- Model: non-PyTorch = 0.7 + ~1.0 x communicators + 0.38 x NVLink all-to-all
  peers (GiB), instead of one constant.
- Change: add a fixed-overhead row (non-PyTorch memory) to the weight tables,
  and carry the smaller budget into section 3's fits. "About 200 GB left
  for activations" under FSDP + EP 64 becomes about 150-180 GB. Also update
  `cluster/gb300.json` (`hbm_bytes`) in the playbook, or add a reserve
  field there.

### 2.2 Optimizer scratch memory is not counted [proposed] (must change)

- Evidence: three OOMs inside DistMuon's Newton-Schulz step: the 4K run at
  67.1M tokens/update (stage 5, update 3), and 1M runs 3 and 5 (first CUDA-graph
  replay, "Gram matrix, 252 MiB request").
- Why it bites: in eager mode the optimizer reuses the memory the
  activations just freed. Under CUDA graphs the private pool keeps its peak
  reserved, so the optimizer scratch adds on top ("graphs at this layout need
  every stage under ~245 GiB eager, or a capturable DistMuon").
- Known and documented (`torchtitan/distributed/ACCELERATOR_GRAPH.md`): the
  optimizer shares the graph pool only when it is captured
  (`optim.enable_accelerator_graph=True`). DistMuon has no `capturable` support
  (torchtitan raises `ValueError`), and no issue tracks adding it. Writeup in
  the NCCL memory writeup (section B).
- Change: peak = persistent + max(working set + activations, optimizer
  scratch outside the graph pool). Size of the scratch: TODO, measure on
  one GPU (largest Newton-Schulz matrix, temporaries).

### 2.3 TP subsection: practical blockers and the measured tie [proposed]

- DistMuon on main rejects TP > 1 for K3 (TODO #3353). It needs PR #5678
  (DistMuon TP storage-to-compute layouts), which is not merged.
- MXFP8 32x32 weight quantization rejects KDA's `beta` projection at TP4:
  96 heads / 4 = 24 rows, not divisible by 32 (1M run 1 attempt 1). TP4/TP8
  must leave `beta` in bf16; TP2 is fine.
- The NOTE says TP "will likely be slow". Measured, TP2/CP16 at 1M was within
  1-2% of CP32: 291 vs 294 tok/s/GPU, and 372 vs 378 for the best policy.
- The post's own EP 128 + TP4/TP8 fits were never run.

### 2.4 PP motivation needs a qualifier [proposed]

- The post motivates PP by FSDP's exposed communication. In the climb, PP1
  (ZeRO-3) won at 16K, 256K and 1M, despite 2.7-10.5 s of exposed FSDP per
  step (traces). PP won only at 4K and 64K.
- Change: one sentence plus a forward pointer. PP pays off at short context,
  where FSDP's per-microbatch traffic outweighs the bubble; at long context
  the bubble and CP costs dominate.

### 2.5 Confirmations worth citing (no change)

- FSDP under PP really is ZeRO-1. PyTorch's `PipelineStage` calls
  `set_reshard_after_backward(False)` on every backward microbatch, and
  per-layer reshard saves nothing under PP (doc, 4K "model and calibration").
- PP1 needs ZeRO-3: `reshard_after_forward="never"` at PP1 OOMed (about 85 GB
  of expert weights; "Candidate 1 blockers").
- MXFP8 compute weights at about 1 byte per parameter are right in steady state:
  main's FSDP gathers bf16, quantizes after the all-gather and frees the bf16
  copy (`torchtitan/quantization/_fsdp_tensor.py`). There is a one-layer bf16
  transient per gather. The all-gather itself moves 2 bytes per parameter:
  check this in section 4's FSDP communication.

## Section 3: Fitting the activations

### 3.1 Offload is not always free [proposed] (must change)

- 8K: every offload run ramped for 12+ updates and lost badly to no offload:
  933 (4K best recipe at 8K, still ramping) vs 1,546 without offload; recipe A
  was 890, still ramping. No 4K or 1M run ramps. The cause is not known; a
  pinned-host allocation effect is the doc's guess (each offloaded tensor is
  2x the 4K size).
- 4K: offload runs land at 0.44-0.45 of the model's ceiling vs 0.49 without
  offload: H2D copies stall compute (~0.33 s) and copy streams contend.
- 1M: offload works as the post says. MLA core offloaded on 10 layers:
  +7.5%; on all 19: +6.3%; no ramp.
- Host memory binds:
  - The container limit is 845 GiB per 4-GPU host (about 205-211 GiB per
    process).
  - Host OOMs: 8K recipe C, 1M debug run 2.
  - 64K C2/C4 and core-attention offload at 64K needed 332-472 GiB host
    per process.
  - Pinned blocks rounding up to powers of 2 can inflate host use (about 90
    to up to 145 GiB at 1M).
  - Dry-run RSS tracks real host use.
- The chunk-last layer's reload can't hide (it is needed right away): keeping
  chunk-last blocks on GPU (+ core saves on 79-92) gave +1.7% at 4K.
- Measured copy rate: about 175 GB/s (64K trace).
- Change: qualify the nugget ("free once it hides, and only where it has been
  measured to hide"), make host memory a first-class budget next to HBM, and
  never offload the chunk-last layer.

### 3.2 The Dist-MoE buffer buy-back measured as a loss; Dist-MoE saved-state offload is missing [proposed] (must change)

- The post's greedy path buys back speed by growing Dist-MoE's activation
  buffer (+25% / +30%). Measured at 4K: slot factor 0.3 cost -2.0%
  (1,532 -> 1,501) and +67 GiB on stage 0. "Keeping 30% of the slots does
  not remove enough replay to pay for saving them."
- The post says Dist-MoE's inputs "always count toward the peak". The climb
  offloads them ("Dist-MoE saved state offloaded"), and that is in the 16K, 256K
  and 1M bests (1M bundle +12.5%).
- Sizes at 32K tokens per rank (1M): saved inputs about 1.03 GiB per MoE layer per
  microbatch (94 GiB total); fixed device buffer 40.8 GiB (activation slot
  minimum 20.1 + scratch 20.7). Both scale with tokens per rank. At 32K
  tokens per rank it fits neither HBM nor host without offload plus per-layer
  MLA policies.
- Setting difference, not a finding: the climb used forced (balanced) routing
  and scratch factor 1.0; the post sizes scratch for imbalance 4.
- Change: replace the buffer buy-back with per-layer buy-back (3.3); add
  "offload Dist-MoE saved state" as a greedy step.
- Mechanics (checked 2026-12-04): Dist-MoE's mandatory saved state (3 int64
  routing-pointer tables + the latent token input) goes through autograd's
  `save_for_backward`, so the saved-tensor-hook offloader can move it. The
  climb did, numerics unverified. The annex (activation slots, scratch,
  symmetric buffers) is a preallocated arena that hooks never see, so it can't
  be offloaded. The 1M problem: 94 GiB of saved inputs + the 41 GiB arena didn't
  fit HBM, and offloading everything else blew the host limit; offloading
  exactly the Dist-MoE state + recomputing 6 MLA layers fit both budgets.
- A pending Dist-MoE fix (accepted, not landed) sizes the
  routing tables by receive capacity instead of the topology worst case:
  3 x 896 x 8 B -> 3 x top_k x scratch factor x 8 B per token (56x at factor
  1.0). Saved state 28.7 -> 7.5 KB/token/layer. Memory model option
  `moe_capacity_ptrs` (playbook d4637b8ee). Effect at the climb's bests:
  4K PP4 -8.5 GiB HBM (worst rank), 64K PP8 -17.6 GiB, 16K PP1 -30 GiB host,
  1M PP1 -59 GiB host (1M was host-bound). Keeping the state on GPU at PP1
  still doesn't fit (16K 264, 1M 271 GiB). The fit's Dist-MoE state carries
  ~12 KB/token beyond the probe's tables + latent input, unexplained. Needs
  to reach GitHub dist_moe for TorchTitan.
- Decision (2026-12-04): the post stays clean and doesn't mention the fix.
  Its Dist-MoE numbers already match the fixed tables: its "DistMoE inputs" are
  7,168 B/token/layer (the latent input alone; tables with the fix add 0.4 KB,
  5%), from the study's own runs. The memory model defaults to the fixed
  tables; `calibrate_memory.py` marks every climb run with the worst-case
  tables it ran (playbook commit after d4637b8ee).
- Reconcile when the figures move to the playbook: the fit's Dist-MoE state
  after the fix is ~19.8 KB/token/layer vs the post's inputs + output
  (7.2 + 7.2 KB) + tables (0.4 KB) = 14.7 KB; the post counts the output
  separately. Check that the playbook doesn't double-count the output.

### 3.3 Policies should be per layer, not uniform [proposed] (must change)

- Every climb best uses a mixed per-layer policy:
  - 4K: chunk-last on GPU, core saved on 79-92.
  - 16K: KDA projections saved on 40 late layers.
  - 64K: MLA core saved on PP ranks 2-7.
  - 256K: MLA core on GPU on 12 layers, offloaded on 12.
  - 1M: MLA core on GPU on 1 layer, recomputed on 6, offloaded on 17.
- The post's greedy applies each step to all layers, then buys back with the
  Dist-MoE buffer. Per-layer granularity removes the overshoot problem the post
  describes and is what the climb tuned.
- Late layers (and chunk-last layers) hold their activations for less time,
  so saving there costs less peak.
- Measured per-layer gains: KDA-40 +3.0%, late core saves +1.0-1.6%, 1M MLA
  offload +7.5% / +6.3%.
- Playbook status: `LayerPolicy` exists (a96b2becf); the greedy fit does not
  use it yet.

### 3.4 Core attention is its own step; Ulysses stashes its all-to-all buffers [proposed]

- At long context MLA core attention is the bytes most expensive to recompute
  (quadratic). The climb saves or offloads it per layer, separately from
  the projections. The post's "recompute attention" is one step.
- Ulysses CP stashes its all-to-all input and output too. At 1M, offloaded
  per update: cp_all_to_all_in 26.3 + flash 7.6 + cp_all_to_all_out 7.5 GiB,
  so the CP buffers are about 4.5x the core's own stash. The first offmla10
  dry run matched only the flash region and peaked 28 GiB higher.
- Core attention's saved state is about 3x a block's projections (64K).
- Change: split "attention" into projections / core / CP buffers in the
  activation inventory and the greedy.

### 3.5 PP memory: not just the first stage; larger v did not give memory back [proposed]

- Stage peaks differ by about 40 GiB: 1M eager 254.5 / 250.1 / 236.6 / 210.8;
  64K rank 0 250.5 vs rank 3 209.6. OOMs hit stage 3 (full 4k-1, VPP1) and
  stage 5 (4K at 67.1M tokens), the stages with the late saves, not stage 0.
- The climb uses that skew: per-stage policies (MLA core saved on PP ranks
  2-7), MLA-balanced split.
- Larger v: the post says "a larger v gives some of that back". Measured:
  8K VPP4 OOMed where VPP2 fit (both without offload); 64K VPP4 needed Dist-MoE
  + chunk-last offload to fit; 4K VPP4 = VPP2 in speed. Check the post's
  interleaved memory model against these.
- Change: fit every stage, not only the first; mention per-stage policies.

### 3.6 Bigger microbatches: confirmed, with a limit [proposed]

- 2 x 4K rows per microbatch: +2.7% at 4K (1,559 -> 1,601); bigger GEMMs beat
  the larger bubble. 67.1M tokens/update: OOM, then 1,810 with fewer saves,
  no gain over 33.55M.
- Change: cite as confirmation of step 2 of the recipe.

### 3.7 CP limits for MLA [proposed]

- MLA all-gather K/V at CP128 OOMed (48 GiB full-sequence K/V expansion).
  Ulysses is capped by MLA's heads (6 heads per rank at CP32). Going past CP32
  needs a latent-ring MLA CP that doesn't materialize full-context K/V.
- Change: one sentence in the CP subsection: "CP cuts activations by its
  degree" holds up to Ulysses' head limit.

### 3.8 The fit should be checked with dry runs [proposed]

- The climb gated every run on a fake-PG dry run (PyTorch-managed peak +
  host RSS). Real runs came in about 10 GiB under the dry run at 1M; add
  non-PyTorch memory (2.1) on top.
- The playbook's analytic fit is off by tens of GiB outside the post's
  configs (16K PP1 450 vs 229 GiB; 64K PP4 31-40 GiB low; 1M 33-56 GiB high).
- CUDA graphs: the private pool keeps the forward-backward peak, so eager
  peaks understate graphed ones (1M stage 0 OOMed at capture while eager
  was within 0.5 GiB of the limit). See 2.2.
- Change: a methodology paragraph; dry runs as the oracle for the fit, the
  analytic model to prune.

### 3.9 Consequence for the post's 8K #1 pick (flag for section 5)

- The post's 8K winner (PP 8, v = 4, offload + recompute attention, +25%
  Dist-MoE buffer) has each of its ingredients contradicted at 8K or 4K:
  VPP4 OOMed at 8K, offload ramps at 8K, slot factor 0.3 lost at 4K.
- Measured 8K best (16.78M tokens/update): PP8/VPP2, FFN saved, dense MXFP8,
  no offload, 1,546 tok/s/GPU.

## 0c result: the 8K offload ramp (2026-12-04)

- Not reproduced on one GPU (8-layer full-shape proxy, main's offloader,
  scripts/memory_study/offload_ramp): offload costs 1-2% at 8K and 4K, flat
  from step 2, with or without CUDA graphs, and with a cgroup limit 6% above
  peak.
- Pinned allocation: 8-9 GiB/s with free memory; 0.6 GiB/s (15x slower) when
  the kernel must reclaim page cache. D2H / H2D 127-144 GB/s from the first
  step.
- Best explanation (unproven): host memory pressure. The climb runs that
  ramped pinned ~200 GiB per process (8K, est. after power-of-two rounding:
  KDA 1.22x, MLA 1.44x; 1M Dist-MoE offload 199 GiB from its dry run); the flat
  ones <= ~120 GiB (4K, 1M offmla10 ~45, offmla19 ~119). Testing needs a full
  host (4 processes, ~800 GiB pinned).
- Model: no per-byte ramp term; keep the 160 GiB host rule, but count host
  bytes after power-of-two rounding. TODO (playbook): apply the rounding in
  the host model. Possible offloader fix: exact-size pinned buffers for fixed
  shapes (20-45% less host memory at 8K).

## Dry run of the 64K picks (2026-12-04, scripts/memory_study/dryrun_64k)

- Fake-PG rank-0 dry runs on main 11d5e404e, per-layer policy from the
  greedy (search used capacity tables; local Dist-MoE has worst-case tables).
  GiB:

  | | PP1 TP2 | PP1 CP2 |
  |---|---|---|
  | Model, worst-case tables / capacity tables | 270.3 / 239.4 | 268.8 / 239.1 |
  | Eager allocated / reserved | 227.9 / 236.6 | 230.6 / 240.3 |
  | CUDA graphs allocated / reserved | 251.0 / 260.0 | 253.7 / 265.6 |
  | Budget (276.6 - non-PyTorch) | 249.9 | 249.5 |
  | Host RSS measured vs model (worst-case tables) | 125 vs 188 | 236 vs 189 |

- Neither fits as run (graphs): TP2 10 GiB over, CP2 16 over (and 236 GiB host
  > 205). With the Dist-MoE table fix, TP2 est. ~229: fits (estimate). Without
  the fix the greedy picks a different policy (more Dist-MoE state on host,
  1,472 tok/s) that the model says fits; not dry-run.
- Model vs graphed reserved: +10.3 (TP2), +3.2 (CP2) GiB. Ulysses region
  matches (135.7 vs 135.5 KB/token/MLA layer).
- Structure is off even where totals match: Dist-MoE arena 40.8 GiB
  (slots 20.1 + scratch 20.7) vs the model's moe_buffers 7.4; the fitted
  working set (43.8) absorbs it. TODO: model the arena explicitly (slots +
  scratch from dist_moe's planner) and refit the working set.
- Graphs add ~23 GiB reserved over eager here (graph pool 171-176 GiB): the
  model is fit to graphed peaks, but this is the term behind the 8K VPP4 miss.
- Fake mode: ~8.6 GiB outside PyTorch (context 0.84 + ~7 GiB Dist-MoE
  symmetric) vs the 18 GiB the model assumes; NCCL buffers are absent in fake
  mode. TODO: measure Dist-MoE symmetric memory with real PGs.
- Host model 60 GiB high for TP2 (no Ulysses buffers to offload).
- Blockers: DistMuon on main accepts TP2 (no substitution). Local torch lacks
  FSDPModule.get_all_gather_copy_in_stream (backported in the recipe only).
  CP2 varlen crashed (cuDNN illegal instruction in MLA backward under Ulysses);
  ran with flex.
