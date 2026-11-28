# The Latency Model

Memory told us which parallelism configs fit. Now we want to know how fast
each one trains. We build the step time from its pieces: compute
([[latency.1]]), communication and what it can hide behind ([[latency.2]]), and
the pipeline's hops and schedules ([[latency.3]]). Then we put them together
into one step time per config ([[latency.4]]).

## Compute

We start with compute alone: how long one step takes with no communication
and nothing else in the way. We build that estimate in two passes:

- **The ideal roofline** ([[latency.1.1]]) runs every op at a fixed
  fraction of the GPU's peak: one assumed efficiency for all GEMMs, full HBM
  bandwidth for everything else. It is quick to compute and good for finding
  compute bottlenecks.
- **The practical roofline** ([[latency.1.2]]) assumes the compute
  kernels are already well optimized (we do not plan to improve cuBLAS's
  matmuls in this study) and times each one at the shapes each config produces.
  It needs profiling on the hardware we care about, but it is more accurate,
  which makes it the right model for ranking configs. It is **not** a tool for
  finding compute bottlenecks: it takes every kernel's measured speed as given.
  This is the model the rest of the post builds on.

### The Ideal Roofline

Every GPU processes the same number of tokens per step, whatever the
parallelism: 16M tokens / 512 GPUs = **32,768 tokens**. With full remat, a
linear layer costs 8 FLOPs per parameter per token: 2 in forward, 2 when remat
reruns it, and 4 in backward.

| Symbol | Meaning | Kimi K3 |
|---|---|---|
| `T_gpu` | tokens per GPU per step | 32,768 |
| `N_dense` | dense linear parameters, summed over all 93 layers | 54.4B |
| `N_expert` | parameters of one routed expert (w13 + w2) | 33.0M |
| `V`, `D` | vocabulary size, model width | 163,840, 7,168 |
| `seq_len` | context length | 8K or 32K |
| `H` | MLA attention heads | 96 |
| `d_qk`, `d_v` | MLA query/key and value head dimensions | 192, 128 |
| `B_hbm` | HBM bandwidth | 8 TB/s |

Per GPU per step:

- **Dense linears**: `8 x T_gpu x N_dense`.
- **Routed experts**: `8 x T_gpu x 16 x N_expert x 92 layers` (16 experts per
  token).
- **LM head**: `6 x T_gpu x V x D` (not rematerialized).
- **MLA attention**: `4.5 x T_gpu x seq_len x H x (d_qk + d_v)` per layer
  (each token attends to half the sequence on average; forward + remat +
  backward is 4.5 forwards). The one term that grows with context.
- **KDA attention**: linear in tokens; its chunked kernels are not plain
  matmuls, so we use their measured time per token.
- **Everything else** (the attention-residual mix, the experts' MXFP8 quantization, FSDP's
  buffer copies, norms, residual adds): memory-bandwidth bound,
  `bytes moved / B_hbm`. Without PP, FSDP re-gathers, copies out and
  re-quantizes every layer's expert weights each microbatch; under PP's ZeRO-1 the
  stage stays gathered, so this happens once per step. [[methodology.4]]
  counts the bytes class by class.

The matmuls run at an assumed fraction of peak: **60% of 5 PFLOPS** in MXFP8
(routed experts) and **70% of 2.5 PFLOPS** in bf16 (dense linears, LM head,
attention).

::: figure roofline-table

15.6 s per step at 8K and 16.4 s at 32K. Two things stand out:

- **The dense linears cost about twice as much as the routed experts.** Experts
  are 98% of the parameters, but a token touches about 54B dense parameters and
  only 49B expert ones, and the dense ones run in bf16 at half the FP8 rate.
- **The matmuls cost the same in every config.** Every GPU does the same
  FLOPs per step; only the memory-bound term changes with the config, so the
  ideal roofline barely separates them.

### A Practical Roofline

Most roofline studies stop at something like the ideal roofline. It is a
first-order model, built to show where the bottlenecks are, and it can be far
off: for FSDP 512 + EP 64 at 8K it predicts 15.6 s, while the same step,
run with a fake process group (real kernels, collectives that move no data),
measures 20.6 s of GPU time ([[latency.1.2.5]]). We want more than
bottlenecks: we want to use this model to choose how to run Kimi K3 on our
cluster, so it has to be more accurate.

For that, we can lean on what we know about our framework. Like many
practitioners, we know which parts are already well optimized: in this study,
the compute kernels. So instead of one assumed efficiency for every GEMM, we
run each matmul at the shapes the parallelism configs actually produce and
measure its efficiency. The model still leaves out communication and pipeline bubbles,
which come later.

> INSIGHT: A roofline model is not one-size-fits-all. What you know about your framework and what you need the model for decide how to build it: a first-order model to find bottlenecks, or measured kernels at your exact shapes to choose between configs.

All measurements run on one GB300, which has the same bf16 (2.5 PFLOPS) and FP8
(5 PFLOPS) peaks as GB200, so the percentages carry over. Kernels are timed as
CUDA-graph replays: kernel time, no CPU launch overhead.

#### Compute Ops at Each Config's Shapes

The compute kernels are well optimized, so the model uses the efficiency they
actually reach at each config's shapes. Parallelism changes those shapes. For a
linear's forward GEMM `(M x K) @ (K x N)`, `M` is the tokens (rows), `K` the
input width and `N` the output width:

- **CP**: fewer tokens per microbatch, so smaller `M`.
- **TP**: narrower dense weights at the same `M` (a few small ones stay
  whole): smaller `N` for column-parallel linears, smaller `K` for row-parallel
  ones. The MoE runs on TP-local tokens, so like CP it gives each expert a
  smaller `M`.
- **EP**: experts per GPU (14 at EP 64, 28 at EP 32); with the local tokens,
  that sets each expert's `M`.
- **PP**: no shape of its own; PP 16 means EP 32.

In the weight-gradient GEMM the tokens are the reduction dimension, so there
CP shrinks `K` instead.

We time each compute op at each split's shapes on one GPU and compare it with
the ideal roofline. The dense GEMMs are bf16 GEMMs; the routed experts are
DistMoE's own MXFP8 kernels, grouped GEMMs with the token dispatch and combine
fused in, timed in a fake-process-group step (its collectives move no data, so
this is the kernels alone, at the real per-GPU shapes); MLA is FlashAttention 4
in bf16, and KDA is its chunked kernel:

::: figure ideal-gap-table

- **Different ops miss by different amounts.** The dense GEMMs come within about
  5% of their assumed 70%. DistMoE's experts take 1.25x the ideal time: their
  plain GEMMs run at about 60%, but the two that fuse the combine (each token's
  top-k outputs weighted and summed back) run at about half that. MLA takes
  1.3-1.7x the ideal time: its softmax
  costs time but no matmul FLOPs (the exponentials run on slower
  special-function units, and the backward recomputes them).
- **Different splits miss by different amounts.** At 8K, CP 4 or TP 4 leaves
  each expert an `M` of about 2,300 rows, and DistMoE drops to 43% of peak
  (1.38x). KDA does not split cleanly at all: under CP its recurrent state
  passes between ranks, and TP 2 or TP 4 speeds it up only 1.7x at 8K, so TP 4
  takes 2.35x the ideal time.
- **Different contexts miss by different amounts.** At 32K the same splits
  leave larger shapes, and most of the gaps shrink.

One efficiency per op would charge a bad config the same as a good one. The
per-shape measurements behind this table are in [[methodology.6]].

#### Memory-bound Work

Here too we measure: we keep the estimated bytes from [[latency.1.1]] and
charge each class the bandwidth its kernels reach in a measured step (FSDP 512 + EP
64 at 8K, CUDA graphs):

::: figure nonmatmul-table

- **This is where the ideal roofline is furthest off**: 1.5 s at full
  bandwidth, 5.4 s measured, 28% of the bandwidth on average.
- **MXFP8 quantization and norms** come close: 58-60%.
- **FSDP's copies** reach 39%, and **everything else** (casts, adds, gradient
  accumulation) only 16%.
- **The attention residuals** take 1.6 s: about half in the fused Triton kernel, the
  rest concatenating the block stack at each block's first layer.

> CAVEAT: These memory-bound kernels likely have room to improve, and the practical roofline **deliberately** takes them as they are. So it is not a target for optimizing them: speed them up, and the step can run faster than the practical roofline predicts. That may sound odd for a roofline, but it is our choice: the goal here is not to optimize compute, but to rank the parallelism configs that fit in memory. To optimize compute, the ideal roofline is the better target.

#### The Optimizer Step

Every step ends with the optimizer: DistMuon, Muon over the sharded parameters.
Muon orthogonalizes each weight matrix with a few Newton-Schulz iterations, so
it needs whole matrices, and how much it has to move depends on how they are
sharded:

- **Routed experts, 98% of the parameters: nothing to move.** FSDP shards each
  group's 14 experts along the expert dimension, so a GPU's shard of the
  gradient, momentum and weights is two whole experts, and it orthogonalizes
  them where they are.
- **Dense weights: a small redistribution.** They are sharded by rows, so
  DistMuon gathers each matrix (or each head's block) to one GPU, runs
  Newton-Schulz there and sends the update back: about 0.2 GB each way per GPU
  per step, a few milliseconds.

So the optimizer is almost all compute, and about the same per GPU in every
config: each GPU holds about 1/512 of the parameters either way. Measured in
fake-process-group steps at 8K:

| Optimizer step | GPU work (the practical roofline) | Eager, as TorchTitan runs it today |
|---|---|---|
| FSDP 512, EP 64 | 0.8 s | 3.1 s |
| PP 4, first stage | 0.5 s | 0.5 s |

The FLOPs are about the same, but without PP the work comes as many more,
smaller kernels (all 93 layers' parameters), which keep the GPU less busy.
The model charges the GPU work, 0.8 s per step without PP and 0.5 s with it
(PP 8 and 16 hold fewer layers per GPU; we take PP 4's time for them too), on
top of the forward and backward below.

> CAVEAT: Today FSDP 512's optimizer step takes 3.1 s, because DistMuon runs eagerly: for all 93 layers' parameters it launches about 700,000 small kernels, and the GPU waits on the CPU that launches them. A PP rank holds a quarter of the layers or fewer, so the CPU keeps up. The step cannot be captured in a CUDA graph yet (among other things, its learning rate is a Python number, baked into a capture); once it can, FSDP 512 gets those 2.3 s back. Either way, it does not change the ranking.

#### Step Time per Config, Sans Communication

Now the forward and backward per GPU, still without communication, pipeline
bubbles or the optimizer step. Red
cells show how much slower a config is than the same family with no split (CP 1,
TP 1). Hatched rows do not fit in memory.

**FSDP 512, EP 64:**

::: figure compute-table-fsdp

**Without PP, CP and TP are expensive.** Nearly all of the slowdown is
memory-bound work, and most of that is FSDP's: it re-gathers, copies and
re-quantizes every layer's expert weights each microbatch, and CP and TP multiply the
microbatches. At 8K, CP 4 grows the memory-bound work from 5.4 to 11.7 s.

**PP 8 (EP 64 per stage):**

::: figure compute-table-pp8

**PP's ZeRO-1 removes that cost.** The stage's weights stay gathered for the
whole step, so the weight work happens once: with TP 2 at 8K, PP 8 needs
19.5 s against 22.6 s for FSDP 512, and CP and TP cost far less. What they still cost is
smaller shapes: KDA under CP and TP, and the experts at CP 4 or TP 4.

**PP 16 (EP 32 per stage):**

::: figure compute-table-pp16

**Small shapes cost up to a second and a half.** PP 16 with CP 4 or TP 4 runs its
experts at 41% of peak (0.5 s more than without a split), and at 8K TP 4 more
than doubles KDA's time.

#### Checking Against a Measured Step

A fake-process-group step measures exactly this part: its collectives do no
work, so the GPU time is compute and memory-bound work only. One GPU holds a
single rank of every FSDP 512 + EP 64 config except 32K without a split, so we
ran them all (PP needs one GPU per stage, so its configs are not here):

::: figure sweep-table

- **Within 8% everywhere**: 3% over at 8K without a split, 6-8% over at 32K
  with CP 2, CP 4 or TP 2.
- **Optimistic where KDA splits or the microbatches multiply** (CP 4 and TP 4
  at 8K, TP 4 at 32K), by 4-5%: those configs run KDA at its least efficient
  and redo FSDP's weight work more often, and those kernels run a little slower
  than calibrated.
- **The order holds at 8K**, which is what the ranking needs. At 32K the four
  splits sit within about 3 s and the model swaps one: it puts TP 4 third, the
  measurement last.

The experts are not an independent check here: their times come from these
same runs ([[latency.1.2.1]]).

> NOTE: Why build the practical roofline at all, if a fake-process-group run measures the step directly? Because the step is not one number once communication enters. Each collective overlaps a different part of the compute: FSDP's gathers the next layer's GEMMs, DistMoE's dispatch the expert GEMMs, and TP's and CP's sit between the ops that wait for them. To tell whether a collective is really hidden, and which compute it slows down, we need the time of each op, not one total.

**From here on, "the roofline" means this practical roofline**, not the ideal
one from [[latency.1.1]].

## Communication

Now we add communication. At best, a
collective costs nothing: it is hidden, overlapped with compute that does not
depend on it. So first, which collectives each parallelism adds, which link
they use, and what compute they can hide behind:

| Parallelism | Communication | Link | Hides behind |
|---|---|---|---|
| FSDP | all-gather of each layer's weights (forward, backward); reduce-scatter of its gradients (backward) | NVLink within a PP stage; without PP it spans both NVLink and InfiniBand | the neighbouring layer's compute (one layer ahead) |
| EP | token dispatch and combine (all-to-all), per MoE layer and pass | NVLink (EP 64 fits in one NVL domain) | the routed-expert GEMMs (fused in DistMoE) |
| TP | all-gather before column-parallel linears, reduce-scatter after row-parallel ones | NVLink | with TorchTitan's async TP linears, the GEMMs of the projections it converts (in Kimi K3, the attention output projection and the shared expert); the gather before the attention projections stays exposed, and backward gathers it again instead of keeping it |
| CP | MLA: all-to-alls around attention (Ulysses); KDA: recurrent state between ranks | NVLink | nothing today: attention waits for its all-to-all, and the next op for the one after it |
| PP | activations and the AttnRes block stack between stages | InfiniBand (stages sit in different NVL domains) | nothing: on the critical path |

TP and CP are charged the way TorchTitan runs them: TP with its eager async TP
linears (`AsyncTensorParallelTransform`), which overlap three of TP's four
collectives per layer with their GEMMs, and CP exposed, since Ulysses' all-to-alls
run in sequence with attention. [[ranking.5]] asks what overlapping the rest
would change.

### Overlap Is Not Free

But in reality, "hides behind" does not mean free. An NCCL collective is a
kernel: each of its channels is one thread block pinned to one SM, and every
byte it moves is read from HBM on one GPU and written on another. So the
overlapped compute gets fewer SMs and less memory bandwidth, and the collective
itself slows down too. For SPMD collectives, every rank runs the kernel, so every GPU pays.

We measured it on 16 GPUs connected by NVLink, as the GPUs of one 64-GPU NVL domain
are ([[methodology.5]]): each collective running back to back on a side stream
while a GEMM, or a memory-bound kernel, runs on the main stream:

::: figure overlap-table

- **The slowdown follows the collective's share of the SMs.** NCCL runs 32
  channels (21% of the GPU's 152 SMs), and both the GEMM and the memory-bound
  kernel run about 1.3x slower while a collective is active: close to the
  1 / (1 - 0.21) = 1.27 that losing those SMs alone predicts.
- **The collective slows down as well**, 1.4-2.2x when it shares the GPU with
  compute. A collective that looks hidden by its solo time may not be.

So an overlapped collective costs two penalties. With <i>t</i><sub>comm</sub>
the collective's time alone, <i>t</i><sub>compute</sub> the time alone of the
compute it hides behind, and the measured slowdowns (compute 1.3x; collective
1.6x, the middle of the all-gather's and reduce-scatter's, the collectives
FSDP runs):

::: figure overlap-formulas

- **Compute penalty**: the compute runs 1.3x slower while the collective runs
  alongside it.
- **Collective penalty**: the collective runs 1.6x slower while it overlaps.
  That is free as long as it still finishes within the compute (itself
  stretched 1.3x); otherwise its remainder runs afterwards, alone and at full
  speed. The last term, max(0, <i>t</i><sub>comm</sub> &minus;
  <i>t</i><sub>compute</sub>), would be exposed even without any slowdown, so
  the model counts it as plain exposed time.

Two examples:

::: figure overlap-examples

In the first, the collective finishes at 1.6 ms, when the compute has done
1.23 ms of its work: 0.37 ms of penalty. In the second, the compute finishes
first, at 13 ms; the collective has done 8.13 ms of its work by then, and its
last 1.88 ms run alone.

> INSIGHT: Hiding a collective is not free. While it overlaps compute, both run slower, so a model that only checks whether communication fits behind compute calls configs free that are not.

### Crossing NVL Domains

Only two kinds of traffic leave a 64-GPU NVL domain: **FSDP's** all-gathers
and reduce-scatters without PP, which span all 512 GPUs, and **PP's** hops
between stages, which sit in different NVL domains. Both go over InfiniBand.
Each GPU of our cluster has two 400 Gb/s NICs, 100 GB/s per direction
together, about 6x slower than NVLink collectives (about 640 GB/s); below, "a
GPU's NIC" means both.

**One rule covers both.** FSDP gathers each weight from, and reduce-scatters
its gradient over, the GPUs that shard it: its **FSDP group**. NCCL runs these
collectives as a ring through every GPU of the FSDP group: over NVLink inside
an NVL domain, through NICs between NVL domains. An FSDP group with <i>k</i>
GPUs in each NVL domain has <i>k</i> NICs there, and NCCL spreads the ring's
traffic over all of them, so:

::: figure ib-rule-formula

We checked it on a GB300 cluster with NVL domains of 4 or 8 GPUs, joined by
InfiniBand at the same 100 GB/s per GPU (one 800 Gb/s NIC each)
([[methodology.5]]):

::: figure ib-rule-table

What sets the bandwidth is <i>k</i>, how many of each NVL domain's GPUs (so
NICs) the FSDP group uses, not how many GPUs the NVL domain has: <i>k</i> GPUs per
NVL domain give about <i>k</i> NICs' worth, whatever the number of NVL domains.

**What it means on GB200:**

::: figure gb200-ib-table

- **FSDP's dense weights are fine.** Every NVL domain holds 64 / TP GPUs of
  their FSDP group, so its NICs together outrun NVLink.
- **FSDP's experts are not.** EP 64 spreads the experts over an NVL domain's
  64 GPUs, so each expert shard's FSDP group is just its 8 replicas, one per
  NVL domain: its ring runs through a single NIC per NVL domain.

The difference is not how much data each moves but how many NICs carry it.
EP keeps the experts' share of a GPU's gathers small: per layer and
microbatch (FSDP 512, 8K), a GPU receives 1.26 GB of dense weights and 0.81 GB
of its expert shard, about 60 / 40. But the dense weights come from an FSDP
group of 512 GPUs, 64 in every NVL domain, so 64 NICs per NVL domain carry
them; the expert shard comes from 8 GPUs, one per NVL domain, so one NIC does:

| Per layer and microbatch | Received per GPU | NICs per NVL domain | All-gather |
|---|---|---|---|
| Dense weights | 1.26 GB | 64: NVLink speed | 4.0 ms |
| Expert shard | 0.81 GB | 1: about 82 GB/s | 9.9 ms |

Half of the dense gather's 4.0 ms is not transfer at all but **setup cost**: a
ring over 512 GPUs takes 511 sequential steps of a few microseconds each (we
measured 2.2 us over NVLink, 6.5 us across InfiniBand), about 2 ms per
collective however little data it moves. The expert gather, with less data,
takes 2.5 times longer. Together the two take 13.9 ms, about as long as the
layer's forward (13.9 ms with its memory-bound work), so they barely hide, and
they slow that compute down the whole time. This is what holds FSDP 512 back
in [[ranking]].

> INSIGHT: Across NVL domains, bandwidth is set by how many NICs carry the traffic, not by how much data there is: k GPUs of a group in each NVL domain give it k NICs there. Placement that leaves a group one GPU per domain puts its whole ring on a single NIC.

So the model times FSDP's collectives across NVL domains as:

::: figure fsdp-ib-formula

While they overlap compute, they slow it down like collectives inside an NVL
domain (measured with NVL domains of 8: about 1.3x on the compute, 1.7x on the collective),
with the same formulas as in [[latency.2.1]].

**PP's hops** go from one GPU to one GPU, so through one NIC: 90% of its line
rate in our measurements, at any number of NVL domains. The NIC moves the data
itself, so the hop costs the compute little: NCCL takes one SM per side, and
GEMMs on both the sending and the receiving GPU slow down about 1.1x
(memory-bound work barely at all; we charge 1.1x on all of it). Whether a hop's time
ends up on the critical path depends on the pipeline schedule: with plain
1F1B it mostly does, with interleaving it mostly does not ([[latency.3]]). Either
way, the compute that runs meanwhile pays the penalty of [[latency.2.1]]
at 1.1x (the hop's own slowdown, at most 1.2x, we leave out):

::: figure hop-formulas

## Pipelines: Hops and Schedules

With compute and communication modelled, one piece of the step time is left:
the pipeline itself. A PP step
is more than each stage's work: microbatches move between stages in hops, and
stages wait on each other. This subsection builds the step time of a PP config
from two choices: the pipeline schedule (plain or interleaved 1F1B), and how
a hop carries Kimi K3's attention residuals (the transport).

### Schedules

Every pipeline schedule trades peak memory, bubble and step time differently,
and each would need its own model. We keep to two, both in TorchTitan:

- **Plain 1F1B** alternates one forward and one backward per stage, so a stage
  never holds more than `P` microbatches at a time: that bounds its activation
  memory.
- **Interleaved 1F1B** splits each stage into `v` chunks to shrink the pipeline
  bubble, at the cost of holding more microbatches at a time.

A pipeline's **bubble** is the time a stage sits idle. It comes from three
places: the **warmup**, while the first microbatches travel down the pipeline
and the later stages wait for work; the **cooldown**, while the last ones
drain and the early stages have nothing left; and the **hops** in between,
when a stage has to wait for its input to arrive from another one. We build up
the step time piece by piece, with `P` equal stages, `M` microbatches (not the
GEMM rows `M` of [[latency.1]]), `t` one
stage's forward and backward for one microbatch, and `h` one hop. (In the real
pipeline both change from stage to stage: the stages are uneven, and a hop's
bytes depend on the transport ([[latency.3.2]]) and where it sits in the pipeline.
Our model represents that: for every config it simulates the schedule itself,
each chunk's forward and backward with its compute, communication and
penalties, each hop with its own bytes. Equal stages and hops here just keep
the explanation simple.)

**Warmup and cooldown.** Each stage has `M t` of work. But the last stage
cannot start until the first microbatch has gone through the `P - 1` stages
before it, and the first stage cannot finish until the last microbatch's
backward has come back through them. Every stage idles `(P - 1) t` in total,
split differently: the last stage waits `(P - 1)` forwards at the start and
`(P - 1)` backwards at the end, while the first stage does all its waiting at
the start, until the first backward comes back. Interleaving splits each stage into `v` chunks of `t / v`, so the
pipeline fills and drains in chunk-sized steps: `(P - 1) t / v`.

**Hops in plain 1F1B.** Every microbatch's round trip, down the pipeline and
back, crosses `2 (P - 1)` hops. Plain 1F1B lets each stage hold only as many
microbatches as keep it busy while that trip runs, if the trip were compute
only. So the stages end up waiting for every hop: `2 (P - 1)` per microbatch,
shared by the `P` stages that work in parallel, or `2 (P - 1) / P` hops per
microbatch, almost two, for the whole step (plus `2 (P - 2)` more while the
pipeline fills and drains).

::: figure pp-hop-timeline

**Hops in interleaved 1F1B.** This schedule keeps more microbatches in flight on
each stage, and that extra work covers the hops in the steady state: by the
time a stage runs out of other work, the data it waits for has arrived. Only
while the pipeline fills and drains is there nothing to cover them, and then
they cost one microbatch's round trip through all `P v` chunks: `2 (P v - 1)`
hops, once. The same work and hops, with two chunks per stage (the subscript;
scroll sideways):

::: figure pp-hop-timeline-interleaved

**Adding it up**, the step is the sum of four parts (they match the schedule
simulation exactly for equal stages; [[methodology.7]] shows why the hops
behave this way):

::: figure bubble-formulas

Interleaving shrinks the warmup and cooldown by `v`, and turns the hops from a
cost every microbatch pays into one paid once.

### What a Hop Carries

Besides the hidden state, a stage needs the attention-residual blocks that
earlier stages finished ([[setup]]). How they get there is the hop's
**transport**. TorchTitan uses one for each schedule:

- **chain** (plain 1F1B): every hop carries the hidden state and the whole
  block stack so far, so the hops grow along the pipeline: at PP 8 the hop
  into the last stage carries nearly three times the bytes of the hop into the
  second. The backward mirrors it, with the blocks' gradients.
- **cache** (interleaved 1F1B): a rank comes back for later chunks of the same
  microbatch, so it keeps the blocks it received for its earlier chunks, and a
  hop carries only the hidden state and the blocks the receiving rank has not
  seen yet.

::: figure transport-diagram-titan

The transport sets the hop time `h` of [[latency.3.1]]: chain's grows along the
pipeline, cache's stays small after the first lap. [[ranking.4]] asks whether
a transport TorchTitan does not have would do better.

## Putting It Together

Without PP (FSDP 512 + EP 64), every microbatch
runs all 93 layers: FSDP's all-gather and reduce-scatter of the next layer
overlap the current layer's compute, with the penalties of [[latency.2]];
EP's dispatch and combine run inside DistMoE's expert GEMMs; TP runs
TorchTitan's async TP linears, which hide most of its collectives behind their
GEMMs, and gathers the attention input again in backward instead of keeping it
(so TP cuts the activations as much as CP); CP's collectives are exposed in
full. The step is one microbatch's time, times the
number of microbatches. With PP, the schedule simulation of [[latency.3]] gives the
step from each chunk's time and each hop, and ZeRO-1 adds the stage's
all-gather and reduce-scatter once per step; so does ZeRO-1 + EP 128 + TP,
without a pipeline. Every config then runs the optimizer step
([[latency.1.2.3]]).

Each config runs the remat and offload its greedy path picked ([[memory.5]]),
so the model charges only what that pick recomputes: the dense layers' replay
under full remat, the attention kernels' replay when attention is recomputed,
and DistMoE's recompute in the MoE layers whose buffer was not bought back.
Each of these, and offload's slowdown, is calibrated on the measured 8K steps
of [[memory.4.1]] and scaled with each config's shapes.

## Notes
