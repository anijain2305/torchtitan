# The Latency Model

Memory told us which parallelism configs fit. Now we build a latency model to
estimate their step times. It comes in parts: a compute model, assuming no
communication ([[latency.1]]); a communication model, for how long each
collective takes and how much it slows down the compute it overlaps
([[latency.2]]); the pipeline's hops and schedules ([[latency.3]]); and how they
combine into one step time per config ([[latency.4]]).

## Compute Latency Model

My approach here is slightly different from a conventional roofline analysis.
The famous roofline plot of arithmetic intensity against FLOPS is a powerful
way to tell whether a kernel is memory- or compute-bound, and how fast it could
be. But our goal is different. We do not plan to change the DistMoE kernels or
our GEMM kernels. In fact, many operations in our model will not be scrutinized
for performance at all: we treat them as frozen, because they already went
through serious performance work (which likely used those famous plots). Our
goal is a first-order ranking of the parallelism configs that fit.

So we take a simple approach. For compute-bound operators, we assume they have
already been optimized and measure them at the shapes each config produces.
We use a roofline-type analysis only for the memory-bound operations, which can
be new in your model and may not have good kernels yet. Here the roofline is a
quick check of each kernel's efficiency: a memory-bound operator that reaches
only 20% of HBM bandwidth is a red flag, worth a better kernel. We do not try
to max out the bandwidth in this effort; anything above about 60% counts as
good enough.

Once each operator performs well enough, the main tool is the fake process
group. A transformer layer is a sequence of operators. For each parallelism
config we know every operator's shapes, so we measure each one at those shapes,
and from them estimate the time of a layer, and so of the whole step, all from
fake-process-group runs on a single GPU. All measurements run on one GB300
(2.5 PFLOPS bf16, 5 PFLOPS FP8), with kernels timed as CUDA-graph replays:
kernel time, no CPU launch overhead.

If the frozen-kernel assumption is wrong, we would not know the real performance ceiling, and could
pick the wrong config. But in practice these models are retuned as the model
and the infrastructure evolve, so the ranking describes a snapshot of today's
kernels.

### Memory Bandwidth Bound Ops

Let's look at Kimi K3's memory-bandwidth-bound kernels, and how much of the
bandwidth they use. Most of them are the usual suspects, but two stand out:

- **The attention residuals**, new in Kimi K3. Written in plain PyTorch, their
  mix reached only 2% of the bandwidth.
- **FSDP's copy-in and copy-out**, the ops right before and after FSDP's
  all-gathers and reduce-scatters: copying the gathered weights out of the
  communication buffer, and the gradients into it. These are FSDP's costs, not
  part of the model itself (the table links the kernels).

::: figure nonmatmul-table

The attention residuals' 2% was exactly the kind of red flag this roofline
check is for. The naive PyTorch code used the bandwidth poorly, so we wrote a
Triton kernel: it reaches 34% in the step, 17x faster. For most other local
regions, `torch.compile` was enough.

The elementwise row needed a better byte model rather than better kernels. The
step runs about 12 adds of the whole residual stream per layer, not 2: most of
them accumulate gradients (each block's output feeds every later
attention-residual mix, so its gradient is summed many times), and each mix
also adds into the stack's gradient. Counting those, and the fp32 / bf16 casts,
the row reaches 61%; the adds alone run at 89%. A few kernels that are not
memory-bound at all, MLA's cuDNN backward helpers, DistMoE's routing and
scaling and KDA's gates (about 0.7 s together), are left out of the table.

> CAVEAT: These memory-bound kernels likely have room to improve, and the model takes them as they are: speed them up, and the step can run faster than the model predicts. That is **deliberate**: the goal here is to rank the parallelism configs that fit in memory, not to optimize compute.

With the roofline check passing for the memory-bound ops, we turn to the
compute-bound ones.

### Compute-bound Ops at Each Config's Shapes

We assume the compute ops are well optimized and measure them with the fake
process group. So instead of tuning them, let's build intuition for how
parallelism changes each one.

**Dense GEMMs.** A linear's forward GEMM is `(M x K) @ (K x N)`, where `M` is the
tokens (rows), `K` the input width and `N` the output width. The rows are a
microbatch's tokens on one GPU, set by the microbatch size and the sequence
length. For example, with FSDP 512 + EP 64 at 8K, a microbatch is one 8K
sequence, so `M` is 8,192. A larger microbatch makes `M` larger; CP shrinks it
by its degree (8K with CP 4 gives 2,048). TP does not touch `M`. It shrinks `N`
for column-parallel linears and `K` for row-parallel ones.

Most of the dense work is in wide weights like the q projection (`K` = 7,168,
`N` = 12,288). The narrowest is MLA's `wkv_b` (`K` = 512). Here is how both
perform as `M` varies:

::: figure dense-m-chart

- **Wide projection (left).** It plateaus at 67-69% of bf16 peak, and all our
  configs sit on the plateau: even the smallest `M` (2,048, 8K with CP 4) is
  there. It only drops below about 1,000 rows, which none of our configs reach.
- **Narrow projection (right).** Efficiency keeps rising with `M` at every TP
  degree, and higher TP is worse. Our configs reach only 44% (8K with CP 4) to
  about 60%. But this GEMM is only about 3% of an MLA layer's dense FLOPs, so
  its effect is small.

So our dense GEMMs are well optimized. Let's look at the MoE next.

**DistMoE's experts.** We want the same study for DistMoE's grouped GEMMs. The
question is what plays the role of `M` here, and it is not the token count.
Each MoE layer gets the local tokens (the dense GEMMs' `M`), and every token goes
to 16 experts. With balanced routing, each EP rank receives as many rows as it
sends, `local tokens x 16`, spread over its 896 / EP experts. A grouped GEMM
is one GEMM per expert, so its `M` is the rows per expert:

```
rows per expert = local tokens x 16 / (896 / EP)
```

For example, our EP 64 and EP 32 configs have the same local tokens, so each
rank receives the same `local tokens x 16` rows. But at EP 32 each rank holds
twice as many experts, so each expert gets half the rows, and the grouped
GEMM's efficiency can drop. So why would we ever choose EP 32? Because of PP:
with PP 16, each pipeline stage has only 32 GPUs, so its EP is at most 32.

Let's look at DistMoE's efficiency for both EPs. The x-axis is tokens per rank
(not per expert), and the rows under it give each point's rows per expert:

::: figure rows-per-expert-chart

- **At 8K, EP 64 beats EP 32**, by 3 points at 2K local tokens, shrinking to
  under half a point at 8K local tokens. Efficiency plateaus at roughly 4,700
  rows per expert.
- **At 32K, every config gets at least 4,700 rows per expert**, so both EPs
  sit on the plateau, within a point of each other.

> NUGGET: Expert GEMMs care about rows per expert, not tokens. Halving EP halves the rows per expert and can lower efficiency. In Kimi K3 the knee sits near 4,700 rows per expert; below it, efficiency falls fast.

**Attention.** We have two attentions, MLA and KDA. MLA reaches 42-45% of bf16
peak at 8K and 52-53% at 32K, whatever the TP or CP split.

KDA, on the other hand, does not scale well with CP or TP: CP 2 speeds it up
only 1.5x at 8K, and TP 4 only 1.7x. TP gives the chunked kernel fewer heads
per GPU, much like TP narrows the wkv_b GEMM above. CP adds a dependency: the
recurrent state passes from one rank to the next.

### The Optimizer Step

Kimi K3 uses DistMuon. Muon orthogonalizes whole weight matrices, but
fortunately the routed experts (98% of the weights) need no communication: a
GPU's shard of them is two whole experts, which it orthogonalizes in place. The
dense weights need only about 0.2 GB each way per GPU. So the optimizer is
almost all compute, about the same per GPU in every config. Measured in
fake-process-group steps at 8K, its GPU work is about 0.5 s per step with PP
and 0.8 s without.

### Putting the Compute Together (No Communication)

Let's look at two configs at 8K, both with full remat, to see how these
numbers add up. This does not include any communication:

| Per GPU per step, 8K | FSDP 512 + EP 64 | ZeRO-1 + PP 8 + EP 64, first stage |
|---|---|---|
| GEMMs and attention | 11.3 s | 11.9 s |
| Recompute (full remat) | 4.4 s | 4.6 s |
| Memory-bound kernels | 3.4 s | 3.6 s |
| FSDP's weight work (copies, weight quantization) | 2.0 s | 0.1 s |
| Optimizer | 0.8 s | 0.5 s |
| **Total** | **21.9 s** | **20.6 s** |

> TODO: The PP 8 column is derived today (PP 8 doesn't fit on one GPU): it scales the per-layer times measured at the same shapes. The goal is to replace it, and the PP 16 configs, with real PP 8 and PP 16 runs on the GB300 cluster (real pipeline stages, fake SPMD axes). If those runs don't come through, turn this into a caveat saying how the column is derived.

The main difference is FSDP's weight work. For every microbatch, FSDP copies
each layer's gathered weights out of the communication buffer, re-quantizes
them to MXFP8, and copies the gradients back in. ZeRO-1 does none of this per
microbatch. So even without its collectives, FSDP pays about 2 s more in our
configs. The rest is about the same.

This wraps up the compute model: measure the kernels with the fake process
group, and check the memory-bound ones against a roofline. It leaves out
communication, so let's bring that in.

## Communication Latency Model

For communication we model two things: how long each collective takes on its
own, and how much a collective and the compute it overlaps slow each other
down. For both, small benchmarks on a cluster measure what NVLink and
InfiniBand actually deliver, and those numbers feed the rankings.

[[latency.2.1]] estimates each collective's time on its own,
<i>t</i><sub>comm</sub>; [[latency.2.2]] does the same for EP's dispatch and
combine, which need their own method; [[latency.2.3]] adds what overlapping
costs.

### Estimating a Collective's Time

First, the cluster as the network sees it. Its 512 GPUs form 8 NVL domains of
64. Inside a domain, every GPU reaches every other over NVLink: NCCL's
collectives reach about 640 GB/s per GPU at large messages. Between domains,
traffic leaves through NICs into an InfiniBand fabric. Each GPU has two NICs of
50 GB/s per direction; we combine them into one 100 GB/s NIC per GPU, so "a
GPU's NIC" below means both. A domain has 64 of these links: 6.4 TB/s into the
fabric when they all run together.

::: figure cluster-network

At its core, a collective sends data between ranks. Its time depends on how
much data each GPU sends, how wide the pipe is (NVLink or InfiniBand), and the
topology the data moves in.

Take an all-gather, which FSDP and TP use. NCCL runs ours as a ring: the ranks
form a loop, and at every step each rank passes one share to the next, all at
once. After <i>n</i> &minus; 1 steps every rank holds every share:

::: figure ring-allgather-anim

Three details matter for timing it correctly.

**Many rings at once.** One ring cannot fill NVLink or InfiniBand, so NCCL runs
several. It splits each rank's data into chunks, one per **channel**, and each
channel is its own ring through every GPU of the group. The catch: each channel
is driven by one thread block pinned to one SM. NCCL typically runs 32
channels, so an all-gather occupies 32 of the GPU's 152 SMs ([[latency.2.3]]
shows what that costs the compute beside it).

::: figure nccl-channels-anim

**Who is the bottleneck: NVLink or InfiniBand?** Before this study I assumed
InfiniBand, at 100 GB/s per NIC against NVLink's 640 GB/s. But what counts is
the total NIC bandwidth a group can use, not one NIC's. Every GPU has its own
NIC, so when the parallelism config spreads a group over many GPUs of each NVL
domain, its rings leave through many NICs at once: a group with all 64 GPUs of
each domain has 64 NICs there, 6.4 TB/s, ten times NVLink. When the config
leaves a group only a few GPUs per domain, it gets only that many NICs, and
InfiniBand becomes the limit. With <i>k</i> GPUs of the group in each NVL
domain:

::: figure ib-rule-formula

In the animation, packets move at their link's speed, so they bunch on the
bottleneck:

::: figure nic-nvlink-anim

We checked the rule on a GB300 cluster with NVL domains of 4 or 8 GPUs, joined
by InfiniBand at the same 100 GB/s per GPU
([[methodology.5]]):

::: figure ib-rule-table

What sets the bandwidth is <i>k</i>, how many of each NVL domain's GPUs (so
NICs) the group uses, not how many GPUs the NVL domain has: <i>k</i> GPUs per
NVL domain give about <i>k</i> NICs' worth, whatever the number of NVL domains.

FSDP 512 + EP 64 has both cases. The dense weights are sharded over all 512
GPUs, so their FSDP group has 64 GPUs in every NVL domain, and 64 NICs to leave
through: NVLink is the limit. The experts' FSDP degree is only 8: EP 64 spreads
them over an NVL domain's 64 GPUs, so each expert shard's FSDP group is its 8
replicas, one per NVL domain. That ring has no NVLink hop at all and leaves each
domain through a single NIC: InfiniBand is the limit.

::: figure fsdp-placement

The difference is not how much data each moves but how many NICs carry it. EP
keeps the experts' share of a GPU's gathers small: per layer and microbatch
(FSDP 512, 8K), a GPU receives 1.26 GB of dense weights and 0.81 GB of its
expert shard, about 60 / 40. Yet the expert gather, with less data, takes 2.5
times longer:

| Per layer and microbatch | Received per GPU | NICs per NVL domain | All-gather |
|---|---|---|---|
| Dense weights | 1.26 GB | 64: NVLink speed | 4.0 ms |
| Expert shard | 0.81 GB | 1: about 82 GB/s | 9.9 ms |

The other cases on GB200:

::: figure gb200-ib-table

**Ring setup cost.** Each step of the ring also has a fixed cost before its data
moves: we measured 2.2 us per step over NVLink and 6.5 us across InfiniBand.
Small for one step, but a ring over 512 GPUs takes 511 sequential steps, about
2 ms per collective however little data it moves: half of the dense gather's
4.0 ms above. Together the two gathers take 13.9 ms, about as long as the
layer's forward (13.9 ms with its memory-bound work), so they barely hide; and
as [[latency.2.3]] shows, hiding is not free either. This is what holds
FSDP 512 back in [[ranking]].

> INSIGHT: Across NVL domains, bandwidth is set by how many NICs carry the traffic, not by how much data there is: k GPUs of a group in each NVL domain give it k NICs there. Placement that leaves a group one GPU per domain puts its whole ring on a single NIC.

So the model times an all-gather, and a reduce-scatter, which runs the same
ring, as:

::: figure fsdp-ib-formula

Here is how each parallelism's communication maps onto it.

**FSDP** is the case above. Inside a PP stage its group sits in one NVL domain,
so only NVLink counts.

**TP** all-gathers a layer's input before its column-parallel linears and
reduce-scatters after its row-parallel ones: the microbatch's activations,
tokens x 7,168 x 2 B. Its group stays inside an NVL domain, so its time is the
bytes each GPU moves, (TP - 1) / TP of the activation, over the measured NVLink
bandwidth at that message size. NCCL reaches 640 GB/s only for large messages,
so we read the measured curve rather than a flat number. At 8K with TP 2, the
activation is 117 MB: each GPU moves 59 MB at about 500 GB/s, 0.12 ms per
collective, and with the backward's pair about 0.5 ms per layer and microbatch.
A TP group of 2 to 8 GPUs makes the ring's few steps negligible, unlike FSDP's
512-GPU ring.

**CP** runs MLA's Ulysses all-to-alls around attention and passes KDA's
recurrent state between ranks. They also stay inside an NVL domain and are
timed the same way: bytes over the measured NVLink bandwidth at that size.
Both are small next to the layer.

**PP** sends each hop from one GPU to one GPU, so through one NIC: 90% of its
line rate in our measurements, at any number of NVL domains. [[latency.3]]
covers what a hop carries.

**EP** moves its tokens inside DistMoE's kernels, so it needs its own method
([[latency.2.2]]).

### EP's Dispatch and Combine

EP needs its own method. DistMoE has no NCCL all-to-all to time: it moves the
tokens inside its grouped-GEMM kernels, as loads and stores into the other
GPUs' memory. So there is nothing separate to overlap, and no collective to
measure. In our fake-process-group runs those loads and stores land in local
HBM, so the measured DistMoE time already includes moving the bytes, just at
HBM speed (8 TB/s) instead of NVLink's (about 900 GB/s per direction). We keep
the measured time and add the difference:

```
bytes leaving a GPU = local tokens x 16 x 3,584 x 2 B x (EP - 1) / EP
time per direction  = bytes / NVLink - bytes / HBM
```

Each token goes to 16 experts, and DistMoE sends it in Kimi K3's 3,584-wide
latent, in bf16. With balanced routing, (EP - 1) / EP of those rows go to
other GPUs. At 8K with FSDP 512 + EP 64, step by step:

- **Bytes:** 8,192 x 16 x 3,584 x 2 B = 0.94 GB per MoE layer and
  microbatch, of which 0.92 GB leave the GPU.
- **Time:** 0.92 GB takes 1.03 ms over NVLink and 0.12 ms in HBM: 0.91 ms
  more, per direction.
- **Passes:** dispatch and combine, in the forward, the backward, and
  DistMoE's recompute: 6 x 0.91 = 5.5 ms per MoE layer and microbatch.
- **Per step:** 92 MoE layers x 4 microbatches x 5.5 ms = **2.0 s**.

Profiles of a real 512-GPU run on GB200 (same NVLink bandwidth) showed DistMoE
about 1.7 s slower than our fake-process-group steps, so this simple term lands
close. It is slightly pessimistic: DistMoE overlaps part of the transfer with
its GEMMs, and we charge all of it.

An EP group larger than an NVL domain is where it bites. With PP 4, each
stage's 128 GPUs span two 64-GPU NVL domains, so half of each GPU's rows
cross InfiniBand, at about 90 GB/s instead of 900: the same term comes to
about **12 s per step** at 8K. That alone takes PP 4 out of contention in
[[ranking]].

> INSIGHT: When the all-to-all lives inside the kernels, time it as the bytes that leave the GPU: measure the kernels with a fake process group, where those bytes stay in HBM, and add their extra time over the real link. An EP group that spans NVL domains pays InfiniBand speed on half its rows.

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

**Across NVL domains**, FSDP's collectives slow the compute down the same way
(measured with NVL domains of 8: about 1.3x on the compute, 1.7x on the
collective), with the same formulas.

**PP's hops** cost the compute little: the NIC moves the data itself, so NCCL
takes one SM per side, and GEMMs on both the sending and the receiving GPU slow
down about 1.1x (memory-bound work barely at all; we charge 1.1x on all of it).
Whether a hop's time ends up on the critical path depends on the pipeline
schedule: with plain 1F1B it mostly does, with interleaving it mostly does not
([[latency.3]]). Either way, the compute that runs meanwhile pays the same
penalty at 1.1x (the hop's own slowdown, at most 1.2x, we leave out):

::: figure hop-formulas

TP and CP are charged the way TorchTitan runs them: TP with its eager async TP
linears (`AsyncTensorParallelTransform`), which overlap three of TP's four
collectives per layer with their GEMMs, and CP exposed, since Ulysses' all-to-alls
run in sequence with attention. [[ranking.5]] asks what overlapping the rest
would change.

> INSIGHT: Hiding a collective is not free. While it overlaps compute, both run slower, so a model that only checks whether communication fits behind compute calls configs free that are not.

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

The step time adds up each parallelism's collectives on top of the compute of
[[latency.1]]. Each parallelism has its own collectives, on its own link,
with its own compute to hide behind:

| Parallelism | Communication | Link | Hides behind |
|---|---|---|---|
| FSDP | all-gather of each layer's weights (forward, backward); reduce-scatter of its gradients (backward) | NVLink within a PP stage; without PP it spans both NVLink and InfiniBand | the neighbouring layer's compute (one layer ahead) |
| EP | token dispatch and combine, per MoE layer and pass | NVLink (EP 64 fits in one NVL domain) | nothing separate: DistMoE moves the tokens inside its own kernels ([[latency.2.2]]) |
| TP | all-gather before column-parallel linears, reduce-scatter after row-parallel ones | NVLink | with TorchTitan's async TP linears, the GEMMs of the projections it converts (in Kimi K3, the attention output projection and the shared expert); the gather before the attention projections stays exposed, and backward gathers it again instead of keeping it |
| CP | MLA: all-to-alls around attention (Ulysses); KDA: recurrent state between ranks | NVLink | nothing today: attention waits for its all-to-all, and the next op for the one after it |
| PP | activations and the AttnRes block stack between stages | InfiniBand (stages sit in different NVL domains) | nothing: on the critical path |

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
([[latency.1.3]]).

Each config runs the remat and offload its greedy path picked ([[memory.5]]),
so the model charges only what that pick recomputes: the dense layers' replay
under full remat, the attention kernels' replay when attention is recomputed,
and DistMoE's recompute in the MoE layers whose buffer was not bought back.
Each of these, and offload's slowdown, is calibrated on the measured 8K steps
of [[memory.4.1]] and scaled with each config's shapes.

## Notes
