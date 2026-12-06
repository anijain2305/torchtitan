# Fitting the Activations

This section covers step 2 of the playbook, and completes the memory half of the
performance model. Each config from [[weights]] leaves a budget for
activations; we size the activations, spend that budget on the fastest remat and
offload setting that fits, and end with every config that fits.

## How big are the activations?

Let's set up the problem for activations. First, a reminder of what they are:
the tensors the forward pass stashes for the backward pass to use later. With a microbatch of one sequence, PyTorch
stashes **746 GB at 8K** (and 6.0 TB at 64K), far more than a GPU's 297 GB.
Where does it go, at 8K?

| Stashed by | GB | Share |
|---|---|---|
| Routed experts | 420 | 56% |
| Attention (KDA and MLA) | 244 | 33% |
| Shared experts, norms, head, loss, layer 0 | 57 | 8% |
| Attention residuals | 25 | 3% |
| **Total** | **746** |  |

More than half of it is the routed experts. Each token goes to 16 experts, so
each of its expert intermediates is stashed 16 times over.

But this assumes no special kernels for the MoE layers. In practice, MoE
layers run on custom kernels, in our case
[DistMoE](https://github.com/meta-pytorch/dist_moe). DistMoE stashes the MoE
intermediates in one activation buffer shared by the whole model, whose size we
set at model init. At runtime, each MoE layer checks how much room is left in
the buffer. If there is enough, it stashes its inputs and its intermediates. If
not, it stashes only its inputs and recomputes the rest in backward. So with the
smallest buffer every MoE layer recomputes, and with a big enough one every
layer stashes. In between, the buffer size is a dial: the bigger the buffer,
the more MoE layers stash. Conceptually
this is rematerialization, built into the kernel and decided at runtime,
depending on how unevenly the tokens are routed.

Besides the intermediates, DistMoE keeps four more things:

- **Its inputs**, because that is what DistMoE recomputes from. These are
  ordinary saved tensors (DistMoE stashes them with `save_for_backward`), so
  they can be offloaded like any other activation. The activation buffer and
  the scratch below are preallocated, so they cannot.
- **Its output.** DistMoE manages its own recompute, so when the rest of a
  layer is rematerialized in backward (full remat, next section), DistMoE is
  not run again. The ops after it need its output to carry on the recompute,
  so the output stays stashed.
- **Its scratch**, a workspace for temporary tensors, reused by every layer.
  With uneven routing these temporaries can get big, so the scratch is sized
  for an imbalance of 4.
- **Its communication buffers.** These are symmetric buffers: every GPU in
  the EP group allocates the same buffers, and peers write directly into them
  over NVLink during dispatch and combine. They are sized for the largest
  microbatch, once for dispatch and once for combine: tokens x top-k (16) x
  latent width (3,584) x 2 bytes. That is 1.9 GB at 8K and 15 GB at 64K.

Let's look at the total activations at the two ends of the dial:

- **All stash** (a buffer big enough for balanced routing): every MoE layer
  stashes, nothing is recomputed. 683 GB.
- **All recompute** (the smallest buffer, today's default): every MoE layer
  recomputes, our counterpart to full remat for the routed experts, at the cost
  of a slightly longer backward. 368 GB.

::: figure activations-distmoe

Even stashing everything, DistMoE stashes less than PyTorch's 746 GB, scratch
included; recomputing everything, the intermediates are gone entirely. The
buffer size in between is a knob one can tune. We did not: we keep every MoE
layer recomputing, and [[activations.2.1]] explains why.

> NOTE: The meta point here is that a performance model must account for the implementation details of the components that dominate it. DistMoE changes both the memory footprint and the latency of the MoE layers, the most expensive and most dynamic part of the model. Leave it out early on, and your roofline can be way off.

That is our problem statement: at 8K, fit 368 GB of activations (2.9 TB at
64K) into whatever budget each parallelism config leaves.

## Use the leftover memory for activations effectively

Here is the general recipe I followed:

1. **Start simple:** no remat, no offload, one sequence per microbatch.
2. **If it fits** (rare at this size), grow the microbatch while it still fits:
   under FSDP, fewer, larger microbatches mean fewer rounds of gathers and
   reduce-scatters.
3. **If it does not fit** (our case: one 8K sequence is already more than a
   GPU), use two levers: rematerialization and offloading, applied greedily
   ([[activations.2.1]]), and context or tensor parallelism, which split each
   sequence ([[activations.2.2]]). For each CP or TP degree, find its best remat and
   offload setting, and let the ranking pick.

Let's look at each lever in more detail.

### Rematerialization and offloading

There are two ways to stash less, and both trade something for memory:

- **Rematerialization** (with [torch_remat](https://github.com/meta-pytorch/remat))
  does not stash a region's tensors; it recomputes them in backward, at the
  cost of the recompute time. We keep DistMoE's buffer at its smallest, so
  every MoE layer recomputes its intermediates ([[activations.1]]). It is one
  buffer for the whole model, not a per-layer choice. We make this choice
  because, per byte, recomputing those intermediates costs less than
  recomputing the projections and feed-forward linears, the regions our search
  chooses from (below). So when memory is tight, it is better spent on keeping
  those.
- **Offloading** stashes them in CPU memory instead: forward copies them out,
  backward copies them back, over the link between the GPU and its CPU (on a
  GB300, the C2C link to the Grace CPU). It costs bandwidth, and it is free as
  long as the copies hide behind compute.

*To go deeper on remat itself, I recommend the [torch_remat in TorchTitan
devlog](https://docs.pytorch.org/devlogs/distributed/2026-11-19-torch-remat-in-torchtitan/).*

This is a large search space: every layer has its own choices, and with PP
every rank has its own budget. We search it greedily, one layer and one region
at a time. Each layer's stash splits into four regions a policy can move:

- **core attention**, the attention kernel's saved state (with Ulysses CP, its
  all-to-all buffers too, [[activations.2.2]]);
- **the attention projections**;
- **the feed-forward linears** (shared experts, router, DistMoE's projections);
- **DistMoE's saved inputs**, which can only be offloaded, since DistMoE
  recomputes from them.

Each region can stay on the GPU, go to CPU memory, or be recomputed. A layer's
input always stays on the GPU, since every recompute starts from it. It could
be offloaded too: at 8K, where CPU memory has room left, that would free up to
18 GB per microbatch, but at 64K CPU memory is already full. We leave it out
to keep the search small. The greedy takes the move
that adds the least time per byte it frees, and repeats until the config
fits. Three details matter:

- **The peak is a moment.** With PP, a layer's activations count once for
  every microbatch alive on its rank at the rank's worst moment, and that
  count differs from layer to layer. So the same move frees different amounts
  of memory on different layers; [[activations.2.3]] works through an example.
  The greedy checks every moment of the schedule and takes the worst, rank by
  rank.
- **Offload has two budgets.** The copies must hide behind compute: the
  offloader copies layer *i* out while layer *i + 1* runs forward, and back
  while it runs backward. The bytes must also fit in CPU memory. We allow
  172 GB per GPU, what a 4-GPU host leaves after its own use. A
  chunk's last layer is never offloaded, since its reload is needed right
  away, with nothing to hide behind.
- **A margin.** We keep 10.7 GB of every GPU free: the memory model's
  largest error against measured peaks, which also leaves room for the
  optimizer's scratch (below).

> CAVEAT: The optimizer needs scratch too. In eager mode, it reuses the memory the activations just freed. With CUDA graphs, the forward-backward graph's private memory pool keeps its peak reserved, and DistMuon (which cannot be captured into the same graph today) needs its Newton-Schulz scratch on top. Our full-scale runs ran out of memory there three times. The margin is our room for it, rather than a model of its own.

When a move overshoots, the greedy buys back the moves whose undo saves the
most time per byte, layer by layer, until the next one would not fit. Moves
are a whole region of one layer, and under PP a region of an early layer is
alive for several microbatches at the peak, so a single move can free a lot.
Here is the third PP 16 rank at 8K, with remat only to keep the picture
simple:

::: figure greedy-buyback

The last freeing move recomputes a region worth 33 GB at the peak and lands
27 GB under the budget. Buy-back then undoes the two smaller moves before it,
which fit back in, and the rank ends 2 GB under the budget with 10% less
recompute time. Ordering moves by time per byte is still a heuristic, not an
optimum, but buy-back removes its most obvious waste.

A general insight that was new to me from this experiment: offloading is very
powerful. For FSDP + EP 64 at 8K, the greedy's pick adds 0.86 s per update
with offload (107 GB in CPU memory), against 1.45 s with remat only. If you are
not using the C2C link for anything else, it removes a good part of the memory
footprint for free.

> NUGGET: Offloading is free as long as it hides behind compute and fits in CPU memory, and that free budget is best spent on the bytes most expensive to recompute.

> CAVEAT: "Free" is what the model says, and what we measured at 4K (+3.7% from offloading the attention projections) and at 1M (+6 to +8% from offloading MLA's core attention). On one GPU, offload costs 1-2% at 8K and 4K, steady from the second step. But on 512 GB300s, the 8K offload runs started at a third of the speed without offload and were still speeding up after 12 updates. Those runs, and one 1M run that also sped up slowly, were the ones that pinned the most CPU memory (about 200 GB per GPU, after the offloader rounds each buffer up to a power of two), close to the host's limit. Pinning memory the kernel first has to reclaim is 15x slower, which fits, though we have not proven it. Hence the 172 GB host budget, which the runs that did not slow down stayed under.

Now look at FSDP + EP 64 at 64K. Nothing fits. Outside PyTorch, the GPU holds CUDA and NCCL's buffers (10 GB),
and DistMoE's communication buffers, now 15 GB, so after the margin PyTorch
has 261 GB. The fixed part (weights, one layer's backward
working set and DistMoE's activation buffer and scratch) already takes 222 GB
of it, and the layer inputs that
every recompute starts from are 141 GB on their own. The greedy offloads until
CPU memory is full and stops at 143 GB of activations, nearly four times the 39 GB
left. Is there another lever? Yes: context and tensor parallelism.

### Shrinking activations with Context and Tensor Parallelism

We saw earlier how TP shards the dense weights. Let's now look at what it does
to the activations. In pretraining, TP usually comes with *sequence
parallelism* (SP): the TP ranks share one microbatch, each keeps a shard of it
for the ops outside the TP GEMMs (norms, residual adds), and an all-gather or
reduce-scatter sits around each TP GEMM. So TP also cuts the activation memory,
roughly by the same degree.

*Context parallelism* (CP), on the other hand, targets long sequences. It
shards each sequence across the CP ranks, and adds a mechanism so that
attention still sees the whole sequence, such as an all-to-all (Ulysses) or a
ring of all-gathers for dense attention. We use Ulysses for MLA, and for KDA we
pass only its small recurrent state between ranks. So CP also cuts the
activation memory by its degree, inputs included, but it leaves the weights
untouched.

Two details for the memory model. Ulysses stashes its all-to-all buffers for
backward, and they are big: at 1M context they were 4.5x the attention
kernel's own stash, so we count them with core attention. Its all-to-all also
runs on NCCL, so it pays NCCL's buffers for every peer (see EP in [[weights.2.2]]): about
13 GB of every GPU at CP 32. And Ulysses has a
ceiling: it spreads MLA's heads over the CP ranks, so its degree cannot go past
the head count. The alternative, gathering MLA's keys and values from every
rank, materializes the whole context's keys and values on every GPU; at 1M
context and CP 128 that ran out of memory.

I admit this is a very short explanation of CP and TP. Here, the one takeaway
is that both cut the activations by about their degree. For the details, read
the [Ultra-Scale
Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) and the
background on linear attention.

At this point, it is also worth building a mental model of which one should be
faster. The answer: it depends.

- **What favors TP.** If FSDP's communication holds your config back, and EP
  has made the dense weights a big part of what FSDP moves (the flip we saw in
  [[weights.2.2]]), TP shrinks every all-gather and reduce-scatter to its shard, and the memory it
  frees can buy back some remat.
- **What it costs.** TP splits every GEMM, which runs less efficiently when
  split too far, and it communicates around every dense layer. CP communicates
  only around attention, and in the KDA layers just a small recurrent state.

So CP is an attractive choice for long contexts with linear attention, unless
FSDP's communication is what holds you back. And if you have been following
along, you guessed it: nugget time.

> NUGGET: With linear attention, CP communicates far less than TP. A linear-attention layer like KDA hands only a small recurrent state to the other CP ranks, however long the sequence, while TP communicates activations around every dense layer.

We follow the same approach for every config: go to reasonable CP and TP
degrees, and run the greedy search to fit each one into its activation budget.

### Pipeline Schedules and the Activation Footprint

As a reminder, we brought in PP because it makes ZeRO-1 affordable, which
saves FSDP's per-microbatch communication. The question now is how it affects
the activation footprint. It depends on the pipeline schedule.

[[weights.2.4]] introduced the two schedules this study keeps, 1F1B and
Interleaved 1F1B, and showed that interleaving barely changes a rank's
weights. Their activations are another story.

**1F1B.** Each stage holds 1/P of the layers, but up to P microbatches are
alive on the first stage, so it holds about one whole sequence's activations,
roughly the same as without PP.

**Interleaved 1F1B.** To keep every rank busy with `v` chunks each, the first
ranks start more microbatches before their first backward, so more
activations are alive at once.

How many? We count them from PyTorch's own schedule order, with TorchTitan's
default layer split. Here is each rank's memory at its worst moment at 8K: its
weights from [[weights.2.4]], DistMoE's scratch, and the activations of every
microbatch alive on it, with DistMoE recomputing and nothing else recomputed
or offloaded. Switch the PP degree and the schedule, and hover over a rank for
its numbers:

::: figure pp-schedule-explorer

Under 1F1B, the first rank holds about one microbatch's worth of activations,
as expected. Interleaving with `v = 2` raises that to 1.3 to 1.45x, and
`v = 4` gives part of it back (1.1 to 1.2x), because smaller chunks release
their microbatches sooner. Two things are easy to miss. The fullest rank is
not always rank 0: at PP 8 and 16 under interleaving it is rank 1, since rank 0
gives one slot of its first chunk to the embedding. And the gap between ranks
is large. At PP 8 with 1F1B, rank 0 is 168 GB over one GB300 while the last
three ranks fit with nothing recomputed; with `v = 2`, rank 1 is 313 GB over
and rank 7 only 33 GB. The measured peaks of a PP 8 run at 8K show the same
slope, from 261 GB on stage 0 to 177 GB on stage 7, which is why the greedy
picks a policy per rank.

**What this means for the greedy.** Recomputing a region costs the same time
in every layer: it is redone once per microbatch, 64 times per update at PP 8.
But the memory it frees depends on how many copies of that region are alive at
the rank's worst moment. Take rank 0 at PP 8 with `v = 2`. At its worst
moment, 15 microbatches have gone through its first chunk (layers 0-4) and
are waiting for their backward, but only 8 have gone through its second chunk
(layers 47-52), because those started later and their backward comes sooner.
So recomputing a region of layer 2 frees 15 copies of it, and the same region
of layer 50 frees only 8, for the same recompute time. Per byte freed, the
early chunk is almost twice as cheap, and the greedy recomputes there first.
Under 1F1B, every layer of a rank has the same count (8 on rank 0, down to 1 on
rank 7), so the difference is only between ranks. The worst moment can also
move: once the first chunk's regions are gone, the peak may shift to a moment
where the second chunk holds more. That is why the greedy re-checks every
moment after each move.

Here is what the greedy decides on every rank. For each chunk, the table
shows how many microbatches are alive at the rank's worst moment and how the
chunk's activations are split between kept on the GPU, offloaded and
recomputed; for each rank, its peak before and after, and the time it adds:

::: figure pp-greedy-explorer

At PP 8 with `v = 2`, every rank starts far over the budget, from 663 GB on
rank 1 to 351 GB on rank 7, and ends just under it. Rank 0 recomputes 59% of
its first chunk's activations but 43% of its second, the 15-versus-8 effect
above. Down the pipeline the counts fall, and so does the work: ranks 6 and 7
keep their last chunk entirely, and offload less, from 123 GB of host memory
per GPU on rank 1 to 37 GB on rank 7.

**Different ranks, different work.** A policy per rank means each rank
recomputes a different amount: rank 1 adds 1.4 s per update in recompute and
exposed copies, rank 7 only 0.3 s. But a pipeline runs at the pace of its
slowest rank: the others wait for it, and the waiting shows up as a larger
bubble. The step model captures this, since every stage's time includes its
own recompute, so the ranking in [[ranking]] pays for the imbalance. The
greedy cannot remove it by itself: ranks share neither HBM nor host memory,
so each rank minimizing its own time already gives the smallest time on the
slowest rank, and the imbalance comes from the early ranks holding more
microbatches. Here it costs about 0.4 s per update, around 1%. Schedules that
even out the microbatches in flight, like V-shaped ones where rank 0 also
runs the last chunk, are the natural fix; we did not model them.

> CAVEAT: On 512 GB300s at 8K, `v = 4` ran out of memory where `v = 2` fit, which this count does not predict. Each chunk brings its own CUDA graphs, and the most likely culprit is their memory pools, which the model leaves out.

There is a fascinating world of pipeline schedules out there, and I hope to learn it someday and extend this study to more of them. For now, this post is complex enough, so we stick with these two.

## What Parallelism Configs Fit

With all the pieces in place, here is the greedy's pick for every config, from
the training playbook's memory model. Each row shows the worst PP rank's peak
against its budget (one GPU's 297 GB, less CUDA and NCCL's buffers, DistMoE's buffers and the
10.7 GB margin), the CPU memory its offload uses, and how the four regions
([[activations.2.1]]) split between kept, offloaded and recomputed, by bytes.
"Added per update" is what the pick costs in recompute and exposed copies;
hover over a row for its per-layer counts. Both contexts use 32M tokens per
update, so that at 64K every data-parallel rank still gets a whole sequence;
the tables show 8K, and the toggle switches to 64K.

**FSDP + EP 64.** At 8K every split fits. The highlight is two sequences per
microbatch: half as many rounds of FSDP's gathers and reduce-scatters, paid for
with more offload and recompute (172 GB on the host, 61% of the bytes
recomputed). With CP 4, nothing needs to move at all. At 64K, as we saw, no
config fits without a split; CP 2 or TP 2 is enough.

::: figure fit-configs

**ZeRO-1 + PP**, with 1F1B (`v = 1`) and Interleaved 1F1B (`v = 2, 4`),
grouped by PP degree. PP 16 runs EP 32, since 64 does not divide its 32-GPU
stages. At 8K the PP picks look like the FSDP one: they offload the attention
projections (80-140 GB of CPU memory per GPU) and recompute the cheapest core
attention. Each rank holds only its stage's weights, which leaves more room for
activations: PP 8 with 1F1B adds only 0.05 s per update. Interleaving holds
more microbatches in flight, so most interleaved picks add 1 to 2 s. The worst rank is often not rank 0: the last stage also holds the loss, and
under interleaving rank 1 fills first. At 64K, PP needs CP 4 or more with EP 64.

::: figure fit-configs-pp

As promised in [[weights.2.3]], the ZeRO-1 + EP + TP configs are not here.

**How far to trust these numbers?** The memory model behind these tables is
calibrated on 79 per-rank peaks from 23 runs on 512 GB300s, from 4K to 1M
context: its mean error is 3.5 GB, its worst 12 GB. It calls 8 of 10 measured
fit-or-out-of-memory outcomes right. The misses are the interleaved `v = 4`
run above and a run that ran out of host memory (the model counts offloaded bytes, not the process's own CPU memory).
For a config you are about to launch, a dry run is the better oracle:
TorchTitan's fake process groups run one rank's real allocations on one GPU.
Use the model to prune, and the dry run to decide.

That brings us to the end of this section. We now have every config that fits
in memory, each with the remat and offload setting its greedy path picked to
trade memory for speed. The [[ranking]] puts them in order.



## Notes
