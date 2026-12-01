# Fitting the Activations

This section covers step 2 of the playbook, and completes the memory half of the
performance model. Each config from [[weights]] leaves a budget for
activations; we size the activations, spend that budget on the fastest remat and
offload setting that fits, and end with every config that fits.

## How big are the activations?

Let's set up the problem for activations. First, a reminder of what they are:
the tensors the forward pass stashes for the backward pass to use later. With a microbatch of one sequence, PyTorch
stashes **746 GB at 8K** (and 3.0 TB at 32K), far more than a GPU's 288 GB.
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
layer stashes. In between it is a dial: size the buffer at 30% of that range,
and about 30% of the MoE layers stash while the rest recompute. Conceptually
this is rematerialization, built into the kernel and decided at runtime,
depending on how unevenly the tokens are routed.

Besides the intermediates, three DistMoE allocations always count toward the
peak:

- **Its inputs**, because that is what DistMoE recomputes from.
- **Its output.** DistMoE manages its own recompute, so when the rest of a
  layer is rematerialized in backward (full remat, next section), DistMoE is
  not run again. The ops after it need its output to carry on the recompute,
  so the output stays stashed.
- **Its scratch**, a workspace for temporary tensors, reused by every layer.
  With uneven routing these temporaries can get big, so the scratch is sized
  for an imbalance of 4.

Let's look at the total activations for three buffer sizes, written as the
share of that range. We use this notation throughout the post:

- **+100%** (big enough for balanced routing): every MoE layer stashes, nothing
  is recomputed. 683 GB.
- **+30%**: 30% of the MoE layers stash, the rest recompute. 463 GB.
- **+0%** (the smallest buffer, today's default): every MoE layer recomputes,
  our counterpart to full remat for the routed experts, at the cost of a
  slightly longer backward. 368 GB.

::: figure activations-distmoe

Even at +100%, DistMoE stashes less than PyTorch's 746 GB, scratch included;
at +0% the intermediates are gone entirely.

> NOTE: The meta point here is that a performance model must account for the implementation details of the components that dominate it. DistMoE changes both the memory footprint and the latency of the MoE layers, the most expensive and most dynamic part of the model. Leave it out early on, and your roofline can be way off.

That is our problem statement: at 8K, fit up to 683 GB of activations into
whatever budget each parallelism config leaves.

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
  cost of the recompute time. DistMoE's buffer size from [[activations.1]] also sits here.
- **Offloading** stashes them in CPU memory instead: forward copies them out,
  backward copies them back, over the link between the GPU and its CPU (on a
  GB300, the C2C link to the Grace CPU). It costs bandwidth, and it is free as
  long as the copies hide behind compute.

*To go deeper on remat itself, I recommend the [torch_remat in TorchTitan
devlog](https://docs.pytorch.org/devlogs/distributed/2026-11-19-torch-remat-in-torchtitan/).*

This is a large search space, so we use a greedy approach. We did not put
serious effort into it, so it can very likely be improved. The idea is to rank
the steps by their overhead (recompute or offload time) per byte freed, and keep
applying the cheapest one until the activations fit under the budget set by the
parallelism config. The steps are discrete and can jump a lot, so the last one
may overshoot and free far more memory than needed. We can then undo some
earlier steps and win back some of their recompute or offload cost. Again, this
is a very simple recipe, and you can certainly come up with better ones.

Let's look at three different paths that fit FSDP + EP 64 at 8K into its
budget. The blue one is our greedy approach, and the other two show alternatives
that end up slower. To read the chart, start at the bottom right, with no remat
and no offload. Each line then applies its own steps in order.

::: figure remat-offload-frontier

- **Remat only.** Let DistMoE recompute, then recompute attention. It lands
  right on the budget line.
- **Greedy.** Take the step that frees the most memory for the least time:
  offload the attention projections and the feed-forward, as the copies hide
  behind compute; then let DistMoE recompute, and finally recompute attention.
  This overshoots, leaving a lot of memory unused, so we buy back some speed:
  we grow DistMoE's activation buffer, so that some layers keep their
  intermediates instead of recomputing them.
- **Full remat.** One step. It gets under the budget, but it is very slow.

A general insight that was new to me from this experiment: offloading is very
powerful. If you are not using the C2C link for anything else, it removes a
good part of the memory footprint for free.

> NUGGET: Offloading is free as long as it hides behind compute, and that free budget is best spent on the bytes most expensive to recompute.

Now look at the same config at 32K context (use the toggle at the top right).
To fit the budget, we have to go all the way to full remat, and offload the
block inputs on top, and full remat is slow. Is there another lever? Yes:
context and tensor parallelism.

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

Of the many PP schedules, this study keeps two, 1F1B and Interleaved 1F1B, and
for each we care about its bubble and its activation footprint.

**1F1B.** Each stage holds 1/P of the layers, but up to P microbatches are
alive on the first stage, so it holds about one whole sequence's activations,
roughly the same as without PP. But 1F1B suffers from pipeline bubbles: ranks
sit idle while the pipeline fills at the start of a step and drains at the end,
and with uneven stages, even the steady state has bubbles.

**Interleaved 1F1B.** To shrink 1F1B's bubble, Interleaved 1F1B cuts the
model into `v` times more, smaller chunks and assigns them to the ranks round
robin. With PP 8 and `v = 2`, rank 0 runs layers 0-5 and 48-53, rank 1 layers
6-11 and 54-59, and so on. Each rank stores the same weights, just in `v`
pieces, and the bubble shrinks by about `v` (we come back to this with the step
time). The price is memory: to keep every rank busy, the first rank starts more
microbatches before its first backward, so more activations are alive at once.
A larger `v` gives some of that back, because with smaller chunks, the
microbatches in flight are released sooner.

On the first rank, with attention recomputed at 8K:

::: figure pp-schedule-acts

There is a fascinating world of pipeline schedules out there, and I hope to learn it someday and extend this study to more of them. For now, this post is complex enough, so we stick with these two.

## What Parallelism Configs Fit

With all the pieces in place, here are the parallelism configs that fit our
budget. Each config walks the greedy path ([[activations.2.1]]) from left to right and
stops at the first state that fits (outlined). If that leaves memory to spare,
the spare memory buys back part of DistMoE's buffer, shown by the arrow in the
green cell. The buy-back sets how many MoE layers stop recomputing: "+30%"
means that instead of all of them recomputing, 30% now stash their
intermediates and 70% still recompute. "&ndash;": not needed after the pick. The
tables show 8K; use the toggle at the top right for 32K.


**FSDP + EP 64.** The table is mostly self-explanatory. The one row to point
out is the highlighted one at 8K, with 2 sequences per microbatch: half as many
microbatches means half as many rounds of FSDP's gathers and reduce-scatters, as
discussed earlier.

::: figure fit-configs

*Most values are estimates; the rest come from measured runs. "host full": the offload would not fit in the node's CPU
memory, so the path skips it; "OOM": that setting's measured run ran out of
memory. TP rows use TorchTitan's async TP and gather the attention input again
in backward instead of keeping it, so TP cuts the activations by its degree.*

Note that CP and TP let a config get away with less remat and offload. Whether
that pays off, or the extra FSDP communication from more microbatches outweighs
it, is for the rankings to tell.

**ZeRO-1 + EP 128 + TP**, the [[weights.2.3]] configs without FSDP. TorchTitan cannot
run ZeRO-1 without PP, so these rows are modeled. TP 4 leaves so little memory
for activations that it does not fit at all.

::: figure fit-configs-zero1

**ZeRO-1 + PP with 1F1B**, grouped by PP degree. PP 4 runs with real pipeline stages on four GPUs;
PP 8 and 16 use a PP model that matches the measured PP 4 to 0.2 GiB.

::: figure fit-configs-pp

**ZeRO-1 + PP with Interleaved 1F1B**, for the PP configs that fit with 1F1B:
the same weights per GPU, but the first rank holds more of each microbatch in
flight ([[activations.2.3]]), modeled the same way.

::: figure fit-configs-interleaved

That brings us to the end of this section. We now have every config that fits
in memory, each with the remat and offload setting its greedy path picked to
trade memory for speed. The [[ranking]] puts them in order.



## Notes
