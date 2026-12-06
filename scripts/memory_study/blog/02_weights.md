# Fitting the Weights

With the setup done, let's try to fit the model's weights on our cluster. This
section covers step 1 of the playbook, and starts the memory half of the
performance model. We find the parallelism configs whose weight footprint fits:
the persistent state (master weights, gradients and optimizer state) plus the
working set (the unsharded weights and gradients of the layers in flight).
Whatever is left of the GPU's memory is that config's budget for activations,
which [[activations]] then spends.

## What is the memory footprint we are dealing with?

First, let's grasp the magnitude of the problem. The total memory footprint
divides broadly into two parts: persistent state and activations.

**Persistent state.** Let's start with some napkin math. Kimi K3 has 2.78T
parameters. Stored in fp32, the weights alone are 11.1 TB, about 37 times one
GPU's 297 GB. But that is only a fraction of what a training run has to store.

*A note on terminology: "weights" means all of the parameters; Kimi K3's few
biases and norm scales are a negligible share.*

For the whole run, training keeps three things per parameter: the fp32 master
weight, its fp32 gradient, and the optimizer state (Muon keeps one fp32
momentum buffer). That is 12 bytes per parameter:

|  | Bytes per parameter | Kimi K3 |
|---|---|---|
| Master weights (fp32) | 4 | 11.1 TB |
| Gradients (fp32) | 4 | 11.1 TB |
| Optimizer state (Muon, fp32) | 4 | 11.1 TB |
| **Total** | **12** | **33.4 TB** |

That totals 33.4 TB, about 112 times one GPU's 297 GB: a huge footprint, and we
have not even counted the activations yet.

**Stashed activations.** These are the tensors the forward pass keeps for the
backward pass (through `save_for_backward` in an `autograd.Function`, and the
same mechanism inside PyTorch's own ops). We look at them in detail later.
Without any rematerialization, offloading or DistMoE, one sequence stashes
746 GB at 8K and 6.0 TB at 64K. We measure them with a simple pair of
[saved-tensor hooks](https://docs.pytorch.org/tutorials/intermediate/autograd_saved_tensors_hooks_tutorial.html).

All of this is deliberately simple: no parallelism, no remat, no offloading
yet. Here is all of it:

::: figure memory-by-kind

*Log2 axis: each gridline is a factor of 2, so halving something (say, sharding
it over 2 GPUs) shortens its bar by exactly one gridline. The labels mark powers
of 10. The dashed line is one GPU.*

The key takeaway is the magnitude. The whole cluster has 512 x 297 GB = 152 TB, and
the persistent state alone fills more than a fifth of it. The stashed activations of a
single 8K sequence, 746 GB, are 2.5 times one GPU. It is an understatement to
call this model memory hungry!

## Shrinking the weight footprint: ZeRO/FSDP, EP, TP and PP

Alright, time to roll up our sleeves! Let's shard the persistent state and fit
it on our cluster.


We start with plain data parallelism over all 512 GPUs. On its own, data
parallelism only multiplies the problem: every GPU holds the whole model. What shards the
persistent state across those 512 copies is [ZeRO](https://arxiv.org/abs/1910.02054).

### Sharding the weights with ZeRO / FSDP

ZeRO comes in three stages, each sharding one more thing:

- **ZeRO-1** shards the master weights and the optimizer state.
- **ZeRO-2** also shards the gradients.
- **ZeRO-3** also shards the *compute weights*, the copy the matmuls run on and
  part of the *working set* (more on that below). This is what PyTorch's [FSDP](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) does by default, as
  long as you are not using pipeline parallelism (under PP it uses ZeRO-1, as we will see later). So I
  use "ZeRO-3" and "FSDP" interchangeably.

Let's apply them one at a time and watch what happens to the memory per GPU
(green: less than the row above, red: more).

::: figure zero-table

**No sharding.** Our problem statement. Every GPU holds all 33.4 TB of
persistent state.


**ZeRO-1.** Sharding the master weights and the optimizer state divides both by
512: the two green cells under persistent state. A big improvement! But what is
going on with the working set? This is where working from first principles pays
off. Once the master weights are sharded, how does a GPU run the model?
Specifically, where does it get the weights from? Each GPU all-gathers the full
compute weights from the shards, once per step, and keeps them for the whole
step: *that copy is the working set*. We compute in MXFP8, so most compute
weights take 1 byte per parameter, which is why it is close to 2.79 TB, about
one byte per parameter. Keep an eye on the working set; it matters a lot in a performance
model. Overall, ZeRO-1 takes us from 33.4 TB per GPU to 14.0 TB.

Note that communication costs memory of its own. Each NCCL communicator
allocates buffers for its ring and tree algorithms; on our cluster we measured
1.07 GB per communicator. A config uses several (FSDP, EP, CP, PP, the
optimizer's groups), 8 in our experiments. With CUDA's own context, we round
this overhead up to 10 GB per GPU (the table's CUDA + NCCL column), to stay a
little on the conservative side.
It is worth remembering that communicators are not free: NCCL's all-to-all for
EP 64 costs far more (more on that in EP below), a problem DistMoE sidesteps.


**ZeRO-2.** Now the gradients are sharded too, so the persistent gradients
divide by 512. All good! But again the working set takes a hit. Backward
produces each layer's full gradient before reduce-scattering it to the shards,
and to hide that communication, the reduce-scatter of the previous layer runs
while the current layer computes. So at the peak a GPU holds two layers' full
gradients, in fp32: 242 GB. Still, we keep going down, to 3.11 TB per GPU.


**ZeRO-3.** Finally, our very own PyTorch FSDP shards the compute weights as
well. The trick mirrors the reduce-scatter: FSDP all-gathers the next layer's
weights while the current layer computes, so it holds two layers' worth of
weights. In MXFP8 that is 60.5 GB, about a quarter of the fp32 gradients. We
get very close, 387 GB, but that is still over the 297 GB of one GPU.

Now for something interesting. Suppose we had 1,024 GPUs instead of 512. What
would the ZeRO-3 row look like? The persistent state halves, sure. But what
about the working set? Does it budge? No. Each GPU still holds two
whole layers in flight, however many GPUs share the shards. Time for our first
nugget:

> NUGGET: FSDP's working set sets a floor that more GPUs cannot lower. With infinitely many GPUs the persistent state per GPU goes to zero, but Kimi K3 would still need 302 GB per GPU for the two layers in flight (242 GB of gradients plus 60.5 GB of compute weights), more than a GPU holds, before counting a single activation.

So FSDP is not enough. We need to shrink the working set itself. Almost all of
it is experts, and I like to think the people who first scaled MoE models hit
this same wall. Their answer was expert parallelism.

### Shrinking the expert weights with EP

**How EP shards.** EP does not need GPUs of its own. It is carved out of the
same 512 GPUs that FSDP shards over. Let's take EP 64 as an example. Each
layer's 896 experts are divided into 64 groups of 14, and each group is then
FSDP-sharded over the remaining 512 / 64 = 8 GPUs. The dense layers do not
take part in EP. They stay FSDP-sharded over all 512 GPUs.


So for the persistent state, nothing changes compared to FSDP (ZeRO-3): each
GPU still holds a 1/512 shard. What changes is what each GPU **gathers** for a
layer, its working set: only its group's 14 experts, instead of all 896. The
working set shrinks dramatically, from 302 GB to just 11.0 GB, bringing the
total down to 95.3 GB per GPU, well under one GPU.

::: figure zero-ep-table

EP's cost is its all-to-alls, which sit on the critical path. They can be so
expensive that serious training runs use custom kernels like DistMoE
(introduced later) to overlap them with the routed experts' own compute.
On NCCL they would cost memory too: NCCL keeps buffers for every peer of an
all-to-all, about 26 GB per GPU at EP 64. DistMoE writes straight into its
peers' symmetric memory and avoids them ([[methodology.3]] has the measurements).

**Wait, why pair EP with FSDP and not with TP?** My colleague Tianyu asked me
this question at this point in my walkthrough. If you are
stumped like I was, look at how EP changes the makeup of the working set.
Without EP, the routed experts are 98% of it. With EP, each GPU gathers only
1/64 of them, while the dense layers stay the same, so their share grows to 58%:

::: figure working-set-flip

*EP shrinks the experts' part of the working set 64x, from 296 GB to 4.6 GB,
while the dense layers stay at 6.4 GB, so the dense layers become the larger
part. Percentages are each part's share of that config's working set.*

This flip is what Tianyu was pointing at. TP shards the dense layers. Before
EP they were 2% of the working set, so TP had little to gain. After EP they are
the larger part, and TP can go after them. So, let's take a step back from FSDP
and explore TP.

### Shrinking the dense weights with TP

**How does TP sharding work?** EP was carved out of the FSDP axis. TP instead
gets an axis of its own, because it splits the model in a different way.
Conceptually, though, its weight sharding is much like EP's: TP first splits
the dense weights, and each TP shard is then FSDP-sharded over the FSDP axis.
With TP 2, the mesh is 256 (FSDP) x 2 (TP), and a TP-sharded parameter is still
split 2 x 256 = 512 ways, so the persistent state per GPU does not move.

The interesting question is how TP works inside the MoE layers. TorchTitan has
no expert TP. Instead, **the TP ranks become EP ranks**: EP is carved out of the
FSDP and TP axes together. With EP 64 and TP 2, each group of 14 experts is
still FSDP-sharded over 8 GPUs. So TP changes nothing for the experts; it only
shrinks the dense part.


**What TP buys.** For memory under FSDP + EP, not much: the dense part of the
working set is already small. TP has more to go after under ZeRO-1, which we
discarded earlier. So let's bring ZeRO-1 back and pair it with EP instead of
FSDP. With EP 64, the experts' gradients drop to 170 GB while the dense ones
stay at 227 GB, so the dense part is now the larger one, and TP's to shrink.

::: figure ep-tp-table

- **EP 64: too little room.** The boxed parts are what TP cannot touch (CUDA
  and NCCL's buffers included). They add up to 272 GB, leaving 25 GB of the
  GPU's 297 GB, and even at TP 8 the dense part needs 61 GB.
- **EP 128: too slow.** The part TP cannot touch drops to 166 GB, which leaves
  plenty of room. But an EP group of 128 spans two NVL domains, so half of
  DistMoE's traffic would cross InfiniBand ([[latency.2.1]]). TorchTitan also
  cannot run ZeRO-1 without PP today.

So we skip ranking these configs. Does that make TP useless? No. In this model
TP does not pay off for the weights: under ZeRO-1 there is no room for it, and
FSDP is what shrinks the weight footprint. But TP also splits each sequence,
which shrinks the activation footprint. Once FSDP has made the weights small,
that is where TP earns its place, as we will see in [[activations.2.2]].

### Shrinking the weights with PP

Before we turn to activations, let's look at pipeline parallelism (PP). PP is
known to be complex, because the training system is no longer SPMD: you have to
send data between pipeline stages, balance the stages, pick a pipeline schedule,
and more. So why take on all that complexity when an FSDP config already fits in
memory? The reason is FSDP's communication. FSDP gathers and reduce-scatters
every layer for every microbatch. If there is not enough compute to hide it,
that communication is exposed; and even when it is hidden, it slows down the
compute it overlaps with (as we will measure later). If that is the case in your
pretraining run, PP becomes an attractive option.

**How PP shards.** PP splits the layers into stages, and each stage owns a group
of GPUs, within which it is SPMD. With PP 8, for example, each stage holds 12 of
the 93 layers on 64 GPUs. Everything we have seen so far then happens *inside* a
stage: ZeRO-1 shards the stage's master weights and optimizer state over its
GPUs, EP spreads the stage's experts over them, and the same goes for TP and CP
(discussed later).

The interesting part is that PP makes ZeRO-1 affordable. Let's see how, by
comparing ZeRO-1 + EP 64 from [[weights.2.3]] with ZeRO-1 + PP on the rank
that holds the most weights. ZeRO-1 + EP 64 keeps 102 GB of compute weights and 397 GB of unsharded
gradients alive for the whole step, for a total of 559 GB per GPU. Now look at
the PP rows:

- The master weights and optimizer state stay roughly the same, 1/512 of the
  model each.
- But a GPU now keeps compute weights and gradients only for its stage's
  layers. At PP 8, that is 12 of the 93 layers: 13 GB of compute weights and 50
  GB of gradients, about 8x less.

::: figure pp-weight-table

Time for a nugget:

> NUGGET: PP makes ZeRO-1 affordable. The persistent shards stay at 1/512, but everything ZeRO-1 keeps unsharded for the whole step, the compute weights and the gradients, shrinks to one stage's worth. That is how PP avoids FSDP's per-microbatch communication, and why TorchTitan's FSDP defaults to ZeRO-1 under PP.

The table above shows the rank with the most weights, but not every rank holds
the same. Which layers land on which rank depends on the pipeline schedule. We
look at two schedules; here is a short description, and [[latency.3.1]] shows
them in more detail:

- **1F1B.** Each rank holds one contiguous chunk of the layers. Ranks sit idle
  while the pipeline fills at the start of a step and drains at the end; this
  idle time is the pipeline bubble.
- **Interleaved 1F1B.** To shrink the bubble, the model is cut into `v` times
  more, smaller chunks, assigned to the ranks round robin. With PP 8 and
  `v = 2`, rank 0 runs the embedding and layers 0-4, then layers 47-52; rank 1
  runs layers 5-10 and 53-58, and so on. The bubble shrinks by about `v`.

Here is where each layer lands with TorchTitan's default split (the embedding
takes one layer's slot on the first chunk, and the norm and LM head take two on
the last), and what each rank keeps. Hover over a rank for its numbers, and
switch the PP degree and the schedule:

::: figure pp-rank-explorer

Interleaving moves layers around but barely changes the weights: each rank
still holds about 1/P of the layers, just in `v` pieces, and at PP 8 no rank
moves by more than about 3 GB. What it does change is the activations, as we will
see in [[activations.2.3]]. And the ranks do not have the same room for
activations: at PP 8, the last rank has about 12 GB more than the others, and
at PP 16, about 24 GB.

That wraps up the weights. We have a few candidates that fit in memory; next,
[[activations]] fits the activations in the budget each one leaves.


## Notes
