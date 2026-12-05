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
parameters. Stored in fp32, the weights alone are 11.1 TB, about 39 times one
GPU's 288 GB. But that is only a fraction of what a training run has to store.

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

That totals 33.4 TB, about 116 times one GPU's 288 GB: a huge footprint, and we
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
it over 2 GPUs) shortens its bar by exactly one gridline. The dashed line is one
GPU.*

The key takeaway is the magnitude. The whole cluster has 512 x 288 GB = 147 TB, and
the persistent state alone fills a quarter of it. The stashed activations of a
single 8K sequence, 746 GB, are 2.6 times one GPU. It is an understatement to
call this model memory hungry!

### How much of the 288 GB can PyTorch use?

One more number before we start sharding: the budget itself. A GB300 is sold
as 288 GB, and the driver reports 297 GB usable (276.6 GiB). But not all of
it is PyTorch's. CUDA keeps a context, and NCCL keeps buffers for every
communicator, outside PyTorch's allocator. On our first full-scale runs, an
out-of-memory error at 224 GiB allocated, on a GPU with 276.6 GiB, is what made
us look.

We measured where it goes on one GB300 node:

- **CUDA context:** about 0.7 GB.
- **NCCL ring and tree buffers:** about 1.07 GB per communicator. A config uses
  several (FSDP, EP, CP, PP, the optimizer's groups); we count 8.
- **NCCL all-to-all buffers:** about 0.41 GB per peer. NCCL gives every NVLink
  peer 32 channels on a GB300 (two per link, 18 links, capped at 32), each with
  its own buffers, and it only lowers that when a communicator spans more than
  one NVL domain. An all-to-all over 64 GPUs inside one NVL domain has 63
  peers: about 26 GB.
- **About 18 GB we have not attributed yet.** Our full-scale DistMoE runs hold
  this much more outside PyTorch than the parts above and DistMoE's own
  communication buffers explain (those scale with tokens, so we count them
  with the activations in [[activations.1]]). The runs without DistMoE don't
  show it. We fit it to the runs rather than guess where it goes.

::: figure hbm-budget

*CUDA graph capture adds almost nothing outside PyTorch (2 MB in our
measurement). Capping NCCL's channels per communicator shrinks its buffers
(8 channels: 2.1 to 0.5 GB per communicator) but cuts all-to-all bandwidth by 3x on 4 GPUs, so
it only suits communicators off the critical path.*

So with DistMoE, PyTorch gets about 269 GB, not 288 GB (less DistMoE's
communication buffers, which we count with the activations), and a config that
runs its EP or CP all-to-alls on NCCL gets less: 249 GB with EP 64 and Ulysses
CP 32. Time for a nugget:

> NUGGET: On a GB300, every NVLink peer of an NCCL all-to-all costs about 0.4 GB of HBM in NCCL's buffers, before a single activation. An EP 64 all-to-all inside one NVL domain holds about 26 GB of every GPU.

> CAVEAT: The optimizer needs scratch too. In eager mode, it reuses the memory the activations just freed. With CUDA graphs, the forward-backward graph's private memory pool keeps its peak reserved, and DistMuon (which cannot be captured into the same graph today) needs its Newton-Schulz scratch on top. Our full-scale runs ran out of memory there three times. We leave room for it in [[activations]] with a fixed safety margin rather than a model of its own.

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


**ZeRO-2.** Now the gradients are sharded too, so the persistent gradients
divide by 512. All good! But again the working set takes a hit. Backward
produces each layer's full gradient before reduce-scattering it to the shards,
and to hide that communication, the reduce-scatter of the previous layer runs
while the current layer computes. So at the peak a GPU holds two layers' full
gradients, in fp32: 242 GB. Still, we keep going down, to 3.10 TB per GPU.


**ZeRO-3.** Finally, our very own PyTorch FSDP shards the compute weights as
well. The trick mirrors the reduce-scatter: FSDP all-gathers the next layer's
weights while the current layer computes, so it holds two layers' worth of
weights. In MXFP8 that is 60.5 GB, about a quarter of the fp32 gradients. We
get very close, 377 GB, but that is still over the 288 GB of one GPU.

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
persistent state plus working set down to 85.3 GB, way under the 269 GB
PyTorch can use, and leaving about 180 GB for activations.

::: figure zero-ep-table

EP's cost is its all-to-alls, which sit on the critical path. They can be so
expensive that serious training runs use custom kernels like DistMoE
(introduced later) to overlap them with the routed experts' own compute.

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

> NOTE: The TP direction is mostly an exercise in building the mental model. TP puts communication on the critical path in every one of the 93 layers, on top of EP's all-to-alls, so you would expect it to be slow. Measured, it is not that simple: at 1M context, TP 2 x CP 16 ran within 2% of CP 32 on 512 GB300s. Two practical limits keep the degree low today, though: DistMuon in TorchTitan does not support TP yet, and MXFP8's 32 x 32 weight blocks do not divide KDA's `beta` projection at TP 4 (96 heads / 4 = 24 rows), so TP 4 and above must keep it in bf16.

Spoiler alert: TP shows up again later, to shrink the activations. For now,
let's carry on shrinking the weights.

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
working set is already small. So let's go back to a clean slate and start from ZeRO-1,
which we discarded earlier.

::: figure ep-tp-table

Let's get our bearings with two rows: plain ZeRO-1, and ZeRO-1 + EP 64 without
TP. Here is the flip again. Under plain ZeRO-1, the experts are 98% of the
gradients. Add EP 64 and their gradients drop to 170 GB, while the dense
gradients stay at 227 GB. The compute weights flip the same way. Now TP has
something to go after: the dense part.

But with EP 64 there is little room for it. The boxed parts are what TP cannot
touch, and they add up to 262 GB, leaving only 7 GB of the 269 GB PyTorch can
use. That is not enough for the dense part at any TP degree, not even TP 8.

So we raise EP to 128. The part TP cannot touch drops to 156 GB, and now TP has
room: TP 4 fits with 20 GB to spare, and TP 8 with 52 GB.

### Shrinking the weights with PP

Before we turn to activations, let's look at pipeline parallelism (PP). PP is
known to be complex, because the training system is no longer SPMD: you have to
send data between pipeline stages, balance the stages, pick a pipeline schedule,
and more. So why take on all that complexity when an FSDP config already fits in
memory? The reason is FSDP's communication. FSDP gathers and reduce-scatters
every layer for every microbatch. If there is not enough compute to hide it,
that communication is exposed; and even when it is hidden, it slows down the
compute it overlaps with (as we will measure later). If that is the case in your
pretraining run, PP becomes an attractive option. It is a question of context
length, though: on 512 GB300s, PP won at 4K and 64K, while plain FSDP won at
16K, 256K and 1M, where the bubble and CP's costs outweighed FSDP's exposed
communication. [[ranking]] comes back to this.

**How PP shards.** PP splits the layers into stages, and each stage owns a group
of GPUs, within which it is SPMD. With PP 8, for example, each stage holds 12 of
the 93 layers on 64 GPUs. Everything we have seen so far then happens *inside* a
stage: ZeRO-1 shards the stage's master weights and optimizer state over its
GPUs, EP spreads the stage's experts over them, and the same goes for TP and CP
(discussed later).

The interesting part is that PP makes ZeRO-1 affordable. Let's see how, by
comparing ZeRO-1 + EP 64 from [[weights.2.3]] with ZeRO-1 + PP on its first
stage. ZeRO-1 + EP 64 keeps 102 GB of compute weights and 397 GB of unsharded
gradients alive for the whole step, for a total of 549 GB per GPU. Now look at
the PP rows:

- The master weights and optimizer state stay roughly the same, 1/512 of the
  model each.
- But a GPU now keeps compute weights and gradients only for its stage's
  layers. At PP 8, that is 12 of the 93 layers: 13 GB of compute weights and 53
  GB of gradients, about 7.5x less.


::: figure pp-weight-table

Time for a nugget:

> NUGGET: PP makes ZeRO-1 affordable. The persistent shards stay at 1/512, but everything ZeRO-1 keeps unsharded for the whole step, the compute weights and the gradients, shrinks to one stage's worth. That is how PP avoids FSDP's per-microbatch communication, and why TorchTitan's FSDP defaults to ZeRO-1 under PP.

That wraps up the weights. We have a few candidates that fit in memory; next,
[[activations]] fits the activations in the budget each one leaves.


## Notes
