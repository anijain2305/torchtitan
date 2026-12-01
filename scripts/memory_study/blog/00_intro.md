# What Is the Fastest Way to Train Kimi K3 on 512 GB300s?

We, the TorchTitan team, recently pondered this question. GPU clusters (even
512 GB300s) are exorbitantly expensive, so before a hero run, how do you gain
confidence that the parallelism config you picked is performant? And how do you
know what you left on the table? The answer: a performance model, built from
first principles.

I am writing this with two goals in mind:

- **To encourage you to build a performance model like this yourself.**
  Understanding the parallelisms from first principles is very satisfying!
- **To share a systematic recipe for finding performant parallelism configs:**
  one that finds and ranks the configs by modeling a training step end to end.
  I have come across bits and pieces of such a recipe in my reading, but never
  the whole thing, so I think it is worth sharing.

A disclaimer: I am new to distributed training, and this is my first attempt at
performance modeling, so you may well find inefficiencies. Your feedback is very
welcome: email me at jainanimesh2305@gmail.com with the subject "Kimi K3
Performance Model".

## Why I wrote this blog

Everyone knows the prerequisite reads for distributed training, the two
classics: the [Ultra-Scale
Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) and [How
to Scale Your Model](https://jax-ml.github.io/scaling-book/). They taught me the
parallelisms. Yet I found myself grasping at straws in our team meetings. Being
new to distributed training, I struggled to follow the conversations: when to
reach for pipeline parallelism instead of FSDP, or the nuances of context versus
tensor parallelism. My colleagues had internalized rules of thumb that I could
not pick up from the two books alone. This post was born out of curiosity (or
FOMO, if you prefer).

And I am glad I did this exploration, because it gave me the epiphanies that
others earned over years of working on distributed training. These **nuggets**
(a word I borrowed from the very talented Driss Guessous's
[blog](https://drisspg.github.io/nuggets/)) were the real wins: they accelerated
my learning, so that I can now reason about parallelism with more confidence.

I also want to give a shout-out to Edward Yang's excellent [walkthrough of
DeepSeek-V3](https://deepseek-v3.ezyang.com/index.html) and its roofline. It was
a large part of what inspired this study, and this post is a similar exercise,
with two aims of its own: finding these nuggets, and working out what a mental
model for performance modeling should look like.

## The recipe

The post turned out to be long, so here is the tldr of the approach

1. **Find every parallelism config that fits in memory.** As you will see later, parallelism
   configs trade persistent memory (weights, gradients, optimizer state) against
   activation memory, so for each config the persistent memory sets the budget
   left for activations.
2. **Spend the leftover memory well.** For each config, pick the activation
   checkpointing ([torch_remat](https://github.com/meta-pytorch/remat)) and
   [activation offloading](https://github.com/pytorch/torchtitan/blob/main/torchtitan/distributed/ACTIVATION_OFFLOAD.md)
   setting that is fastest while still fitting that budget. All of this can be
   measured on a single GPU with
   [fake-process-group runs](https://github.com/pytorch/torchtitan/blob/main/docs/debugging.md#fake-backend-debugging),
   which run one rank of the full cluster.
3. **Build a latency model for compute and communication.** For compute, measure
   the kernels at each config's real shapes (fake-process-group runs again),
   and keep the ideal roofline as a sanity check that those kernels are
   reasonable. For communication, measure your cluster's bandwidths, and measure
   the overlap penalty too: *hiding communication behind compute is not free*.
4. **Rank the configs** by their predicted step time.
5. **Validate the top few** with real runs, as precisely as you need.

Note that this is a paper study: we could not keep the 512-GPU cluster, so the final
rankings were never validated end to end on it. Fortunately, we could check
parts of it: the model ranks seven earlier 512-GPU runs on GB200s in their
measured order, and a real PP 8 run on GB300s lands within 1% of its
prediction. Beyond that, every number that could
be measured was measured on real GB300s: mostly through fake-process-group runs
on a single node, plus short runs on up to 32 GPUs across hosts to measure
communication.

## How this post is organized

- **Kimi K3 primer:** the model, the cluster and the training run.
- **The memory problem:** what each parallelism shards, which configs fit, and
  how to spend the memory that is left on remat and offload.
- **The latency model:** compute at each config's shapes, and what
  communication really costs once it overlaps with compute.
- **Rankings:** which config wins, why, and how far to trust the ranking.
- **Closing thoughts:** the answer, and the lessons worth carrying to the next model.


This post is the result of many people's help; see the
[thank-yous at the end](#sec-thanks).

## Notes
