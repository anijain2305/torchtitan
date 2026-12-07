# What Is the Fastest Way to Train Kimi K3 on 512 GB300s?

This is a question that we, the TorchTitan team, had to answer recently. GPU clusters
(even 512 GB300s) are exorbitantly expensive, so before a hero run, how do you gain
confidence that the parallelism config (how you shard your model) you picked is performant? And how do you
know what you left on the table? The answer: a performance model, built from
first principles, and a playbook for using it.

## Why I Wrote This

I am writing this with two goals in mind:

- **To encourage you to build a performance model like this yourself.**
  Understanding the parallelisms from first principles is very satisfying!
- **To share a playbook for finding performant parallelism configs.** It builds
  a performance model of a training step end to end, from memory to step time,
  and uses it to rank the parallelism configs. I have come across bits and pieces of such a
  playbook in my literature reading, but never the whole thing, so I think it is worth
  sharing.

*A disclaimer: I am new to distributed training, and this is my first attempt at
performance modeling, so you may find inefficiencies. Your feedback is very
welcome: please [open an issue](https://github.com/anijain2305/anijain2305.github.io/issues).*

Everyone knows the prerequisite reads for distributed training, the two
classics: the [Ultra-Scale
Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) and [How
to Scale Your Model](https://jax-ml.github.io/scaling-book/). They taught me the
parallelisms. Yet I found myself grasping at straws in our team meetings. Being
new to distributed training, I struggled to follow the conversations: when to
reach for pipeline parallelism instead of FSDP, or the nuances of context versus
tensor parallelism. My colleagues had internalized rules of thumb that I could
not pick up from the two books alone. This post was born out of curiosity (or
FOMO, if you prefer). I wanted to work out those rules of thumb from first
principles.

And I am glad I did this exploration, because I was finally able to internalize
those rules of thumb. For me, these **nuggets** (a word I borrowed from the very
talented Driss Guessous's [blog](https://drisspg.github.io/nuggets/)) are the
real wins. They accelerated
my learning, so that I can now reason about parallelism with more confidence.
For example, working from first principles, it became evident that FSDP alone
cannot fit Kimi K3 even with infinitely many GPUs, and that led me straight to
expert parallelism.

I also want to give a loud shout-out to [Shuhua Yu](https://x.com/shuhuayu_), who did the hard job of
actually pretraining Kimi K3 on 512 GB300s and babysitting many different
parallelism configs. Along the way, he found and fixed many subtle issues that
this post and its performance model silently benefit from. I also used the
results of his runs to validate and refine parts of the performance model. A
huge thanks for his work.

Another shout-out goes to [Edward Yang](https://x.com/ezyang)'s excellent [walkthrough of
DeepSeek-V3](https://deepseek-v3.ezyang.com/index.html) and its roofline. It was
a large part of what inspired this study. Go read it if you have not already!

*An AI disclaimer: the figures and interactive visuals were generated with
Claude Opus 5.5. All of the text was written by me first, and then polished
with Claude.*

## The Playbook in Four Steps

The post turned out to be long, so here is the playbook in short. Steps 1 and 2
find all the parallelism configs that fit in memory, and step 3 estimates their
step times; together, they make up the performance model. Step 4 ranks the
configs.

1. **Find every parallelism config whose weight footprint fits** ([[weights]]).
   The weight footprint is the persistent state (master weights, gradients,
   optimizer state) plus the working set (the unsharded weights and gradients of
   the layers in flight). As you will see later, parallelism configs trade the
   weight footprint against activation memory. So for each parallelism config,
   the weight footprint decides what is left for activations.
2. **Spend the leftover memory well** ([[activations]]). For each parallelism config, pick the activation
   checkpointing ([torch_remat](https://github.com/meta-pytorch/remat)) and
   [activation offloading](https://github.com/pytorch/torchtitan/blob/main/torchtitan/distributed/ACTIVATION_OFFLOAD.md)
   setting that is fastest while still fitting that budget. All of this can be
   measured on a single GPU with
   [fake process group (fake PG) runs](https://github.com/pytorch/torchtitan/blob/main/docs/debugging.md#fake-backend-debugging),
   which run one rank of the full cluster.
3. **Build a latency model for compute and communication** ([[latency]]). For compute, measure
   the kernels at each config's real shapes (fake PG runs again),
   and keep the ideal roofline as a sanity check that those kernels are
   reasonable. For communication, measure your cluster's bandwidths, and measure
   the overlap penalty too: *hiding communication behind compute is not free*.
4. **Rank the configs** by their predicted step time ([[ranking]]).

Then run the top few on the cluster, as precisely as you need ([[ranking.5]]).
This started as a paper study. Since then, Shuhua has run 30 configs of Kimi
K3 on 512 GB300s, from 4K to 1M context, and we use those runs throughout to
check the model: its memory fit, its step times, and its rankings
([[ranking.5]]).

This post is the result of many people's help; see the
[thank-yous at the end](#sec-thanks).

## Notes
