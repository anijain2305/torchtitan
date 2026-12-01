# Ranking

And finally, without further ado: these are the configs of [[memory.5]] that
fit in memory, ranked by step time from the model of [[latency]]. For PP, each
bar shows the rank that sets the pace, usually the last (it also runs the LM
head). Hover a row for its numbers, or click it to pin them (Unpin or Esc
releases). The toggle at the top right switches to 32K.

::: figure ranking-chart

First, the winners:

- **At 8K, interleaved PP 8 at `v = 4` leads.** A TP or CP split buys back
  some remat and offload, but not enough to pay for the communication and
  overhead it adds.
- **At 32K, FSDP 512 without a split wins** (23.7 s): 1.6 s ahead of FSDP 256
  with TP 2 (25.3 s), and 2.3 s ahead of the best PP config.

Let's look deeper into these rankings, and see whether what we learned explains
them.

## The FSDP Conundrum: Behind at 8K, Ahead at 32K

At 8K, even the best FSDP 512 config, with 2 sequences per microbatch, is 2.5 s
behind the leader, and the others fare much worse (click the FSDP + EP 64
family to see only the FSDP configs). Why?

- **Overlap is not free.** FSDP's collectives almost hide behind each layer's
  compute, but they take about as long as the compute they hide behind, so
  they slow it down nearly the whole time. Weight prep makes it worse: FSDP
  repeats it every microbatch, while ZeRO-1 does it once per step.
- **CP and TP make it much worse.** They multiply the microbatches: each one
  has less compute but the same FSDP communication and weight prep, so more of
  FSDP's communication is exposed.

At 32K, FSDP 512 wins because **the step is just one microbatch**: FSDP gathers
each layer once per step, as ZeRO-1 does, and the long sequence gives it more
compute to hide behind. All that is left is a 0.6 s overlap penalty. PP, on the
other hand, now needs CP 4 or TP 4 to fit. That exposes 0.6-1.4 s of CP or TP
communication, at least FSDP 512's whole penalty, and adds a 1.2 s bubble on
top.

## Why PP 8 Wins

**PP 8 vs PP 16.** At the same split and schedule, PP 16 is slower every time:
by about a second with 1F1B or `v = 2`, and by 2.4 s at `v = 4`.

The natural suspect is EP. With 512 GPUs, PP 16 leaves 32 GPUs per stage, so EP
drops to 32 and each expert gets half the rows ([[latency.1.2]]). But at 8K
each expert still gets about 4,700 rows, right at the knee, and an MoE layer
costs the same as at EP 64 to within 0.2%. EP is not what slows PP 16 here.

The real cost is that PP 16 cuts the model into pieces twice as fine:

- **Harder to balance.** Kimi K3's layers do not all cost the same: the first
  layer costs about a quarter more than an MoE layer, and the full-attention
  layers (every fourth) a little less. With 6 layers per rank instead of 12,
  the expensive first layer weighs twice as much on the slowest rank, and it
  gets none of the cheaper ones: at `v = 2` that rank computes 0.6 s longer
  than PP 8's, for the same layers x microbatches. At `v = 4`, chunks of one or
  two layers make the imbalance much worse, and the bubble grows by 1.9 s.
- **Twice the hops.** A microbatch crosses twice as many stage boundaries, and
  each pipeline runs twice the microbatches. With 1F1B, which exposes its hops,
  that costs 0.7 s.

PP 16's extra microbatches do not shrink the bubble either: each stage's work
per microbatch halves, but the pipeline is twice as deep, so warmup and
cooldown cost about the same.

**Why not give PP 16 bigger microbatches?** With 2 sequences per microbatch,
PP 16 would have PP 8's microbatch count and rows per expert. It does recover
the expert GEMMs (0.4 s of compute), but at 8K with `v = 2` the step goes from
21.6 s to 26.0 s:

- **It needs full remat to fit.** The first stage holds up to 16 microbatches
  in flight, now twice as large: twice PP 8's activations. Replaying the whole
  forward costs 2.7 s more than recomputing attention.
- **The bubble doubles,** from 1.8 s to 3.9 s: each microbatch carries twice
  the work, and the pipeline is still 16 stages deep.

> NUGGET: Raising the PP degree cuts the model into finer pieces: layers of unequal cost become harder to balance, and there are more boundaries to cross. It also shrinks EP for a fixed number of GPUs, but in Kimi K3 the experts still get enough rows at EP 32.

At 32K the same holds: both need a 4-way split to fit, and with CP 4 PP 16 is
0.9 s slower at `v = 2`. PP 16's one advantage, half the layers per stage, buys
memory that PP 8 does not need.

**And PP 4?** It holds twice the layers per stage, so it fits only at 8K, and
it is the slowest PP of all: 30.3 s at best. Here EP is the reason: with 128
GPUs per stage, EP grows to 128, and that spans two NVLink domains. Half of DistMoE's dispatch and combine then crosses InfiniBand, much
much slower than NVLink: about 12 s of extra dispatch and combine time per
step.

## Why Interleaved 1F1B Wins Over 1F1B

Interleaving beats plain 1F1B in every PP family, and almost all of the gain
is the bubble:

| PP 8 at 8K | Step | Bubble | Hops | DistMoE buffer bought back |
|---|---|---|---|---|
| 1F1B (chain) | 23.1 s | 3.8 s | 0.4 s | 30% |
| Interleaved, `v = 2` (cache) | 20.8 s | 1.4 s | 0.1 s | 20% |
| Interleaved, `v = 4` (cache) | 20.1 s | 0.6 s | 0.2 s | 25% |

- **The bubble shrinks by about `v`,** as [[latency.3.1]] predicts.
- **The hops barely matter.** With 100 GB/s NICs a hop is short, so even plain
  1F1B, which exposes its hops, loses little to them.
- **The cost is memory:** the first rank holds more chunks in flight, so less
  of DistMoE's buffer can be bought back, and a little more is recomputed.
- **More is not always better.** With PP 16, `v = 4` leaves chunks of one or
  two layers, and the bubble grows back: it is 1 s slower than `v = 2` at 8K
  and 2 s slower at 32K.

> INSIGHT: Interleaving shrinks the bubble by about `v` and its extra work in flight hides the hops, at the price of memory; but once chunks shrink to a layer or two, the imbalance between them brings the bubble back.

## Do Attention Residuals Hurt PP?

**The problem.** Attention residuals give PP an unusual property: a stage needs
the blocks of every stage before it, so with chain each hop carries a bigger
stack than the last, and the latest stages, already the slowest (the last
also runs the LM head), trade the
most bytes, on the critical path ([[latency.3.2]]). A natural fix is **direct**,
which TorchTitan does not have: each rank sends every block it finishes
straight to the later stages that use it, asynchronously, so a hop carries
only the hidden state, and the block traffic spreads over all pairs of ranks,
off the critical path, while the stages compute.

::: figure transport-diagram

**The numbers.** With 100 GB/s NICs, hops are cheap to begin with, so there is
little for direct to save:

::: figure transport-compare-table

- **PP 8:** the transport barely matters with any schedule.
- **PP 16:** chain's stack grows long enough to cost up to about a second and a
  half, and direct wins most of that back; cache, under interleaving, gets
  most of it too.

**Verdict:** for the configs we rank, direct does not help. Where the leaders
run, TorchTitan's cache is as good, so the attention residuals cost PP little.

## What If CP Were Overlapped Too?

TorchTitan's async TP already hides most of TP's collectives, but CP's
all-to-alls run in sequence with attention, and the gather before TP's
attention projections stays exposed. Nothing prevents overlapping those too:
Ulysses can split the heads into groups and send the next group while attention
computes the current one. Is CP's missing overlap what makes it slow? Charging
both like FSDP, overlapped with the same NVLink penalties:

::: figure overlap-tp-cp-table

- **Not much moves:** half a second for CP 4 at 32K and a tenth of a second at
  8K; TP gains up to 0.7 s at 32K, since its attention gather and the backward
  re-gather are the part async TP leaves exposed.
- **The 32K order holds:** even overlapped, the best PP (PP 8 with TP 4,
  25.3 s) stays 1.6 s behind FSDP 512.

So CP's exposed communication is not what makes it slow. Its real costs are
elsewhere: folding in the earlier ranks' recurrent state makes KDA's CP kernel
scale worse than its degree (CP 4 speeds KDA up by only 2.1-2.5x, where TP 4's
head split gets 2.9-3.1x), and without PP every extra microbatch repeats
FSDP's gathers.

## TP or CP?

Both cut the activations by their degree ([[memory.4.2]]), so which one to pick?
The ranking says it depends on whether FSDP's communication is the bottleneck:

| Config | TP | CP | Faster |
|---|---|---|---|
| 8K, FSDP + EP 64, degree 2 | 39.4 s | 42.7 s | TP, by 3.3 s |
| 32K, FSDP + EP 64, degree 4 | 26.7 s | 27.7 s | TP, by 1.0 s |
| 8K, PP 8 interleaved `v = 4`, degree 2 | 21.0 s | 21.2 s | tie |
| 32K, PP 8 interleaved `v = 4`, degree 4 | 26.0 s | 26.0 s | tie |

- **When FSDP's communication is the bottleneck, TP helps memory and speed.**
  Without PP, FSDP gathers and reduce-scatters every layer every microbatch.
  With EP, the experts are already split, so the dense weights are a big part
  of what FSDP moves (the working set flipped in [[memory.2.2]]). TP splits
  exactly those, so FSDP has less to move and less weight work to repeat. CP
  leaves the weights alone and only multiplies the microbatches, so it makes
  FSDP's problem worse.
- **When it is not, the question becomes what the split itself costs.** Under
  PP's ZeRO-1 the weights move once per step, so TP's smaller weights save
  little. What matters is how much each split communicates, how much of it
  overlaps, and how well the computation it splits still runs. CP communicates
  far less: only around attention, and in the KDA layers just a small state.
  TP communicates around every dense layer, but async TP hides most of it,
  leaving about half a second of exposed time and overlap slowdown at 8K,
  including the attention input it gathers again in backward instead of
  keeping. CP pays instead with a slower KDA kernel. With that re-gather, TP's
  stash is as small as CP's. The two come out even.

> NUGGET: TP or CP depends on how often the weights move. When FSDP gathers every layer every microbatch, TP wins: it shrinks the dense weights that dominate FSDP's traffic once EP has split the experts. When the weights move once per step (ZeRO-1 under PP), TP's advantage is gone, and with async TP hiding most of its communication, the two come out even.

## How Far to Trust the Ranking

We have now worked out, from first principles, which configs to run and why.
But there is a catch: this is a model, and the leaders sit within a few
percent of each other. Small changes to the model can flip their order:

- **What it assumes:** NVLink bandwidth and overlap inside a 64-GPU NVL domain
  (measured up to 32 GPUs), TP with async TP and the attention gather
  recomputed, CP exposed, a hop moving as soon as
  both sides are ready, the optimizer at its GPU time, and every remat and
  offload cost scaled from the measured 8K FSDP 512 + EP 64 steps. EP 128's
  expert kernels are assumed as efficient as EP 64's (not benchmarked).
- **What it leaves out:** DistMoE's waits at its barriers when routing is
  uneven (its data movement over NVLink is modelled, see [[latency.2]]), and
  FSDP's dense collectives across all 512 GPUs, which profiles of a real
  512-GPU run showed slower than modelled. The first adds about the same to
  every config; the second only makes FSDP 512 slower still.

So the practical way to use the ranking is to take a few of the top configs
and run them on the cluster. What the model gives the practitioner is a clear
picture of what to expect and why: absolute times will be off, and the order
of near-ties may change, but the big picture should hold. PP beats FSDP 512 at
8K, FSDP 512 wins at 32K once a step is a single microbatch, interleaving
(at least `v = 2`) beats plain 1F1B, PP 8 beats PP 16 and PP 4, and the
transport hardly matters. If a run disagrees with that, it
points to an inaccuracy in the model.

## Notes
