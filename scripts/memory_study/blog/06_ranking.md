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

**PP 8 vs PP 16.** At the same split and schedule, PP 16 is slower every time,
for two reasons:

- **Stage imbalance.** With PP 16, each stage has only 6 layers. The first
  layer, Kimi K3's only dense one, costs about a quarter more than an MoE
  layer, and with stages this small it is hard to balance out. The slowest
  stage sets the pace and the others wait, which adds to the bubble.
- **Twice the hops.** A microbatch crosses twice as many stage boundaries, and
  each pipeline runs twice the microbatches. With 1F1B, which exposes its hops,
  that costs 0.7 s.

The same holds at 32K. PP 16's one advantage, half the layers per stage, frees
too little memory to matter: twice the microbatches in flight cancel most of
it, and the extra buy-back saves only about 0.2 s of recompute.

**And PP 4?** It holds twice the layers per stage, so it fits only at 8K, and
it is the slowest PP of all. Here EP is the reason: with 128 GPUs per stage, EP
grows to 128 and spans two NVLink domains, so half of DistMoE's dispatch and
combine crosses InfiniBand: about 12 s of extra time per step.

## Why Interleaved 1F1B Wins Over 1F1B

Interleaving beats plain 1F1B in every PP family, and almost all of the gain
is the bubble:

| PP 8 at 8K | Step | Bubble | Hops | DistMoE buffer bought back |
|---|---|---|---|---|
| 1F1B (chain) | 23.1 s | 3.8 s | 0.4 s | 30% |
| Interleaved, `v = 2` (cache) | 20.8 s | 1.4 s | 0.1 s | 20% |
| Interleaved, `v = 4` (cache) | 20.1 s | 0.6 s | 0.2 s | 25% |

- **The bubble shrinks by `v` or more,** as [[latency.3.1]] predicts: 2.7x at
  `v = 2`, 6x at `v = 4`.
- **The hops barely matter.** With 100 GB/s NICs a hop is short, so even plain
  1F1B, which exposes its hops, loses little to them.
- **The cost is memory:** the first rank holds more chunks in flight, so
  interleaving buys back less of DistMoE's buffer (20-25%, against 30% with
  1F1B).
- **Higher `v` is not always better.** With PP 16, `v = 4` leaves chunks of one or
  two layers, and the bubble grows back. It is 1 s slower than `v = 2` at 8K
  and 2 s slower at 32K.

## Do Attention Residuals Hurt PP?

**Where hops matter.** Attention residuals make a stage need the blocks of every
stage before it, so hops carry more than the hidden state ([[latency.3.2]]).
TorchTitan's chain sends the whole block stack on every hop; cache sends only
the blocks the receiver has not seen. A natural alternative is **direct**,
which TorchTitan does not have: each rank sends every block it finishes
straight to the later stages that use it, asynchronously, so a hop carries only
the hidden state:

::: figure transport-diagram

With 100 GB/s NICs, the hops turn out cheap either way:

::: figure transport-compare-table

- **PP 8:** the hops cost a few tenths of a second, whatever the transport and
  schedule.
- **PP 16:** with 1F1B, chain's stack costs about a second, and direct wins
  most of it back; under interleaving, cache already gets most of it.

So for the configs we rank, hops barely matter, and direct does not help.

**What the blocks buy.** Hops stay cheap because of a design choice in Kimi K3:
its layers are grouped into blocks of 12 ([[setup]]), so a stage needs at most
9 stack entries instead of every earlier layer's output. Suppose the blocks did
not exist, and layer 93 needed the outputs of all 92 layers before it. Would
the hops still be cheap? In our model that is a one-line change, a block size
of 1 instead of 12:

::: figure no-blocks-table

- **The hops grow about tenfold.** The 8K leader, PP 8 at `v = 4`, goes from
  20.1 s to 22.6 s, and ties FSDP 512: PP's whole lead at 8K is gone.
- **Plain 1F1B suffers most,** since it exposes its hops: PP 16 goes from 24.1 s
  to 37.0 s.
- **Direct recovers most of it** (the leader at 21.1 s), so without blocks it
  would be worth building.

This is a first-order answer: the model scales only the hop bytes. Without
blocks, the stash and the attention-residual mix would grow too, so the real
cost would be higher still. But it shows what a performance model is for: a
design question like "what do the blocks buy us?" takes minutes to answer,
instead of a cluster run, and points to where the cost would land.

**Verdict:** with blocks, attention residuals cost PP little, and TorchTitan's
cache is as good as direct where the leaders run. Without blocks, they would
erase PP's lead at 8K.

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
