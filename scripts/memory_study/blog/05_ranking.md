# Ranking

And finally, without further ado: these are the configs of [[activations.3]] that
fit in memory, ranked by the step time the performance model predicts
([[latency]]), at 32M tokens per update. For PP, each bar shows the rank that
sets the pace. Hover a row for its numbers, or click it to pin them (Unpin or
Esc releases). The toggle at the top right switches to 64K.

::: figure ranking-chart

First, the winners:

- **At 8K, interleaved PP 8 leads**: `v = 2` at 34.1 s (1,924 tokens per
  second per GPU), with `v = 4` 0.2 s behind, then PP 4 at `v = 4` and `v = 2`
  (34.5 s and 34.6 s). FSDP 512 with two sequences per microbatch is 2.1 s
  behind (36.2 s), but with one sequence it falls to 46.6 s, and a TP or CP split
  makes FSDP far slower still.
- **At 64K, FSDP 256 with TP 2 wins** (43.8 s, 1,495 tokens per second per
  GPU): 3.6 s ahead of both FSDP 256 with CP 2 and the best PP config (PP 4,
  `v = 2`, with CP 16), which tie.

A wider search over every layout we can enumerate (436 at 8K, 416 at 64K,
TP up to 2) finds the same leaders. Let's look deeper into these rankings, and
see whether what we learned explains them.

## The FSDP Conundrum: Behind at 8K, Ahead at 64K

At 8K, FSDP 512 with one sequence per microbatch takes 46.6 s, 12.5 s behind
the leader, and even with two sequences per microbatch it is 2.1 s behind
(click the FSDP + EP 64 family to see only the FSDP configs). Why?

- **Overlap is not free.** FSDP's collectives take about as long as each
  layer's compute, so they almost hide behind it, but they slow it down nearly
  the whole time: 7.4 s of slowdown and 4.3 s exposed. Weight prep adds 3.8 s:
  FSDP repeats it every microbatch, while ZeRO-1 does it once per step.
- **Two sequences per microbatch** cut all of that by half or more (2.5 s of
  slowdown, nothing exposed, 1.9 s of weight prep), and FSDP 512 comes within
  2.1 s of the leader.
- **CP and TP make it much worse.** They multiply the microbatches: each one
  has less compute but the same FSDP communication and weight prep, so 30 to
  90 s of FSDP's communication is exposed.

At 64K, FSDP wins because **the step is just two microbatches**: FSDP gathers
each layer twice per step, and the long sequence gives it plenty of compute to
hide behind. What is left is 0.7 s of weight prep and 1.1 s of overlap
slowdown. PP, on the other hand, now needs CP to fit ([[activations.3]]), and
the best PP configs use CP 8 or 16, which costs more than FSDP's overheads:
KDA runs 2x slower per token under CP ([[latency.1.2]]), which adds 4 to 6 s
of compute, and the bubble and CP's exposed communication add 2 to 3 s on
top.

## Why PP 8 Wins

**PP 8 vs PP 16.** At the same split and schedule, PP 16 is slower every time:
35.4 s against 34.1 s at 8K (`v = 2`), 51.1 s against 49.6 s at 64K (`v = 2`,
CP 8). Two reasons:

- **Stage imbalance.** With PP 16, each stage has only 6 layers. The first
  layer, Kimi K3's only dense one, costs about a quarter more than an MoE
  layer, and with stages this small it is hard to balance out. The slowest
  stage sets the pace and the others wait, which adds to the bubble.
- **Twice the hops and chunks.** A microbatch crosses twice as many stage
  boundaries, and each pipeline runs twice the microbatches, each with its own
  per-chunk overhead.

PP 16's one advantage, half the layers per stage, frees too little memory to
matter: twice the microbatches in flight cancel most of it.

**And PP 4?** It is close behind at 8K (34.5 s at `v = 4`). It holds twice the
layers per stage, so it has to recompute more (5.1 s against PP 8's 4.4 s),
and ZeRO-1's once-per-step gather and reduce-scatter cost more over 128 GPUs.
It keeps EP at 64: an EP group over the whole 128-GPU stage would span two NVL
domains and send half of DistMoE's traffic over InfiniBand
([[latency.2.1]]).

## Why Interleaved 1F1B Wins Over 1F1B

Interleaving beats plain 1F1B in every PP family, and the gain is the bubble.
But it is not free:

| PP 8 at 8K | Step | Bubble | Hops | Per-chunk overhead |
|---|---|---|---|---|
| 1F1B (chain) | 35.7 s | 3.2 s | 0.5 s | 0.2 s |
| Interleaved, `v = 2` (cache) | 34.1 s | 1.1 s | 0.3 s | 0.5 s |
| Interleaved, `v = 4` (cache) | 34.2 s | 0.6 s | 0.5 s | 1.0 s |

- The bubble shrinks with `v`, as [[latency.3.1]] predicts: about 3x at
  `v = 2` and 5x at `v = 4`.
- **Each chunk costs a fixed overhead** (kernel launches and synchronization
  per microbatch per chunk, measured on the cluster). It doubles with `v`, and
  at `v = 4` it eats the smaller bubble: `v = 4` ends up 0.2 s behind `v = 2`,
  within noise. That is what
  512-GPU runs measured too: at 4K, `v = 4` ran as fast as `v = 2`, and at 64K
  they were within 0.4%.
- The hops barely matter. With 100 GB/s NICs a hop is short, so even plain
  1F1B, which exposes its hops, loses little to them.
- The cost is memory: interleaving holds more microbatches in flight
  ([[activations.2.3]]), so it recomputes more to fit.

## Do Attention Residuals Hurt PP? A Case of Codesign

Attention residuals make a stage need the blocks of every stage before it, so a
hop carries more than the hidden state ([[latency.3.2]]). Does that make hops
expensive? For Kimi K3, no: PP 8's hops cost a few tenths of a second per
step, and even PP 16 with plain 1F1B, the worst case, pays under two seconds.

That is thanks to a design choice in Kimi K3. Its layers are grouped into
blocks of 12 ([[setup]]), so a stage needs at most 9 stack entries instead of
every earlier layer's output. From reading the Kimi K3 paper, my guess is that
the blocks are at least partly an infra trick to keep PP's overhead small, and
that the design started without them: layer 93 took the outputs of all 92
layers before it.

The nice thing about our performance model is that it can answer the question:
would hops matter without blocks? It takes a block size of 1 instead of 12:

::: figure no-blocks-table

They would matter a lot:

- **The hops grow about tenfold.** The 8K leaders, PP 8 at `v = 2` and
  `v = 4`, go from 34.1-34.2 s to 37.4-37.9 s, behind FSDP 512 with two sequences
  per microbatch (36.2 s): PP's whole lead at 8K is gone.
- **Plain 1F1B suffers most,** since it exposes its hops: PP 16 goes from
  37.6 s to 62.4 s.

This is a first-order answer, and many details are missing. But it is likely
close to what the Kimi team ran into: high hop latency without blocks,
then experiments to find a block size that keeps the model accurate enough. I
like to think of it as an example of codesign, and this kind of performance
model lets model developers and infra engineers agree early on the first-order
bottlenecks.

## TP or CP?

We built the mental model for this in [[activations.2.2]]. TP wins when FSDP's
communication holds a config back, since it shrinks the dense weights FSDP
moves, and otherwise CP's lighter communication makes it at least as good. The
ranking mostly agrees, with one twist at 64K:

| Config | TP | CP | Faster |
|---|---|---|---|
| 8K, FSDP + EP 64, degree 2 | 77.3 s | 83.3 s | TP, by 5.9 s |
| 64K, FSDP + EP 64, degree 2 | 43.8 s | 47.4 s | TP, by 3.6 s |
| 8K, PP 8 interleaved `v = 2`, degree 2 | 36.9 s | 37.3 s | TP, by 0.4 s |
| 64K, PP 8 interleaved `v = 2`, CP 8 x TP 2 vs CP 16 | 50.0 s | 48.7 s | CP, by 1.3 s |
| 64K, PP 4 interleaved `v = 2`, CP 8 x TP 2 vs CP 16 | 48.0 s | 47.4 s | CP, by 0.6 s |

- **Without PP, TP wins.** FSDP gathers every layer every microbatch, and TP
  shrinks what it gathers, while CP only multiplies the microbatches. At 64K
  there is a second reason: KDA runs 2x slower per token under CP, and TP 2
  speeds it up 1.8x ([[latency.1.2]]). That is 2.7 s of the 3.6 s.
- **Under PP, they are within about a second.** ZeRO-1 moves the weights once
  per step, so TP's smaller weights save little. Async TP hides most of TP's
  communication (about 1 s stays exposed or slows the compute), and CP pays
  instead with the slower KDA kernel.

### At 1M Context, CP Does the Work

So is TP the answer for long context? Let's push the context to 1M, the
longest our full-scale runs reached, at the same 32M tokens per update. That
is only 32 sequences for 512 GPUs, so every sequence has to be split over at
least 16 GPUs, with PP 1:

::: figure tp-cp-1m

- **TP alone cannot get there.** TP 8 alone leaves 64 data-parallel ranks for
  32 sequences, and it would need 695 GB per GPU anyway: the fixed part alone
  (weights, working set, DistMoE's buffers) is 345 GB at TP 8, before the
  layer inputs of a 128K-token slice. TP's degree is capped by the heads and
  the NVL domain, so the sequence has to be split by CP.
- **At an equal split, CP is ahead.** With TP x CP = 32, every layout holds
  the same 32K tokens per GPU, and the model puts CP 32 ahead: by 0.7% over
  TP 2 x CP 16, and by 3-4% over TP 4 and TP 8. Measured on 512 GB300s, CP 32
  beat TP 2 x CP 16 by 1.6% (378 against 372 tokens per second per GPU).
- **Higher TP adds blockers the model does not price.** At TP 4, MXFP8's
  32 x 32 blocks no longer divide KDA's `beta` projection, so it stays bf16. A run in Megatron's layout (TP 4, PP 4,
  CP 32) reached 233 tokens per second per GPU, against CP 32's 378.
- **CP has a ceiling too.** Ulysses spreads MLA's 96 heads over the CP ranks,
  so TP x CP cannot pass 32 with Ulysses; gathering MLA's keys and values
  instead ran out of memory at CP 128.

At 1M, the model's TP advantage from 64K is gone: each GPU holds 32K tokens
either way, KDA's CP slowdown is already paid, and TP's communication around
every dense layer is pure cost. Nugget time:

> NUGGET: TP cannot carry a long sequence on its own: its degree is capped by the heads and the NVL domain, so past a few hundred thousand tokens CP has to do the splitting. Once CP does, extra TP buys nothing: at 1M, CP 32 beat TP 2 x CP 16 by 1.6% on 512 GB300s.

## How Far to Trust the Ranking: Iterate on the Model

We have now worked out, from first principles, which configs to run and why.
But in the end it is a performance model, and it can guess wrong. As a check,
it replays 30 runs of Kimi K3 on 512 GB300s, from 4K to 1M context, each with
its own layout, batch and remat or offload setting. Its step times are 23%
optimistic to 7% pessimistic, 7% optimistic in the median. Within a context,
it orders the runs exactly at 8K and 16K and nearly at 1M. At 64K it does not:
three runs measured within 0.4% of each other, and the model spreads them by
4%, in reverse order. Gaps under about 5% are noise, for the model and for
repeated runs alike.

So read the two winners with that in mind. At 8K, the leader is the layout
those runs found fastest, PP 8 at `v = 2`, and the model is 7% optimistic for
it. Our pick offloads 123 GB per GPU to the CPU, under the 172 GB host budget
([[setup.2]]); the 8K offload runs that pinned more than that (about 200 GB
per GPU) started at a third of the speed and were still speeding up after 12
updates. At 64K, FSDP 256 with TP 2 was never run. A dry run with fake process
groups (one rank's real allocations on one GPU) puts it about 10 GB over its
budget with today's DistMoE build and CUDA graphs, so it needs more of its
state on the host; the model still puts that variant at about 1,470 tokens per
second per GPU, ahead of the rest.

Before committing to a hero run, take the top five configs, run them
on the cluster, and feed what they show back into the model. In a large pretraining run, a model
like this can sit alongside the training, updated continuously as the kernels
improve and as new insights come in, helping infra engineers choose the
right trade-offs.

## Notes
