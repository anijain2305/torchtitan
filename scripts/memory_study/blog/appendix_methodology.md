# Methodology

- Kernel benchmarks: a shared 4-GPU GB300 machine, CUDA-graph replays for GEMMs,
  minimum over repeats where other jobs interfered.
- DistMoE benchmark: EP 4 over NVLink, Kimi K3's 14 / 28 local experts,
  balanced routing, 25% scratch headroom (a benchmark setting; the memory model
  uses a capacity factor of 4); GEMM kernel time separated from helper kernels.
- Fake PG runs: one GPU stands in for rank 0 of 512; real kernels,
  collectives move no data; DistMoE with the real 896 experts, SwiGLU standing
  in for SiTU-GLU (same tensor sizes), balanced routing.
- Communication: nccl-tests on 4 GPUs; multi-host NVLink (16, 32 GPUs) and
  InfiniBand measured on a GB300 NVL72 cluster (below).

## Communication Experiments

**Hardware.** Within one host: a 4-GPU GB300 machine (152 SMs per GPU,
NVLink between the GPUs). Across hosts: a GB300 NVL72 cluster with 4 GPUs per
host and one XDR InfiniBand NIC per GPU (100 GB/s per direction).

- **NVLink across hosts:** the job asks the scheduler to place all its hosts in
  one NVL72 domain. Every GPU reported the same NVLink fabric and clique, and
  NCCL's log showed one node of 16 (or 32) ranks with every connection between
  hosts over NVLink (`P2P/MNNVL`). Enabling NVLink SHARP (`NCCL_NVLS_ENABLE=1`)
  did not change the bandwidth.
- **InfiniBand across hosts:** NCCL's multi-host NVLink mode is turned off
  (`NCCL_MNNVL_ENABLE=0`), so each host's 4 GPUs talk over NVLink and traffic
  between hosts goes over the NICs: NVL domains of 4 GPUs joined by InfiniBand, at
  8, 16 and 32 GPUs (2, 4 and 8 hosts). For NVL domains of 8, 4 hosts in one NVL72
  domain are split into two NVLink cliques of 2 hosts (`NCCL_MNNVL_CLIQUE_ID`),
  so NCCL uses NVLink inside each and InfiniBand between them.
- **How NCCL does it** (from its logs): all-gather and reduce-scatter run as
  rings (`RING`, no NVLS or CollNet), one per channel, with 4 channels per NIC
  of the NVL domain up to 32 (16 with NVL domains of 4, 32 with 8). Each ring
  crosses every NVL domain boundary through one NIC, and since every GPU is on
  every ring, each GPU sees the NVL domain's combined NIC bandwidth. Each channel
  takes one SM, so the compute slows less with NVL domains of 4 (1.18x) than
  with 8 (1.3x, as inside a 64-GPU NVL domain).

PyTorch nightly (2.16, CUDA 13) with NCCL 2.32.

**Bandwidth** (`coll_bw.py`). All-gather, reduce-scatter and all-to-all over
every GPU of the job, and send/recv from rank `i` to rank `i + N/2` (so each pair
spans two hosts), at 1 MB to 2 GB. Each size runs a few warm-up calls, then a
timed loop on CUDA events; the slowest rank's time counts. Bus bandwidth
follows nccl-tests: bytes x (N - 1) / N / time for the collectives, bytes /
time for send/recv.

**Overlap** (`kimi_k3_overlap_bench.py`). For each pair of a compute kernel and a
collective:

1. Time each alone. All ranks adopt rank 0's times, so every rank sizes its
   loops identically and issues the same number of collectives.
2. Queue enough back-to-back collectives on a side stream to outlast about
   200 ms of compute, then run the compute on the main stream, and time both.
3. **Compute slowdown** = the compute's time per call while overlapped over its
   time alone.
4. **Collective slowdown**: the collectives start with the compute and outlast
   it; after the compute ends they run alone at their solo rate. Subtracting
   the calls that fit in that tail gives the calls done during the overlap, and
   the overlap window divided by those calls' solo time is the slowdown.

The compute kernels are an MXFP8 and a bf16 GEMM at a KDA projection's shape
(8,192 x 7,168 x 12,288) and a memory-bound elementwise kernel over 1.07 GB
operands (on the cluster, bf16 only: its image has no torchao).

**One-way transfers** (PP hops). The first half of the ranks only send, each to
its partner in the second half, which only receives; every rank also computes,
and each reports its own compute slowdown. Within one host the pair is 2 GPUs
over NVLink; across hosts it is rank `i` on one host and rank `i` on the other,
4 pairs at once, so each transfer uses its own NIC.

## Why Plain 1F1B Exposes Its Hops

**The in-flight limit.** After warmup, plain 1F1B lets stage `s` hold only
`P - s` microbatches at a time: that is what bounds its activation memory. It is
just enough work to keep the stage busy while a microbatch makes its round trip
down the pipeline and back, if the trip were compute only. In the 1F1B chart of
[[latency.3.1]], the boxed gap on stage 0 shows what happens: after F5, stage 0 has
F6 ready, but starting it would mean holding a fifth microbatch, more
activation memory than 1F1B allows. It has to run B2 first, and B2 waits for
its gradient's hop.

**It is the extra microbatches, not the chunks.** Interleaved 1F1B's warmup
runs `(v - 1) P + 2 (P - 1 - s)` forwards on stage `s`, twice the `P - 1 - s`
extra that keeps the pipeline busy. Swapping the two warmups in the simulation
(four stages, forward 1, backward 2, hop 0.5) shows which one hides the hops:

| Schedule | Warmup forwards on stage `s` | Hops added to the step per extra microbatch |
|---|---|---|
| Plain 1F1B | `P - 1 - s` (standard) | 1.5 |
| Plain 1F1B | `2 (P - 1 - s)` | 0 |
| Interleaved | `(v - 1) P + (P - 1 - s)` | 3 |
| Interleaved | `(v - 1) P + 2 (P - 1 - s)` (PyTorch's) | 0 |

The step without hops is the same in each pair: the doubled warmup only adds
slack, and costs the activation memory of the extra microbatches.

**Receiving early.** A transfer between two GPUs needs both to take part: the
receiver must give NCCL a buffer for the data ("post a receive") before it can
move. We assume both schedules post each receive as soon as they know the data
is coming. A receiver that posts it only when it needs the data makes every hop
start late: PyTorch's plain 1F1B does that for activations, which adds about
0.1 hop per microbatch; its interleaved schedule posts early.

## Memory Outside PyTorch

Not all of a GB300's memory reaches PyTorch's allocator. On our first
full-scale runs, an out-of-memory error at 241 GB allocated, on a GPU with
297 GB usable, is what made us look. We measured where it goes on one GB300 node:

- **CUDA context:** about 0.7 GB.
- **NCCL ring and tree buffers:** about 1.07 GB per communicator. A config uses
  several (FSDP, EP, CP, PP, the optimizer's groups); we count 8.
- **NCCL all-to-all buffers:** about 0.41 GB per peer. NCCL gives every NVLink
  peer 32 channels on a GB300 (two per link, 18 links, capped at 32), each with
  its own buffers, and it only lowers that when a communicator spans more than
  one NVL domain.
- **DistMoE:** only its communication buffers ([[activations.1]]): a DistMoE
  layer adds exactly their size, and its forward and backward add nothing.
  DistMoE makes no NCCL calls on its EP group, so it pays no all-to-all
  buffers: on NCCL, EP 64 inside one NVL domain would have 63 peers, about
  26 GB per GPU. On 4 GPUs at EP 4, DistMoE held 1.2 GB less outside PyTorch
  than NCCL's all-to-all, three peers' worth.

CUDA graph capture adds almost nothing outside PyTorch (under 0.1 GB in our
measurements). Capping NCCL's channels per communicator shrinks its buffers (8
channels: 2.1 to 0.5 GB per communicator) but cuts all-to-all bandwidth by 3x
on 4 GPUs, so it only suits communicators off the critical path.

## Notes
