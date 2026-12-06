# Setup: Kimi K3, the Cluster and the Training Run

Let's set up the problem: train [Kimi K3](https://arxiv.org/abs/2607.24653) on
512 GB300s. To make the problem precise, let's look at the model architecture,
the cluster, and the training run (batch size and dtypes).

## Kimi K3 at a Glance

This is a brief tour of the architecture: just enough to build a performance
model. I encourage you to read the paper for the details.

Kimi K3 is a 93-layer decoder with two types of attention:

- **KDA** (Kimi Delta Attention), a linear-attention layer whose cost grows
  linearly with sequence length. 69 of the 93 layers use it.
- **MLA** (Multi-head Latent Attention), DeepSeek's full attention
  ([DeepSeek-V2](https://arxiv.org/abs/2405.04434)) with compressed keys and
  values, whose cost grows quadratically. Every fourth layer is MLA, and so is
  the last one: 24 in all.

::: figure layer-strip

Every layer except the first is a mixture-of-experts (MoE) layer. Each has 896
routed experts, of which each token picks 16 (top-k of 16), plus one shared
expert that every token uses.

**Attention residuals** are new in Kimi K3. Usually, each transformer layer adds
its output to a residual stream coming from the previous layer. In Kimi K3,
each layer's input is instead a learned, softmax-weighted mix of many earlier
layers' outputs. To keep the cost low, the layers are grouped into blocks of 12
(the outlined rows above). Inside a block, the layer outputs add up into a
running sum, the partial; when the block ends, the partial becomes one entry on
a stack. Each layer's input then mixes the stack entries (the embedding and
every finished block) with the current partial. With 93 layers, that is at most
9 sources instead of 93, which keeps memory down. As we will see later, it also
keeps the data passed between pipeline stages manageable.

::: figure attention-residuals

In total, the model has 2.78T parameters. And almost all of it is experts:

| Component | Parameters | Share |
|---|---|---|
| Routed experts | 2,723B | 98.0% |
| Attention | 36B | 1.3% |
| Shared experts | 12B | 0.4% |
| Everything else | 8B | 0.3% |
| **Total** | **2,779B** |  |

Routed experts are 98% of the model: 92 layers x 896 experts of 33M parameters
each. Yet each token only visits 16 of the 896, so a token touches about
105B parameters, under 4% of the model. That gap sets up everything that
follows: memory has to hold all 2.78T parameters, but compute only pays for the
105B each token uses.

## The Cluster

The cluster has 512 GB300 GPUs, each with 297 GB of memory a program can use
(NVIDIA sells it as 288 GB). But wait, why 297 GB? The "288 GB" is really
288 GiB (1 GB = 10^9 bytes, 1 GiB = 2^30 bytes). Of those 288 GiB, the driver
keeps about 11 GiB for itself, which no one can use, leaving us 276.6 GiB, or
297 GB.

The GPUs sit in 8 **NVL domains** of 64 (64 of each NVL72 rack's 72 GPUs). An NVL domain is a
group of GPUs connected to each other by NVLink.

::: figure cluster-network

Inside an NVL domain, each GPU can push up to 900 GB/s per direction into
NVLink, to any other GPU in the domain. That is the peak, though: NCCL's
collectives get less, and how much depends on the message size, so we measure
it ([[latency.2.1]]). Between NVL domains, traffic goes over InfiniBand: each
GPU has two NICs of 50 GB/s per direction, 100 GB/s in total, about 9x less
than NVLink's peak.

Every two GPUs also share a Grace CPU, connected to each over a C2C link, and
its memory is where offloaded activations go ([[activations.2.1]]). A 4-GPU
host, two Grace CPUs, has 825 GB of CPU memory. We reserve 137 GB of it for the
OS and our own processes, which leaves 172 GB per GPU to help fit the training
footprint.

## The Training Run

- **Batch.** We set the global batch to 32M tokens per step, and study two
  sequence lengths, 8K and 64K. That gives 4,096 sequences per step at 8K and
  512 at 64K. When the data-parallel axis shards the batch, these numbers set
  the local batch per GPU: with a `dp_shard` of 512, each GPU gets 8 sequences
  at 8K, but only 1 at 64K.
- **Precision.** The precision decides the numerics. We use mixed precision:
    - master weights, gradients and optimizer state (Muon) stay in fp32;
    - the routed experts run their matmuls in MXFP8 (8-bit operands with a
      shared scale per 32 elements);
    - the dense linears (attention projections, shared experts) run in MXFP8
      too, as our 512-GPU runs did; the router stays bf16. (The Kimi K3 report
      limits MXFP8 to the routed experts.)
- **TorchTitan config.** We train with TorchTitan, so the relevant settings
  are:
    - `training.dtype = "float32"`: parameters and optimizer state are fp32.
    - `training.mixed_precision_param = "bfloat16"`: FSDP all-gathers
      parameters in bf16.
    - `training.mixed_precision_reduce = "float32"`: gradients are reduced in
      fp32.
    - DistMoE's `expert_precision="mxfp8"`: quantizes the gathered routed
      expert weights to MXFP8 for the matmuls.
- **MoE.** The routed experts run on
  [DistMoE](https://github.com/meta-pytorch/dist_moe), which fuses token
  dispatch, the grouped expert GEMMs and the combine into a few kernels.

## Notes
