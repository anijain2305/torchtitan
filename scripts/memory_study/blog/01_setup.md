# Setup: Kimi K3, the Cluster and the Training Run

Before the memory and latency models, here is what we are modeling and on what.

## Kimi K3 at a Glance

Kimi K3 is a 93-layer decoder. Two kinds of attention alternate through it:

- **KDA** (Kimi Delta Attention), a linear-attention layer whose cost grows
  linearly with sequence length. 69 of the 93 layers use it.
- **MLA** (Multi-head Latent Attention), DeepSeek's full attention with
  compressed keys and values, whose cost grows quadratically. Every fourth layer
  is MLA, and so is the last one: 24 in all.

::: figure layer-strip

Every layer except the first is a mixture-of-experts (MoE) layer: 896 routed
experts, of which each token picks 16, plus one shared expert that every token
uses.

**Attention residuals** are new in Kimi K3. Instead of taking only the previous
layer's output, each layer's input is a learned, softmax-weighted mix of many
earlier layers' outputs. Keeping every layer's output around would be
expensive, so the layers are grouped into blocks of 12 (the outlined rows
above). Inside a block, outputs add up into a running sum, the partial; when
the block ends, the partial becomes a single entry on a stack. Each layer's
input mixes the stack entries (the embedding and every finished block) with
the current partial, and one last mix over all of them feeds the LM head.
With 93 layers that is at most 9 sources instead of 93, which
keeps memory down and, as we will see later, keeps the data passed between
pipeline stages manageable.

::: figure attention-residuals

Almost all of it is experts:

| Component | Parameters | Share |
|---|---|---|
| Routed experts | 2,723B | 98.0% |
| Attention | 36B | 1.3% |
| Shared experts | 12B | 0.4% |
| Everything else | 8B | 0.3% |
| **Total** | **2,779B** |  |

Routed experts are 98% of the model: 92 layers x 896 experts of 33M parameters
each. Yet each token only visits 16 of the 896, so a token touches about
**105B parameters**, under 4% of the model. That gap sets up everything that
follows: memory has to hold all 2.78T parameters, but compute only pays for the
105B each token uses.

## The Cluster

- 512 GB300 GPUs, each with 288 GB of HBM, 2.5 PFLOPS of dense bf16 compute and
  5 PFLOPS in FP8.
- The GPUs sit in 8 **NVL domains** of 64 (64 of each NVL72 rack's 72 GPUs):
  an NVL domain is a group of GPUs connected to each other by NVLink. Inside
  an NVL domain every GPU reaches every other at 900 GB/s per direction, of
  which collectives over 64 GPUs reach about 640 GB/s. Between NVL domains
  traffic goes over InfiniBand: on this cluster each GPU has two 400 Gb/s
  NICs, 100 GB/s per direction, about 6x slower than NVLink collectives.
  Which parallelism lands on which link turns out to matter a lot
  ([[latency.2]]).

## The Training Run

- A global batch of 16M tokens per step: 2,048 sequences at 8K context, or 512
  at 32K.
- Mixed precision: master weights, gradients and optimizer state (Muon) stay in
  fp32; the dense linears (attention projections, shared experts) run their
  matmuls in bf16, and the routed experts in MXFP8, 8-bit operands with a
  shared scale per 32 elements, to use GB300's FP8 throughput. The Kimi K3
  report also limits MXFP8 to the routed experts. In TorchTitan's config:
    - `training.dtype = "float32"`: parameters and optimizer state are fp32.
    - `training.mixed_precision_param = "bfloat16"`: FSDP all-gathers
      parameters in bf16.
    - `training.mixed_precision_reduce = "float32"`: gradients are reduced in
      fp32.
    - DistMoE's `expert_precision="mxfp8"`: quantizes the gathered routed
      expert weights to MXFP8 for the matmuls.
- Routed experts run on DistMoE, which fuses token dispatch, the grouped expert
  GEMMs and the combine into a few kernels.

## Notes
