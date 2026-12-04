# Training Playbook: Pick a Parallelism Config Before the Hero Run

A performance model for a training step, from memory to step time, and a
search that uses it to rank parallelism configs. It formalizes the method of
the post "What Is the Fastest Way to Train Kimi K3 on 512 GB300s?", with
Kimi K3 as the worked example that reproduces the post's numbers.

```
   model config + recipe                cluster file              measured runs (optional)
          |                                  |                              |
  1. weights:   ShardingConfig walk ---------+------------------------------+
     (memory/params.py, weights.py)          |                              |
  2. activations: FakeTensorMode stash,      |            peaks override estimates
     greedy remat / offload fit              |                              |
     (memory/activations.py, fit.py) --------+------------------------------+
  3. latency:  per-layer compute (model plug-in) + comm bytes x cluster
     + overlap penalties + PP simulation (latency/)
  4. rank:     enumerate -> fit -> step time -> report (search.py)
```

## The Four Steps

1. **Weights** (`memory/params.py`, `memory/weights.py`). Build the model on
   the meta device and record each parameter: routed expert or dense, and
   TP-sharded or whole, both read from its `ShardingConfig` placements; its
   optimizer from the recipe's `OptimizersContainer` patterns. The weight
   footprint per GPU is the persistent state (master weights, gradients,
   optimizer state, per ZeRO stage) plus the working set (compute weights and
   unsharded gradients kept to compute): ZeRO-1 keeps the stage's whole,
   ZeRO-3 two FSDP units in flight. EP is carved from the stage's GPUs, TP
   has its own axis, PP holds one stage.
2. **Activations** (`memory/activations.py`, `memory/fit.py`). One forward +
   loss of the full-size model under `FakeTensorMode`, with the model's
   `local_compile` regions on a fake-tensor backend and the recipe's remat
   policy, under a `torch_remat` saved-tensor hook: every stashed storage,
   deduplicated, billed to the module that saved it. A config's peak is its
   weights + the in-flight share of the stash (1 without PP; the schedule's
   microbatches in flight x chunk layers on PP rank 0) + extras (MoE scratch,
   recompute working set, loss). The greedy search walks
   `nothing -> offload -> MoE recomputes -> recompute attention -> full remat`
   and buys back the MoE kernel's activation buffer with what is left.
3. **Latency** (`latency/`). Per-layer forward / backward compute comes
   from a model plug-in (`latency.step.ModelCosts`) measured at each config's
   shapes. Communication comes from generic formulas: FSDP gathers each
   layer's dense parameters (TP-sharded at `1 / tp`) and each EP rank's
   experts; EP moves `tokens x top-k x dispatch width`; TP (SP) gathers and
   reduce-scatters `tokens x dim` around attention and the feed-forward; CP
   and the PP hop payload are model hooks. Collective times come from the
   cluster file (`cluster/gb300.json`): NCCL's measured NVLink bus bandwidth
   at the message size, and across NVLink domains the NICs the group has per
   domain. A collective overlapping compute slows both down (measured
   factors). PP is an event simulation of 1F1B / Interleaved 1F1B.
4. **Rank** (`search.py`). Enumerate PP / VPP / CP / TP / EP / sequences per
   microbatch under TorchTitan's constraints, fit each config, time the ones
   that fit, rank. `validate.py` compares the model with measured runs.

## Kimi K3 on GB300 (worked example)

```bash
P=torchtitan.experiments.training_playbook.examples.kimi_k3
python -m $P.check_weights       # step 1: the post's weight footprints
python -m $P.check_activations   # step 2: 746 GB per 8K sequence
python -m $P.fit_tables          # step 2: the post's fit tables (47 configs)
python -m $P.rank                # step 4: the post's ranking, 8K and 32K
python -m $P.validate_runs       # the model vs 7 GB200 and 30 GB300 runs (4K to 1M)
python -m $P.explore --gpus 1024 --seq-len 16384 --global-tokens 16777216
```

`explore` runs the whole playbook at any GPU count, sequence length and batch.
Where the study measured the exact config (512 GPUs, 16M tokens, 8K / 32K,
the post's configs), its fit uses the measured peaks; elsewhere it estimates
them (`KimiK3Fit.estimate_fit`). On the post's 45 FSDP / PP configs, the
estimate picks the same remat setting as the measured peaks.
`--estimate-only` ignores the measurements; `--dense-precision mxfp8` runs
the dense GEMMs in MXFP8 as the GB300 recipes do (router and LatentMoE
projections stay bf16; `mxfp8_latent` converts those too). Unlike `rank`
(the post's ideal pipeline), `explore` charges the cluster's measured PP
overhead per microbatch per chunk.

Kimi-specific pieces live in `examples/kimi_k3/`: `costs.py` (kernel tables
for the dense GEMMs, DistMoE, MLA and KDA; the memory-bound byte model; the
remat calibration; AttnRes hop payloads and CP), `fit_tables.py` (how the
study's runs anchor each config) and `bench/` (the study's measurements).

Example at 512 GPUs, 8K, 16M tokens (top 3 of 372 configs that fit):

| Rank | Config | Setting | Step | tok/s/GPU |
|---|---|---|---|---|
| 1 | PP 8, v = 4, EP 64 | offload + recompute attention, +25% DistMoE buffer | 20.7 s | 1,587 |
| 2 | PP 4, v = 4, EP 64 | offload + recompute attention, +5% DistMoE buffer | 20.9 s | 1,571 |
| 3 | PP 8, v = 2, EP 64 | offload + recompute attention, +20% DistMoE buffer | 21.1 s | 1,557 |

Row 2 was not in the post's search space (EP smaller than the stage).

### Validation on 512 GB300 (4K to 1M)

`validate_runs` replays 30 runs of the 512-GB300 climb (the 512-GB300 climb log) with each run's layout, batch, precision and closest
remat / offload setting, on the climb's trace calibration
(`KimiK3Costs(climb_traces=True)`, which `explore` uses too). Errors are
model over measured step time:

| Context | Runs | Model error | Layout order within the context |
|---|---|---|---|
| 4K / 8K (before the runtime fixes) | 14 | -15% to -4% | Spearman +0.88 (16.78M), +0.50 (33.55M) |
| 16K | 4 | -8% to +3% | exact (Spearman +1.00) |
| 64K | 3 | +4% to +7% | the three measured within 0.4%; the model spreads them 3% |
| 256K | 4 | -10% to -2%; CP 8 -23% | right except CP 8, whose run had rank skew in its collectives |
| 1M | 5 | -7% to -5%; Flex MLA -19% | right; the model assumes FA4 (no Flex) |

It also replays the climb's policy-only steps (same layout, per-layer
`LayerPolicy`), model gain vs measured gain: 1M MLA core attention
offloaded on 10 layers +6.7% vs +7.5%, then on all 19 +5.8% vs +6.3%; 4K
chunk-last layers kept on GPU + core attention saved on layers 79-92 +1.3%
vs +1.7%; 64K latent MXFP8 + MLA core saved on stages 2-7 +1.5% vs +4.9%;
16K KDA-40 +0.5% vs +3.0%. Repeats of one recipe differ by up to 5%, so
gaps under that are noise.

What the climb's traces changed (per class, model vs trace on the 16K, 64K
(all 8 PP ranks), 256K and 1M runs): attention residuals run in half the
post's time (fused Triton kernels); KDA under CP >= 8 costs 2.0x-3.2x its
CP 1 time per token; DistMoE dispatches MXFP8 tokens; CP collectives run
exposed (nothing overlaps them under CUDA graphs), as the model assumes;
offload copies are mostly hidden (0.1-0.6 s exposed per step).

## DeepSeek-V3 (a model without measurements)

`examples/deepseek_v3/explore.py` runs the playbook for DeepSeek-V3 671B
with nothing model-specific but its attention shape: the generic weight walk
and fake-tensor stash (no remat, default remat, full remat), and
`latency/roofline.py`, which times layers from FLOPs and bytes at assumed
efficiencies. At the verified 671B recipe's batch (512 GPUs, 4K, 63M tokens)
the recipe's own config (PP 4 interleaved, v = 4, EP 64, no remat) ranks
11th, 7% behind PP 2 (fourth and within 3% with the post's ideal pipeline;
the per-chunk PP overhead was measured on Kimi K3 and is assumed to carry
over). Use it as a first ranking, then measure the top
configs with fake-PG runs and replace the roofline's pieces.

```bash
python -m torchtitan.experiments.training_playbook.examples.deepseek_v3.explore \
    --gpus 512 --seq-len 4096 --global-tokens 62914560
```

## Using It for Another Model or Cluster

- **Cluster**: write `cluster/<name>.json` (same keys as `gb300.json`). The
  NCCL curves come from nccl-tests (all-gather, reduce-scatter, all-to-all,
  send/recv) on 4 GPUs and on 16 / 32 GPUs of one NVLink domain; the overlap
  factors from running a GEMM and a memory-bound kernel under each collective.
- **Model**: weights and activations need nothing model-specific beyond the
  model config and the recipe. The latency model needs a `ModelCosts`
  plug-in: per-layer compute at a config's shapes (from fake-PG runs, or
  kernel benchmarks at those shapes), the memory-bound work, CP
  communication, the PP hop payload, the head, and the optimizer step.
  `latency/roofline.py` is a starting point that needs no measurements. The
  memory fit needs a stash per remat setting (`measure_saved_activations`
  with the recipe's remat config) and the extras, backed out of one measured
  peak.

## Caveats

- **GB300 numbers** hold with NCCL's default 32 channels. 64-GPU groups use
  the 32-GPU NVLink curve.
- **Outside the measured range** (8K / 32K, CP <= 4, TP <= 8), Kimi K3's
  kernel tables are interpolated over log sequence length and clamped: MLA's
  FlashAttention efficiency, KDA's CP slowdown and TP speedup, the dense
  GEMMs' time per row. Past 32K, FA4 follows one point from a 256K run's
  trace; KDA under CP >= 8 follows the climb's traces (by tokens per GPU).
  The compute calibration (`compute_scale`) is taken from the
  nearest measured context. The optimizer step scales with
  `512 / num_gpus`.
- **CP communication** is modeled as exposed (Ulysses for MLA, the KDA state
  all-gather), as the climb's traces show it. Their sizes match within 25%
  at 64K / 256K; at CP 8 the KDA state all-gather also absorbs skew between
  CP ranks (0.9 s at 64K vs the model's 0.2 s), and at 1M (no CUDA graphs)
  the all-to-alls took 2.2 s vs 0.6 s.
- **Save policies**: full remat, attention-only recompute (with
  `dense_keep`, the share of dense linears saved), dense-only recompute
  (core attention saved) or none, per layer (`StepConfig.layer_policy`) in
  the latency model. The memory fit still picks one setting for all layers,
  and outside the post's configs its estimates are off by tens of GiB both
  ways (it does not know the climb's levers: DistMoE's saved state
  offloaded, MLA core attention saved or offloaded per layer). Keeping
  DistMoE intermediates (slot factor 0.3) measured -2% at 4K where the
  model predicts +4%.
- **PP overhead**: the event simulation is ideal; `pp_chunk_overhead_s`
  (cluster file) adds the exposed PP send / receive time per microbatch per
  chunk measured in traces (3.9 ms with 32 hardware queues and the P2P
  fix, about 10 ms before). Layer splits default to even layer counts;
  `StepConfig.layer_split` takes a balanced one.
- **Not modeled**: fused collective-matmul TP (pytorch/torchtitan#6493; today's async TP is
  modeled), DistMoE routing imbalance, CPU-side gaps.
- **Offload**: each chunk's last layer is not offloaded by default (its
  reload would have nothing to hide behind; `offload_last` overrides). The
  copies cross the host link (`host_link_GBps`) behind the neighbouring
  layer's forward / backward and are exposed when that is too short;
  `offload_prefetch="microbatch"` models a PP schedule that prefetches
  behind other microbatches instead (not in TorchTitan today). Offloaded
  bytes per token per layer come from the 64K trace whatever is offloaded.
- **ZeRO-1 without PP** (the post's ZeRO-1 + EP 128 rows) is not something
  TorchTitan runs; the search leaves it out.
- **Absolute step times**: 8-28% optimistic on the GB200 runs; -15% to +7%
  on the 512-GB300 runs (median -7%). Runtime stalls (8 hardware queues,
  chained PP receive kernels), Flex attention and rank skew are outside the
  model; the ranking is what the model is for.
