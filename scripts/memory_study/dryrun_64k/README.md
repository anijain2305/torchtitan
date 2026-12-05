# 64K fake-PG memory dry runs of the greedy's top layouts

Checks the training playbook's per-layer greedy (`layer_greedy.plan`) at
64K context, 33.55M tokens/update, 512 GB300, against PyTorch-managed memory
in a fake-process-group dry run of rank 0.

Files:
- `model_plan.py`: the greedy's per-layer plan and memory-model parts;
  writes `plan_cp{cp}_tp{tp}.json`. Run from the playbook root with
  `PYTHONPATH=.`.
- `kimi_k3_64k_dryrun.py`: recipe. Full 93-layer Kimi K3, PP1, EP64, Dist-MoE
  (MXFP8 experts, fast_math, default runtime: scratch factor 1.0),
  round-robin routing, DistMuon, FP32 master / grads / optimizer, CUDA
  graphs, per-block remat / offload from the plan JSON (`block_overrides`).
  Also backports `FSDPModule.get_all_gather_copy_in_stream` for an older local
  torch and logs peak allocated / reserved and the CUDA-graph pool per step.
- `run_dryrun.sh <tag> <gpu> [VAR=value ...]`: one fake run (NGPU=512) plus a
  host-RSS sampler.

## Results (2026-12-04)

GiB. "Graphed" = steps 2-5 (capture and replays); eager = step 1. The local
Dist-MoE build sizes its routing tables for the topology worst case, as the
climb ran, so compare with the model's `moe_capacity_ptrs=False` column.

| | PP1 TP2 (greedy #1) | PP1 CP2 Ulysses (greedy #2) |
|---|---|---|
| Model total, worst-case tables | 270.3 | 268.8 |
| Model total, capacity tables (what the search used) | 239.4 | 239.1 |
| Measured eager: peak allocated / reserved | 227.9 / 236.6 | 230.6 / 240.3 |
| Measured graphed: peak allocated / reserved | 251.0 / 260.0 | 253.7 / 265.6 |
| of which graph private pool / default pool | 170.8 / 89.2 | 176.4 / 89.2 |
| Allocated between steps (weights, optimizer, Dist-MoE arena) | 110.2 | 110.0 |
| Offloaded per microbatch (first forward) | 97.9 | 170.1 |
| Model host | 188.2 (159.9) | 189.4 (159.7) |
| Measured peak host RSS | 125.4 | 236.4 |
| Outside PyTorch's allocator in the fake run (context + Dist-MoE symmetric) | 8.6 | 8.9 |
| Model budget (276.6 - non-PyTorch) | 249.9 | 249.5 |

- Neither layout fits as run: graphed reserved 260.0 / 265.6 vs a 249.9 /
  249.5 budget. CP2 also exceeds the 205 GiB host limit per process (236 GiB).
- With capacity-sized Dist-MoE tables (the pending Dist-MoE fix), the GPU-kept
  Dist-MoE state shrinks by ~21 KB/token/layer: ~-31 GiB on 48 layers at
  32K tokens per GPU, so TP2 would land near 229 GiB and fit. Not measured.
- Model vs measured graphed reserved (worst-case tables): TP2 +10.3, CP2 +3.2
  GiB (model high).
- The parts don't map one to one: the Dist-MoE arena is 40.8 GiB (activation
  slots 20.1 + scratch 20.7, logged by dist_moe) vs the model's 7.4 GiB
  `moe_buffers`; the fitted working set (43.8) absorbs the difference.
- Ulysses buffers measured per MLA layer at 32K local tokens: core +
  all-to-all in/out = 4.14 GiB (135.7 KB/token; model 135.5 KB/token).
- Host: the model is 60 GiB high for TP2 and close for CP2. Under TP2 there are
  no Ulysses buffers, so TP2 offloads 98 GiB per microbatch vs CP2's 170.
- Fake-mode caveats: no NCCL buffers (the model adds ~8 GiB for them);
  CP2 with the varlen backend hit a cuDNN illegal instruction in the MLA
  backward under Ulysses, so CP2 ran with `attn_backend="flex"` (same saved
  bytes per token for attention outputs and log-sum-exp).
