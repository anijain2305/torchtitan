# The 8K activation-offload ramp

In the 512-GB300 climb, offloading the attention projections at 8K context
(8K-token microbatches, PP 8) started near 520 tok/s/GPU and was still
climbing at update 12 (about 950-980). The same recipe without offload ran
steady at 1,546. At 4K the same offload did not ramp. These scripts check
whether one node reproduces the ramp and what causes it.

## Files

- `ramp_recipe.py`: a one-GPU Kimi K3 proxy (full layer shapes, 8 layers with
  MLA at 3 and 7, 32 local experts, top-k 16), gradient accumulation over
  128K tokens per step. Knobs: `RAMP_SEQ`, `RAMP_OFFLOAD`, `RAMP_GRAPHS`,
  `RAMP_LAYERS`, `RAMP_STEPS`, `RAMP_TOKENS`.
- `run.sh <log> [ENV=VAL ...]`: runs the proxy from a TorchTitan checkout
  (`TITAN`, `PY`, `EXTRA_PYTHONPATH` for attention-gym).
- `scoped.sh <MemoryMax> <log> ...`: the same inside a systemd user scope
  with a host memory limit and no swap; prints the scope's peak.
- `pinned_bw.py`: the offloader's pinned-pool pattern alone (allocate once,
  D2H + H2D every step).
- `pin_rate.py`: pinned allocation rate per block size.

Setup: TorchTitan main (11d5e404e), PyTorch nightly 2.16.0.dev20261030, one
GB300 per run, eager unless noted.

## Results

tok/s on one GPU, offloading `attention.*.linear` (last block kept on GPU):

| Run | Step 1 | Step 2 | Steps 3-20 |
|---|---|---|---|
| 8K, no offload | 6,986 | 12,096 | 11,985-12,294 |
| 8K, offload (7.3 GiB per microbatch) | 6,652 | 11,906 | 11,396-12,092 (-1.6%) |
| 8K, offload, CUDA graphs (step 3 = capture) | 6,588 | 11,834 | 11,206-11,791 |
| 4K, no offload | 586 | 7,383 | 9,327-10,374 |
| 4K, offload | 4,714 | 9,927 | 9,561-10,280 (-0.9%) |
| 8K, offload, host limit 6% above peak | 1,936 | 9,961 | 11,750-12,100 |

No ramp: offload costs 1-2% from step 2 on, at 4K and 8K, with and without
CUDA graphs, and with a container-like host limit 0.9 GiB above the peak
(pinned memory counts against the cgroup limit: an 8 GiB pinned allocation
is OOM-killed under a 3 GiB limit).

Pinned allocation (`pin_rate.py`, `pinned_bw.py`):

- 16 GiB in 64 MiB to 1 GiB blocks: 8-9 GiB/s.
- 150 GiB (600 x 256 MiB, more than the node's free memory, so the kernel
  had to reclaim page cache): 241 s, 0.6 GiB/s, 15x slower.
- After allocation, D2H/H2D into the same buffers ran at 127-144 GB/s from
  the first step on: no bandwidth ramp.

## What the climb's runs have that the proxy doesn't: host memory near the limit

Each offloaded tensor at 8K is 2x its 4K size, but PP 8 keeps the same
number of chunk-microbatches in flight (rank 0 of PP 8, v = 2: 15 of chunk 0
and 8 of chunk 8, independent of the microbatch count). So 8K pins about 2x
the host memory of 4K. Estimated rank-0 pinned footprint for attention
projections: ~100 GiB raw, ~125-165 GiB after the offloader's power-of-two
buffer rounding (1.22x for KDA, 1.44x for MLA at 8K), plus the process
baseline. The four ranks of a host are the same PP stage, so stage-0 hosts
sit near the 845 GiB container limit. Recipe C (A plus FFN offload) was
killed by the host OOM killer during update 1.

The climb's ramps line up with host use per process:

| Run | Host per process | Ramp |
|---|---|---|
| 4K, attention projections offloaded | ~half of 8K | no |
| 1M, 10 MLA layers offloaded | ~45 GiB | no |
| 1M, 19 MLA layers offloaded | ~119 GiB (476 per host) | no |
| 8K, attention projections offloaded | ~150-200 GiB (estimate) | yes, 12+ updates |
| 1M, Dist-MoE saved state offloaded | ~199 GiB (dry-run RSS) | yes, ~9 updates |

## Conclusion

- The ramp is not a steady-state cost of the offloader. It is not pinned
  allocation in steady state either: the pool allocates its buffers once, and
  bandwidth into them is flat.
- It appears only when host use per process is near the container limit
  (~200 of ~211 GiB per GPU). Allocating pinned memory under reclaim is 15x
  slower than into free memory (measured here), which explains a slow first
  update. A ramp over 9-12 updates is not explained; sustained reclaim
  pressure on the rest of the process is the leading guess, unverified.
  Reproducing it needs a full host near its limit (4 processes, ~800 GiB
  pinned), which this shared dev machine cannot take.
- For the model: no per-byte offload term. Treat it as a host budget: keep
  pinned host memory, after power-of-two rounding, at or below ~160 GiB per
  GPU. Every climb run under ~120 GiB ran flat; both runs near 200 GiB ramped.
- Cheap fix to try first: size the pool's buffers to the bytes needed
  instead of the next power of two (saves 20-45% of host memory at 8K),
  since nothing varies in size here except the Dist-MoE / expert tensors.
