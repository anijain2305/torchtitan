# DistMoE and memory outside PyTorch's allocator (GB300, 4 local GPUs)

Question: the memory model carried a fitted ~18 GB "Dist-MoE extra" outside
PyTorch, from the climb's runs. Is there a hidden cost in DistMoE that offsets
skipping NCCL's per-peer all-to-all buffers?

Files:
- `probe.py`: raw `symm_mem.empty` + `rendezvous` sizes, then one DistMoE
  context at Kimi K3's MoE shapes (latent 3,584, expert hidden 3,072, top-k 16,
  8K local tokens, EP 4), forward + backward.
- `kimi_k3_debug_real.py` + `run_real.sh`: real-PG TorchTitan, Kimi K3 debug
  flavor on 4 GPUs (meshes, DistMoE runtime with MXFP8 experts, DistMuon,
  CUDA graphs, optional PP), logging memory outside the allocator per step and
  every process group rank 0 creates (`PGLOG`).
- `graph_register.py`: collectives captured in a CUDA graph, NCCL_GRAPH_REGISTER
  on / off.

Findings (2026-12-05, NCCL 2.32.3, NVLS off as on this host's nccl.conf; NVLS
on adds ~0.05 GiB per communicator on 4 GPUs):
- `symm_mem.empty` costs exactly its size; `rendezvous` adds 0.
- A DistMoE context adds exactly its communication buffers outside PyTorch:
  +1.76 GiB at 8K local tokens (formula: T x 16 x 3,584 x 2 B x 2 = 1.75 GiB).
  Forward and backward add 0.
- Same TorchTitan run, eager, EP 4: DistMoE 2.33 GiB outside vs NCCL
  all-to-all 3.44 GiB. The difference is 3 peers x 0.38 GiB: DistMoE does skip
  NCCL's per-peer buffers.
- CUDA graphs (and NCCL graph registration) add ~0.06 GiB. Two runs showed
  +2 GiB; they did not reproduce and coincided with another job on the GPUs
  (device-wide used memory counts every process).
- PP layouts create more communicators than the model's 8: PP 2 x dp_shard 2
  x EP 2 creates 11-12 real communicators per rank (world; pp three times, once
  per mesh view; dp_shard; dp; ep; loss; two optimizer meshes).
- The two climb data points behind the fitted 18 GB both subtract only
  PyTorch's *allocated* memory from the GPU's in-use memory, omitting reserved
  but unallocated (large under CUDA graphs outside the graph): 4K PP8 "29 GiB"
  is at most ~26.7 GiB against that stage's logged peak reserved, and the 1M
  "21.6 GiB" run was the Megatron layout (TP4/PP4/CP32), not a PP4 DistMoE run.

Not measured here: per-communicator cost for 64-rank groups across the
multi-node NVLink fabric and for groups that span NVL domains over IB.
