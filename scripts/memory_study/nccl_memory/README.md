# NCCL memory on GB300

Device memory NCCL holds outside PyTorch's allocator, per communicator and per
all-to-all peer, and what channel caps cost in bandwidth. Run on one 4-GPU
GB300 node (NCCL 2.32.3):

    NCCL_DEBUG=WARN torchrun --nproc-per-node 4 probe.py --graph   # memory per step
    NCCL_DEBUG=WARN torchrun --nproc-per-node 4 bw.py              # a2a / all-gather GB/s
    NCCL_DEBUG=WARN torchrun --nproc-per-node 4 pergroup.py        # per-group max_ctas

Findings (2026-12-04): ~1.0 GiB of ring/tree buffers per communicator, ~0.38
GiB per NVLink all-to-all peer (NCCL gives every GB300 NVLink peer 32
channels), 0.68 GiB CUDA context, ~0 for CUDA graph capture. A per-group
`max_ctas = 8` cuts a communicator from 1.9 to 0.43 GiB, and a 4-rank
all-to-all from 413 to 130 GB/s.
