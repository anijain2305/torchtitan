"""Measure device memory held outside PyTorch's caching allocator, step by step.

non_torch = (total - free) from cudaMemGetInfo  -  torch.cuda.memory_reserved()

Run: torchrun --nproc-per-node 4 probe.py [--extra-groups N] [--graph]
"""

import argparse
import json
import os

import torch
import torch.distributed as dist

GIB = 1024**3


def non_torch_gib():
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return (total - free - torch.cuda.memory_reserved()) / GIB


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--extra-groups", type=int, default=3)
    p.add_argument("--graph", action="store_true")
    p.add_argument("--msg-mib", type=int, default=64)
    args = p.parse_args()

    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    dev = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(dev)
    steps = []

    def mark(name):
        steps.append((name, round(non_torch_gib(), 3)))

    torch.empty(1, device=dev)
    mark("cuda context")
    dist.init_process_group("nccl", device_id=dev)
    dist.barrier()
    mark("init + barrier")

    n = args.msg_mib * 1024 * 1024 // 2
    x = torch.randn(n, device=dev, dtype=torch.bfloat16)
    dist.all_reduce(x)
    mark("all_reduce")
    out = torch.empty(n * world, device=dev, dtype=torch.bfloat16)
    dist.all_gather_into_tensor(out, x)
    dist.reduce_scatter_tensor(x, out)
    mark("all_gather + reduce_scatter")
    y = torch.empty_like(x)
    dist.all_to_all_single(y, x)
    mark("all_to_all")
    nxt, prv = (rank + 1) % world, (rank - 1) % world
    ops = [dist.P2POp(dist.isend, x, nxt), dist.P2POp(dist.irecv, y, prv)]
    for w in dist.batch_isend_irecv(ops):
        w.wait()
    mark("send/recv ring")

    groups = []
    for i in range(args.extra_groups):
        g = dist.new_group(list(range(world)))
        groups.append(g)
        dist.all_reduce(x, group=g)
        dist.all_gather_into_tensor(out, x, group=g)
        dist.all_to_all_single(y, x, group=g)
        mark(f"extra group {i + 1} (ar + ag + a2a)")

    if args.graph:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                dist.all_reduce(x)
                dist.all_to_all_single(y, x)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            dist.all_reduce(x)
            dist.all_gather_into_tensor(out, x)
            dist.all_to_all_single(y, x)
        g.replay()
        mark("graph capture + replay (ar + ag + a2a)")

    if rank == 0:
        env = {k: v for k, v in os.environ.items() if k.startswith(("NCCL_NVLS", "NCCL_RUNTIME", "CUDA_DEVICE_MAX", "NCCL_BUFFSIZE", "NCCL_NCHANNELS", "NCCL_P2P_NCH", "NCCL_MIN_NCH", "NCCL_MAX_NCH"))}
        print(json.dumps({"env": env, "steps": steps}))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
