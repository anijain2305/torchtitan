"""Device memory NCCL holds outside PyTorch when collectives are captured in a
CUDA graph (NCCL_GRAPH_REGISTER), by group size and message size.

Run: torchrun --standalone --nproc-per-node=4 graph_register.py --group 4 --mib 256
"""

import argparse
import json
import os

import torch
import torch.distributed as dist

GIB = 2**30
ap = argparse.ArgumentParser()
ap.add_argument("--group", type=int, default=4)
ap.add_argument("--mib", type=int, default=256)
ap.add_argument("--op", default="all_gather", choices=["all_gather", "reduce_scatter", "all_reduce"])
ap.add_argument("--buffers", type=int, default=1, help="distinct buffers captured")
a = ap.parse_args()
rank = int(os.environ["RANK"])
dev = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
torch.cuda.set_device(dev)
dist.init_process_group("nccl", device_id=dev)
ranks = list(range(a.group))
g = dist.new_group(ranks) if a.group < dist.get_world_size() else dist.group.WORLD


def outside():
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return (total - free - torch.cuda.memory_reserved()) / GIB


out = {"group": a.group, "mib": a.mib, "op": a.op, "buffers": a.buffers,
       "reg": os.environ.get("NCCL_GRAPH_REGISTER", "default")}
if rank in ranks:
    n = a.mib * 2**20 // 2
    shards = [torch.randn(n // a.group, dtype=torch.bfloat16, device=dev) for _ in range(a.buffers)]
    fulls = [torch.empty(n, dtype=torch.bfloat16, device=dev) for _ in range(a.buffers)]

    def run():
        for s, f in zip(shards, fulls):
            if a.op == "all_gather":
                dist.all_gather_into_tensor(f, s, group=g)
            elif a.op == "reduce_scatter":
                dist.reduce_scatter_tensor(s, f, group=g)
            else:
                dist.all_reduce(f, group=g)

    run()  # eager: connections and buffers for this op
    out["eager"] = outside()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        run()
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    out["captured"] = outside()
    graph.replay()
    out["replayed"] = outside()
    if rank == 0:
        print("GRAPHREG " + json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in out.items()}), flush=True)
dist.barrier()
dist.destroy_process_group()
