"""Where DistMoE's memory outside PyTorch's caching allocator goes.

Per rank, after each stage: driver-used (total - free) minus PyTorch reserved.
Run: torchrun --standalone --nproc-per-node=4 probe.py [--tokens 8192] [--experts-per-rank 14]
"""

import argparse
import json
import os

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

GIB = 2**30
ap = argparse.ArgumentParser()
ap.add_argument("--tokens", type=int, default=8192)
ap.add_argument("--experts-per-rank", type=int, default=14)
ap.add_argument("--stages", default="raw,dm")
ap.add_argument("--out", default=None)
a = ap.parse_args()

rank = int(os.environ["LOCAL_RANK"])
dev = torch.device("cuda", rank)
torch.cuda.set_device(dev)
rows = []


def snap(stage):
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    used = total - free
    res = torch.cuda.memory_reserved()
    rows.append({"stage": stage, "used_gib": used / GIB, "reserved_gib": res / GIB,
                 "outside_gib": (used - res) / GIB})
    if rank == 0:
        prev = rows[-2]["outside_gib"] if len(rows) > 1 else 0.0
        print(f"{stage:48s} used {used / GIB:7.2f}  reserved {res / GIB:7.2f}  "
              f"outside {(used - res) / GIB:7.2f}  (+{(used - res) / GIB - prev:6.2f})", flush=True)


torch.zeros(1, device=dev)
snap("cuda context")
dist.init_process_group("nccl", device_id=dev)
g = dist.group.WORLD
x = torch.ones(1 << 20, device=dev)
dist.all_reduce(x)
torch.cuda.synchronize()
snap("nccl init + all_reduce")

if "raw" in a.stages:
    for nbytes in (64 << 20, 1 << 30, 4 << 30):
        t = symm_mem.empty(nbytes, dtype=torch.uint8, device=dev)
        snap(f"symm_mem.empty {nbytes / GIB:.3f} GiB")
        h = symm_mem.rendezvous(t, group=g)
        snap(f"  rendezvous")
        del h, t
        torch.cuda.synchronize()
        snap(f"  freed")

if "dm" in a.stages:
    import dist_moe

    W = dist.get_world_size()
    T, D, F, K = a.tokens, 3584, 3072, 16
    E_loc = a.experts_per_rank
    E = E_loc * W
    torch.manual_seed(0)
    x_TD = torch.randn(T, D, dtype=torch.bfloat16, device=dev, requires_grad=True)
    gid = dist.get_rank() * T + torch.arange(T, device=dev)
    ids = (gid[:, None] * K + torch.arange(K, device=dev)[None, :]) % E  # balanced routing
    scores = torch.full((T, K), 1.0 / K, device=dev, requires_grad=True)
    w13 = (torch.randn(E_loc, 2 * F, D, dtype=torch.bfloat16, device=dev) * 0.02).requires_grad_()
    w2 = (torch.randn(E_loc, D, F, dtype=torch.bfloat16, device=dev) * 0.02).requires_grad_()
    snap("inputs + expert weights")
    cfg = dist_moe.Config(max_num_local_input_tokens=T, hidden_dim=D, intermediate_dim=F,
                          top_k=K, num_experts=E, max_moe_layers_per_activation_slot=1,
                          device_scratch_capacity_factor=1.25, activation_slot_capacity_factor=1.0,
                          num_activation_slots=1, activation="swiglu")
    ctx = dist_moe.create_context(group=g, config=cfg, device=dev)
    snap("dist_moe.create_context")
    ctx.select_activation_slot(activation_slot=0, num_moe_layers_in_slot=1)
    for i in range(3):
        out = dist_moe.routed_experts(x_TD, ids, scores, w13, w2, ctx)
        out.float().sum().backward()
        snap(f"fwd + bwd {i}")
    del out
    ctx.close()
    torch.cuda.synchronize()
    snap("context.close")

if a.out and rank == 0:
    json.dump(rows, open(a.out, "w"), indent=1)
dist.destroy_process_group()
