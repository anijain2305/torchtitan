"""All-to-all and all-gather bus bandwidth on 4 GPUs (run under different NCCL env)."""

import json
import os

import torch
import torch.distributed as dist


def bench(fn, iters=20):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters / 1e3


def main():
    dev = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(dev)
    dist.init_process_group("nccl", device_id=dev)
    w = dist.get_world_size()
    res = {}
    for mib in (8, 64, 256):
        n = mib * 2**20 // 2
        x = torch.randn(n, device=dev, dtype=torch.bfloat16)
        y = torch.empty_like(x)
        out = torch.empty(n * w, device=dev, dtype=torch.bfloat16)
        t = bench(lambda: dist.all_to_all_single(y, x))
        res[f"a2a {mib} MiB GB/s"] = round(mib * 2**20 * (w - 1) / w / t / 1e9, 1)
        t = bench(lambda: dist.all_gather_into_tensor(out, x))
        res[f"ag {mib} MiB/rank GB/s"] = round(mib * 2**20 * (w - 1) / t / 1e9, 1)
    if dist.get_rank() == 0:
        print(json.dumps(res))
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
