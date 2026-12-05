"""Does D2H/H2D bandwidth into freshly pinned host buffers ramp over steps?

Mimics the offloader's pinned pool at the climb's 8K tensor sizes: each
"step" offloads `--buffers` tensors of `--mib` MiB (D2H on one stream) and
reloads them (H2D on another), reusing the same pinned buffers every step,
as the offloader's pool does after its first step. Prints per-step time and
GB/s, plus the time to allocate the pinned buffers in step 0.

  python pinned_bw.py --mib 1104 --buffers 96 --steps 15
"""

import argparse
import time

import torch


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mib", type=float, default=1104.0)
    p.add_argument("--buffers", type=int, default=96)
    p.add_argument("--steps", type=int, default=15)
    p.add_argument("--gpu-buffers", type=int, default=8)
    a = p.parse_args()
    nbytes = int(a.mib * 2**20)
    cap = 1 << (nbytes - 1).bit_length()
    dev = torch.device("cuda")
    src = [
        torch.empty(nbytes, dtype=torch.uint8, device=dev) for _ in range(a.gpu_buffers)
    ]
    d2h, h2d = torch.cuda.Stream(), torch.cuda.Stream()
    host: list[torch.Tensor] = []
    for step in range(a.steps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        alloc = 0.0
        for i in range(a.buffers):
            if step == 0:
                ta = time.perf_counter()
                host.append(
                    torch.empty(cap, dtype=torch.uint8, pin_memory=True)[:nbytes]
                )
                alloc += time.perf_counter() - ta
            with torch.cuda.stream(d2h):
                host[i].copy_(src[i % a.gpu_buffers], non_blocking=True)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        for i in range(a.buffers):
            with torch.cuda.stream(h2d):
                src[i % a.gpu_buffers].copy_(host[i], non_blocking=True)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        gb = nbytes * a.buffers / 1e9
        print(
            f"step {step:2d}  pinned alloc {alloc:6.2f} s  "
            f"D2H {gb / (t1 - t0 - alloc):6.1f} GB/s  H2D {gb / (t2 - t1):6.1f} GB/s  "
            f"host {torch.cuda.host_memory_stats().get('reserved_bytes.current', 0) / 2**30:7.1f} GiB",
            flush=True,
        )


if __name__ == "__main__":
    main()
