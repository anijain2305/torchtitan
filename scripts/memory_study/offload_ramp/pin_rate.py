"""Pinned host allocation rate: torch.empty(pin_memory=True) per block size.

python pin_rate.py --total-gib 20 --mib 128 256 1024
"""

import argparse
import time

import torch


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--total-gib", type=float, default=20)
    p.add_argument("--mib", type=int, nargs="+", default=[128, 256])
    a = p.parse_args()
    torch.cuda.init()
    for mib in a.mib:
        n = int(a.total_gib * 1024 // mib)
        t0 = time.perf_counter()
        bufs = [
            torch.empty(mib << 20, dtype=torch.uint8, pin_memory=True) for _ in range(n)
        ]
        dt = time.perf_counter() - t0
        print(
            f"{mib:5d} MiB x {n:4d}: {dt:6.1f} s, {n * mib / 1024 / dt:5.2f} GiB/s",
            flush=True,
        )
        del bufs
        torch._C._host_emptyCache()


if __name__ == "__main__":
    main()
