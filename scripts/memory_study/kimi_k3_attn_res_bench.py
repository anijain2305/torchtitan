# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Time Kimi K3's attention-residual mix, forward + backward, at the real shapes
of every layer, for three implementations:

  - native: TorchTitan's PyTorch code (AttentionResidual.__call__ in
    torchtitan/models/kimi_k3/model.py), eager;
  - compiled: the same code under torch.compile with dynamic shapes, as its
    local_compile("attention_residual", dynamic=True) region runs (the stack
    depth N is symbolic);
  - compiled_static: the same with static shapes, one graph per stack depth;
  - triton: the fused override (torchtitan_recipes/overrides/
    kimi_attention_residual.py), what the study uses.

Per layer l (block b = l // 12, stack = b + 1 entries): the attention mix reads
the stack plus the block's partial sum (no partial at a block's first layer),
the feed-forward mix the stack plus the partial. Times are summed kernel time
(profiler), the same as the study's CUDA-graph kernel time; per step at 8K,
FSDP 512 + EP 64 runs 4 microbatches of 8,192 tokens. The achieved bandwidth uses
the post's byte model without the remat forward (this benchmark runs forward +
backward once): (6 n + 4) x D bytes per token per mix over n sources.

Run: PYTHONPATH=.:scripts/memory_study python scripts/memory_study/kimi_k3_attn_res_bench.py
Writes bench/attn_res_GB300.json.
"""

import json
from pathlib import Path

import torch
from kimi_k3_kda_cp_bench import time_ms
from torchtitan_recipes.overrides.kimi_attention_residual import attention_residual_op

T, D, EPS, LAYERS, BLOCK, MICROBATCHES = 8192, 7168, 1e-6, 93, 12, 4
HBM = 8e12


def native(partial_TD, block_TND, proj_1D, norm_D):
    """AttentionResidual.__call__'s body (kimi_k3/model.py)."""
    values_TND = block_TND if partial_TD is None else torch.cat((block_TND, partial_TD.unsqueeze(1)), dim=1)
    values_float = values_TND.float()
    variance = values_float.pow(2).mean(dim=-1, keepdim=True)
    keys_TND = values_float * torch.rsqrt(variance + EPS)
    score_weight_D = norm_D.float() * proj_1D.squeeze(0).float()
    scores_TN = (keys_TND * score_weight_D).sum(dim=-1)
    probs_TN1 = torch.softmax(scores_TN, dim=-1).unsqueeze(-1)
    return (probs_TN1 * values_float).sum(dim=1).to(values_TND.dtype)


compiled = torch.compile(native, dynamic=True)  # as the local_compile region runs
# one graph per stack depth (16 shapes): its own wrapper, so Dynamo keeps a
# separate cache from the dynamic one, and a recompile limit above 16
torch._dynamo.config.recompile_limit = 64
compiled_static = torch.compile(lambda *args: native(*args), dynamic=False)


def triton(partial_TD, block_TND, proj_1D, norm_D):
    return attention_residual_op(partial_TD, block_TND, proj_1D, norm_D, EPS)


def mixes():
    """(stack entries, has partial) of every mix in the model, with its count."""
    out = {}
    for l in range(LAYERS):
        b, first = l // BLOCK, l % BLOCK == 0
        for key in ((b + 1, not first), (b + 1, True)):  # attention mix, feed-forward mix
            out[key] = out.get(key, 0) + 1
    return out


def main():
    import torch.distributed as dist

    if not dist.is_initialized():  # time_ms synchronizes ranks; one rank here
        dist.init_process_group("nccl", init_method="tcp://127.0.0.1:29541", rank=0, world_size=1)
    dev = torch.device("cuda")
    torch.manual_seed(0)
    res = {"T": T, "D": D, "microbatches": MICROBATCHES, "impls": {}}
    for name, fn in (("native", native), ("compiled", compiled), ("compiled_static", compiled_static),
                     ("triton", triton)):
        total_ms, total_bytes, per = 0.0, 0.0, {}
        for (n_stack, has_partial), count in sorted(mixes().items()):
            block = torch.randn(T, n_stack, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
            partial = torch.randn(T, D, device=dev, dtype=torch.bfloat16, requires_grad=True) if has_partial else None
            proj = (torch.randn(1, D, device=dev, dtype=torch.bfloat16) * 0.02).requires_grad_()
            norm = torch.ones(D, device=dev, dtype=torch.bfloat16, requires_grad=True)
            grad = torch.randn(T, D, device=dev, dtype=torch.bfloat16)

            def step():
                fn(partial, block, proj, norm).backward(grad)
                for t in (block, partial, proj, norm):
                    if t is not None:
                        t.grad = None

            ms = time_ms(step, iters=5, warmup=3, repeats=3)
            n = n_stack + (1 if has_partial else 0)
            nbytes = (6 * n + 4) * D * T  # forward + backward, no remat replay
            per[f"n{n_stack}{'p' if has_partial else ''}"] = {"count": count, "ms": ms, "bw_frac": nbytes / (ms * 1e-3) / HBM}
            total_ms += count * ms
            total_bytes += count * nbytes
            del block, partial
        step_s = total_ms * MICROBATCHES / 1e3
        res["impls"][name] = {"per_mix": per, "step_s": step_s, "bw_frac": total_bytes / (total_ms * 1e-3) / HBM}
        print(f"{name:16s} {step_s:6.2f} s per step (8K, 4 microbatches), {res['impls'][name]['bw_frac']:.0%} of HBM bandwidth", flush=True)
    out = Path(__file__).resolve().parent / "bench" / "attn_res_GB300.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
