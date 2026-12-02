# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Step 2 for Kimi K3: one sequence's stashed activations, without remat,
offload or DistMoE (the post's "How big are the activations?").

    python -m torchtitan.experiments.training_playbook.examples.kimi_k3.check_activations
"""

import re
from dataclasses import replace

from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.experiments.training_playbook.memory.activations import (
    ActivationInventory,
    measure_saved_activations,
)


def kimi_k3_model_config(seq_len: int):
    from torchtitan_recipes.overrides.kimi_attention_residual import (
        TritonAttentionResidual,
    )

    from torchtitan.models.kimi_k3 import build_model_config

    cfg = build_model_config(
        "Kimi-K3", parallelism=ParallelismConfig(), seq_len=seq_len
    )
    # The study runs the fused Triton attention residual: it reads the block
    # stack and the partial sum directly instead of saving a concatenated copy.
    attn_res = TritonAttentionResidual.Config()
    return replace(
        cfg,
        attention_residual=attn_res,
        layers=[replace(lc, attention_residual=attn_res) for lc in cfg.layers],
    )


def component(inv: ActivationInventory, module: str) -> str:
    """The post's breakdown of one sequence's stash."""
    m = re.match(r"layers\.(\d+)\.?(.*)", module)
    if m is None:
        return "Shared experts, norms, head, loss, layer 0"
    layer, local = int(m.group(1)), m.group(2)
    if layer > 0 and local.startswith("feed_forward") and "shared_experts" not in local:
        return "Routed experts"
    if local.split(".")[0] == "attention":
        return "Attention (KDA and MLA)"
    if local == "" or "_res_" in local:
        return "Attention residuals"
    return "Shared experts, norms, head, loss, layer 0"


def main() -> int:
    want = {8192: 746e9, 32768: 3.0e12}
    want_parts = {
        "Routed experts": 420e9,
        "Attention (KDA and MLA)": 244e9,
        "Shared experts, norms, head, loss, layer 0": 57e9,
        "Attention residuals": 25e9,
    }
    fails = []
    for seq_len, total in want.items():
        inv = measure_saved_activations(kimi_k3_model_config(seq_len), seq_len=seq_len)
        ok = abs(inv.total - total) <= 0.01 * total
        fails += [] if ok else [seq_len]
        print(
            f"{seq_len:>6} tokens: {inv.total / 1e9:8.1f} GB  (post: {total / 1e9:g} GB)"
            f" {'ok' if ok else 'FAIL'}"
        )
        if seq_len == 8192:
            parts: dict[str, int] = {}
            for s in inv.saved:
                c = component(inv, s.module)
                parts[c] = parts.get(c, 0) + s.nbytes
            # The attention / rest split depends on which module is billed for
            # a shared storage, and the study's module tree was named
            # differently: those two rows are informational (+-3 GB).
            checked = ("Routed experts", "Attention residuals")
            for c, w in want_parts.items():
                ok = abs(parts[c] - w) <= 0.01 * w + 0.5e9 or c not in checked
                fails += [] if ok else [c]
                tag = ("ok" if ok else "FAIL") if c in checked else ""
                print(
                    f"    {c:<44} {parts[c] / 1e9:6.1f} GB  (post: {w / 1e9:g}) {tag}"
                )
    print("\nall checks passed" if not fails else f"\nFAILED: {fails}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
