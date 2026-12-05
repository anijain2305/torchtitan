# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Fake-PG memory dry run of Kimi K3 at 64K context on 512 GB300, PP1.

Layout and per-layer remat / offload policy come from the training
playbook's per-layer greedy (``plan_cp{cp}_tp{tp}.json``, written by
``model_plan.py``). Settings follow the 512-GB300 climb: Dist-MoE with MXFP8
routed experts (fast_math), default Dist-MoE runtime (scratch factor 1.0),
round-robin (balanced) routing, dense MXFP8 off (main's recipe default),
DistMuon, FP32 master weights / gradients / optimizer state, CUDA graphs.

Environment:
  DRYRUN_CP, DRYRUN_TP   layout (default CP1 TP2)
  DRYRUN_POLICY          "plan" (default) or a path to another plan JSON
  DRYRUN_GRAPHS          1 (default) / 0
  DRYRUN_STEPS           default 4
"""

import json
import os
from pathlib import Path
from typing import cast

from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import LRSchedulersContainer, Optim
from torchtitan.components.tokenizer import MultiModalTokenizer
from torchtitan.config import CommConfig, derive, PrecisionConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import transform_model_config_
from torchtitan.distributed.activation_remat import (
    ActivationRematConfig,
    BlockRematOverride,
)
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.common.dist_moe import DistMoeRuntime
from torchtitan.models.common.moe import MoE, RoundRobinTokenChoiceTopKRouter
from torchtitan.models.kimi_k3 import (
    build_model_config,
    KIMI_K3_SPECIAL_TOKENS,
    KimiK3Model,
)
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.trainer import Trainer

from torchtitan_recipes.dist_moe import require_dist_moe
from torchtitan_recipes.models.kimi_k3 import dist_muon_optimizer

HERE = Path(__file__).resolve().parent


def _backport_fsdp_copy_in_stream() -> None:
    """The local torch build predates FSDPModule.get_all_gather_copy_in_stream
    (pytorch/pytorch#205180), which TorchTitan's offloader calls. Same body as
    upstream; dry-run scaffolding only."""
    from torch.distributed.fsdp import FSDPModule

    if hasattr(FSDPModule, "get_all_gather_copy_in_stream"):
        return

    def get_all_gather_copy_in_stream(self):
        state = self._get_fsdp_state()
        if state._is_root is None:
            raise RuntimeError("call after the root FSDP module's first forward")
        return state._comm_ctx.all_gather_copy_in_stream

    FSDPModule.get_all_gather_copy_in_stream = get_all_gather_copy_in_stream


_backport_fsdp_copy_in_stream()


def _log_memory_per_step() -> None:
    """Log, per step: peak allocated / active / reserved, device memory in use
    outside PyTorch's allocator, and reserved memory by pool (CUDA-graph
    private pools vs the default pool). Dry-run scaffolding only."""
    import torch

    from torchtitan.observability import metrics

    monitor = next(
        v for v in vars(metrics).values()
        if isinstance(v, type) and hasattr(v, "get_peak_stats")
    )
    orig = monitor.get_peak_stats
    gib = 2**30

    def get_peak_stats(self):
        st = torch.cuda.memory_stats()
        free, total = torch.cuda.mem_get_info()
        pools: dict = {}
        for seg in torch.cuda.memory_snapshot():
            key = "default" if seg["segment_pool_id"] == (0, 0) else "graph"
            pools[key] = pools.get(key, 0) + seg["total_size"]
        print(
            "DRYRUN_MEM "
            f"peak_alloc={st['allocated_bytes.all.peak'] / gib:.2f} "
            f"peak_active={st['active_bytes.all.peak'] / gib:.2f} "
            f"peak_reserved={st['reserved_bytes.all.peak'] / gib:.2f} "
            f"reserved_now={st['reserved_bytes.all.current'] / gib:.2f} "
            f"alloc_now={st['allocated_bytes.all.current'] / gib:.2f} "
            f"device_used={(total - free) / gib:.2f} "
            f"outside_allocator={(total - free - st['reserved_bytes.all.current']) / gib:.2f} "
            + " ".join(f"pool_{k}={v / gib:.2f}" for k, v in sorted(pools.items())),
            flush=True,
        )
        return orig(self)

    monitor.get_peak_stats = get_peak_stats


_log_memory_per_step()


SEQ = 65536
GLOBAL_TOKENS = 33_554_432
NUM_GPUS = 512

# Memory-model region -> remat region globs (relative to a transformer block).
REGION_GLOBS = {
    # Core attention, plus Ulysses CP's all-to-all buffers under CP (MLA).
    "core": ["attention.inner_attention", "attention.inner_attention.cp_*"],
    "proj": ["attention.*.linear"],
    "ffn": ["feed_forward.*.linear"],
    "moe": ["feed_forward.routed_experts.dist_moe"],
}


def _remat(plan: list[dict]) -> ActivationRematConfig:
    """Per-block save / offload from the greedy plan; base = full remat."""
    groups: dict[tuple, list[str]] = {}
    for i, layer in enumerate(plan):
        save, off = [], []
        for region in ("core", "proj", "ffn"):
            if layer[region] != "recompute":
                save += REGION_GLOBS[region]
            if layer[region] == "host":
                off += REGION_GLOBS[region]
        if layer["moe"] == "host" and i > 0:
            off += REGION_GLOBS["moe"]
        if save or off:
            groups.setdefault((tuple(save), tuple(off)), []).append(f"layers.{i}")
    overrides = [
        BlockRematOverride(
            blocks=blocks,
            save_regions=list(save),
            offload_regions=list(off) if off else None,
        )
        for (save, off), blocks in groups.items()
    ]
    return ActivationRematConfig(save_regions=[], block_overrides=overrides)


def _cp_transforms(cp: int) -> list:
    if cp == 1:
        return []
    from torchtitan.config.transform import ContextParallelTransform
    from torchtitan.models.common.attention.cp_kda import ContextParallelInnerKDA
    from torchtitan.models.common.attention.cp_mla import UlyssesMLAAttention
    from torchtitan.models.common.attention.kda import InnerKDA
    from torchtitan.models.common.attention.mla import MLAAttention

    return [
        ContextParallelTransform(
            inner_attention_map={
                InnerKDA: ContextParallelInnerKDA,
                MLAAttention: UlyssesMLAAttention,
            }
        )
    ]


def kimi_k3_64k_dryrun() -> Trainer.Config:
    dist_moe = require_dist_moe()
    from torchtitan.config.transform.dist_moe import DistMoeTransform

    cp = int(os.environ.get("DRYRUN_CP", "1"))
    tp = int(os.environ.get("DRYRUN_TP", "2"))
    policy = os.environ.get("DRYRUN_POLICY", "plan")
    plan_path = HERE / f"plan_cp{cp}_tp{tp}.json" if policy == "plan" else Path(policy)
    plan = json.loads(plan_path.read_text())
    dp = NUM_GPUS // (cp * tp)

    parallelism = ParallelismConfig(
        data_parallel_shard_degree=dp,
        context_parallel_degree=cp,
        tensor_parallel_degree=tp,
        expert_parallel_degree=64,
        # Ulysses moves MLA's CP shard onto heads, so tokens stay contiguous.
        context_parallel_load_balancer=None,
    )
    model = build_model_config(
        "Kimi-K3",
        seq_len=SEQ,
        attn_backend=os.environ.get("DRYRUN_ATTN", "varlen"),
        parallelism=parallelism,
    )
    for _, moe, _, _ in model.traverse(MoE.Config):
        moe.router = derive(moe.router, RoundRobinTokenChoiceTopKRouter.Config)
    model = cast(
        KimiK3Model.Config,
        transform_model_config_(
            model,
            _cp_transforms(cp)
            + [
                DistMoeTransform(
                    expert_precision="mxfp8",
                    block_scaled_config=dist_moe.BlockScaledConfig(fast_math=True),
                )
            ],
        ),
    )
    optimizer = dist_muon_optimizer(
        model, muon_lr=8e-4, adamw_lr=8e-4, parallelism=parallelism
    )
    config = Trainer.Config(
        model=model,
        hf_assets_path=str(
            Path(os.environ.get("TT_ROOT", ".")) / "tests/assets/tokenizer"
        ),
        tokenizer=MultiModalTokenizer.Config(**KIMI_K3_SPECIAL_TOKENS),
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"]),
            max_num_documents=32,
        ),
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(global_vocab_size=decoder_vocab_size(model))
        ),
        optim=Optim.Config(
            optimizer=optimizer,
            lr_scheduler=LRSchedulersContainer.Config(warmup_steps=2),
        ),
        precision=PrecisionConfig(
            dtype="float32", param_dtype="bfloat16", reduce_dtype="float32"
        ),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=SEQ,
            num_tokens_per_train_step=GLOBAL_TOKENS,
            steps=int(os.environ.get("DRYRUN_STEPS", "4")),
            disable_accelerator_graphs=os.environ.get("DRYRUN_GRAPHS", "1") != "1",
        ),
        parallelism=parallelism,
        activation_remat=_remat(plan),
        dist_moe_runtime=DistMoeRuntime.Config(),
        checkpointer=None,
        comm=CommConfig(init_timeout_seconds=1800, train_timeout_seconds=1800),
        metrics=MetricsProcessor.Config(log_freq=1),
    )
    return config

