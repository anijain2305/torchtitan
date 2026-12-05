"""Real-PG Kimi K3 debug model on 4 GPUs: where memory outside PyTorch goes.

Same machinery as the full-scale runs (device meshes, Dist-MoE runtime with
MXFP8 experts, DistMuon, CUDA graphs, PP), at the debug model's size. Logs
device memory outside PyTorch's allocator per step (DRYRUN_MEM lines, from
the 64K dry run's helper).

Environment: PROBE_PP (1), PROBE_EP (4), PROBE_MOE ("dist_moe" | "a2a"),
PROBE_GRAPHS (1), PROBE_STEPS (4), PROBE_SEQ (8192).
"""

import os
from pathlib import Path
from typing import cast

import kimi_k3_64k_dryrun  # noqa: F401  (memory logging + FSDP backport)


def _log_group_creation() -> None:
    """Print each process group this rank creates (size, backend, caller)."""
    import traceback

    import torch.distributed.distributed_c10d as c10d

    orig = c10d._new_group_with_tag

    def wrapped(ranks=None, *args, **kwargs):
        pg = orig(ranks, *args, **kwargs)
        if pg is not None and pg != c10d.GroupMember.NON_GROUP_MEMBER and c10d.get_rank() == 0:
            backend = kwargs.get("backend") or (args[1] if len(args) > 1 else None)
            site = [f"{f.filename.split('/')[-1]}:{f.lineno}:{f.name}" for f in traceback.extract_stack()[:-1]
                    if "torchtitan" in f.filename or "dist_moe" in f.filename][-3:]
            print(f"PGLOG size={len(ranks) if ranks else c10d.get_world_size()} backend={backend} site={site}",
                  flush=True)
        return pg

    c10d._new_group_with_tag = wrapped

    orig_split = c10d.split_group

    def wrapped_split(parent_pg=None, split_ranks=None, *args, **kwargs):
        pg = orig_split(parent_pg, split_ranks, *args, **kwargs)
        if pg is not None and c10d.get_rank() == 0:
            mine = next((r for r in (split_ranks or []) if 0 in r), None)
            site = [f"{f.filename.split('/')[-1]}:{f.lineno}:{f.name}" for f in traceback.extract_stack()[:-1]
                    if "torchtitan" in f.filename or "dist_moe" in f.filename][-3:]
            print(f"PGLOG split size={len(mine) if mine else '?'} site={site}", flush=True)
        return pg

    c10d.split_group = wrapped_split
    import torch.distributed.device_mesh as dm_mod

    dm_mod.split_group = wrapped_split


_log_group_creation()
from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.optim import LRSchedulersContainer, Optim
from torchtitan.components.tokenizer import MultiModalTokenizer
from torchtitan.config import CommConfig, derive, PrecisionConfig, TrainingConfig
from torchtitan.config.parallelism import ParallelismConfig
from torchtitan.config.transform import transform_model_config_
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.models.common.dist_moe import DistMoeRuntime
from torchtitan.models.common.moe import MoE, RoundRobinTokenChoiceTopKRouter
from torchtitan.models.kimi_k3 import build_model_config, KIMI_K3_SPECIAL_TOKENS, KimiK3Model
from torchtitan.observability.metrics import MetricsProcessor
from torchtitan.trainer import Trainer
from torchtitan_recipes.dist_moe import require_dist_moe
from torchtitan_recipes.models.kimi_k3 import dist_muon_optimizer


def kimi_k3_debug_real() -> Trainer.Config:
    pp = int(os.environ.get("PROBE_PP", "1"))
    ep = int(os.environ.get("PROBE_EP", "4"))
    seq = int(os.environ.get("PROBE_SEQ", "8192"))
    use_dm = os.environ.get("PROBE_MOE", "dist_moe") == "dist_moe"
    dp = 4 // pp
    kw = dict(pipeline_parallel_degree=pp, pipeline_parallel_schedule="Interleaved1F1B",
              num_pp_microbatches=2 * pp) if pp > 1 else {}
    parallelism = ParallelismConfig(data_parallel_shard_degree=dp, expert_parallel_degree=ep, **kw)
    model = build_model_config("debugmodel", seq_len=seq, attn_backend="varlen", parallelism=parallelism)
    for _, moe, _, _ in model.traverse(MoE.Config):
        moe.router = derive(moe.router, RoundRobinTokenChoiceTopKRouter.Config)
    if use_dm:
        dist_moe = require_dist_moe()
        from torchtitan.config.transform.dist_moe import DistMoeTransform

        model = cast(KimiK3Model.Config, transform_model_config_(model, [DistMoeTransform(
            expert_precision="mxfp8", block_scaled_config=dist_moe.BlockScaledConfig(fast_math=True))]))
    optimizer = dist_muon_optimizer(model, muon_lr=8e-4, adamw_lr=8e-4, parallelism=parallelism)
    return Trainer.Config(
        model=model,
        hf_assets_path=str(Path(os.environ.get("TT_ROOT", ".")) / "tests/assets/tokenizer"),
        tokenizer=MultiModalTokenizer.Config(**KIMI_K3_SPECIAL_TOKENS),
        dataloader=GrainDataLoader.Config(
            dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"]), max_num_documents=32),
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(global_vocab_size=decoder_vocab_size(model))),
        optim=Optim.Config(optimizer=optimizer, lr_scheduler=LRSchedulersContainer.Config(warmup_steps=2)),
        precision=PrecisionConfig(dtype="float32", param_dtype="bfloat16", reduce_dtype="float32"),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=seq,
            num_tokens_per_train_step=seq * dp * (2 * pp if pp > 1 else 2),
            steps=int(os.environ.get("PROBE_STEPS", "4")),
            disable_accelerator_graphs=os.environ.get("PROBE_GRAPHS", "1") != "1"),
        parallelism=parallelism,
        dist_moe_runtime=DistMoeRuntime.Config() if use_dm else None,
        checkpointer=None,
        comm=CommConfig(init_timeout_seconds=600, train_timeout_seconds=600),
        metrics=MetricsProcessor.Config(log_freq=1),
    )
