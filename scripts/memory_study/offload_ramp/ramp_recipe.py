"""One-GPU Kimi K3 proxy for the 8K activation-offload ramp.

Full Kimi K3 layer shapes (dim 7168, KDA + MLA attention, LatentMoE), cut to
a few layers and to 32 local experts with top-k 16 so that one GPU does the
per-GPU expert work of EP 64 with balanced routing. Gradient accumulation
over many microbatches stands in for the pipeline's microbatches.

Environment knobs (read at config build time):
  RAMP_SEQ       microbatch tokens (4096 or 8192)
  RAMP_TOKENS    tokens per optimizer step (default 131072)
  RAMP_OFFLOAD   1: save and offload attention projections ("attention.*.linear");
                 0: save them on GPU
  RAMP_LAYERS    decoder layers (default 8; MLA at 3 and 7)
  RAMP_STEPS     optimizer steps (default 20)
  RAMP_GRAPHS    1: capture the training step in a CUDA graph, as the climb did
  RAMP_PP        pipeline degree (default 1); with RAMP_PP > 1 launch that many
                 processes and the interleaved schedule runs 2 chunks per rank
"""

import os
from dataclasses import replace
from functools import partial

from torchtitan.components.data.packing import ConcatThenSplitPackingConfig
from torchtitan.components.data.loader import GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.distributed.activation_remat import (
    ActivationRematConfig,
    BlockRematOverride,
)
from torchtitan.models.kimi_k3.flavors import kimi_k3_config, mla_config
from torchtitan_recipes.tests.models.kimi_k3 import kimi_k3_debugmodel


def kimi_k3_offload_ramp():
    seq = int(os.environ.get("RAMP_SEQ", "8192"))
    tokens = int(os.environ.get("RAMP_TOKENS", str(128 * 1024)))
    offload = os.environ.get("RAMP_OFFLOAD", "1") == "1"
    num_layers = int(os.environ.get("RAMP_LAYERS", "8"))
    steps = int(os.environ.get("RAMP_STEPS", "20"))
    graphs = os.environ.get("RAMP_GRAPHS", "0") == "1"
    pp = int(os.environ.get("RAMP_PP", "1"))

    config = kimi_k3_debugmodel(seq_len=seq)
    model = kimi_k3_config(
        max_context_length=seq,
        dim=7168,
        vocab_size=163840,
        num_layers=num_layers,
        full_attention_layers=set(range(3, num_layers, 4)),
        full_attention_config_factory=partial(mla_config, attn_backend="varlen"),
        attn_res_block_size=4,
        num_heads=96,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        kda_head_dim=128,
        conv_kernel_size=4,
        dense_hidden_dim=33792,
        latent_dim=3584,
        expert_hidden_dim=3072,
        num_experts=32,
        top_k=16,
        num_shared_experts=2,
        vision_encoder=None,
        parallelism=config.parallelism,
    )
    config.model = model
    config.loss = ChunkedLossWrapper.Config(
        loss_fn=CrossEntropyLoss.Config(global_vocab_size=163840)
    )
    config.dataloader = GrainDataLoader.Config(
        dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"]),
        max_num_documents=32,
    )
    config.training = replace(
        config.training,
        num_tokens_per_microbatch_per_dp_rank=seq,
        num_tokens_per_train_step=tokens,
        steps=steps,
        disable_accelerator_graphs=not graphs,
    )
    last = f"layers.{num_layers - 1}"
    config.activation_remat = ActivationRematConfig(
        save_regions=["attention.*.linear"],
        offload_regions=["attention.*.linear"] if offload else [],
        block_overrides=(
            [BlockRematOverride(blocks=[last], offload_regions=[])] if offload else []
        ),
    )
    return config
