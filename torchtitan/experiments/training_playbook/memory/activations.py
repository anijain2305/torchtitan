# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Saved-activation inventory (playbook step 2): every tensor one forward +
loss saves for backward, measured on the full-size model without allocating
memory.

1. Build the model under ``FakeTensorMode`` on the accelerator in bf16
   (FSDP's compute dtype), so nothing is allocated.
2. Bind the model's ``local_compile`` regions with the
   ``aot_eager_decomp_partition`` backend: Inductor's decompositions and
   min-cut partitioner decide what a region saves, and the graphs run as aten
   ops on fake tensors (real Inductor kernels cannot launch on fake storage).
3. Apply the recipe's activation remat policy, as ``parallelize()`` does.
4. Run forward + loss under a ``torch_remat`` saved-tensors pack hook, and
   bill each saved storage once, at its full size, to the first module that
   saved it. Parameter storages are excluded.

The result is one microbatch's stash with no parallelism. TP, CP and the
microbatch size scale it by the tokens per GPU; PP multiplies it by the
microbatches in flight (see ``fit.py``).
"""

import inspect
import re
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from unittest import mock

import torch
import torch_remat as remat
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.multiprocessing.reductions import StorageWeakRef

from torchtitan.components.loss import cross_entropy_loss

_LAYER_RE = re.compile(r"^layers\.(\d+)(?:\.|$)")
LOSS = "<loss>"


@dataclass(frozen=True, slots=True)
class SavedStorage:
    """One deduplicated storage saved for backward."""

    nbytes: int
    module: str  # FQN of the innermost module active at the first save
    shape: tuple[int, ...]  # shape of the first saved view
    dtype: torch.dtype


@dataclass(frozen=True, slots=True)
class ActivationInventory:
    """Saved storages of one forward + loss over ``seq_len`` tokens."""

    seq_len: int
    num_layers: int
    saved: tuple[SavedStorage, ...]

    @property
    def total(self) -> int:
        return sum(s.nbytes for s in self.saved)

    def unit_of(self, s: SavedStorage) -> int:
        """-1: before the decoder layers; the layer index; num_layers: after
        them (final norm, LM head) and the loss."""
        m = _LAYER_RE.match(s.module)
        if m:
            return int(m.group(1))
        return -1 if "embed" in s.module else self.num_layers

    def by_unit(self) -> dict[int, int]:
        out: dict[int, int] = defaultdict(int)
        for s in self.saved:
            out[self.unit_of(s)] += s.nbytes
        return dict(out)


class _Recorder:
    def __init__(self, model: torch.nn.Module):
        self.fqn = {id(m): name for name, m in model.named_modules()}
        self.params = {StorageWeakRef(p.untyped_storage()) for p in model.parameters()}
        self.stack: list[str] = []
        self.saved: dict[StorageWeakRef, SavedStorage] = {}
        self.outside = ""  # label for saves outside any module

    def pre_hook(self, module, args):
        self.stack.append(self.fqn.get(id(module), "?"))

    def post_hook(self, module, args, output):
        self.stack.pop()

    def pack(self, t: torch.Tensor) -> torch.Tensor:
        key = StorageWeakRef(t.untyped_storage())
        if key not in self.saved and key not in self.params:
            self.saved[key] = SavedStorage(
                nbytes=t.untyped_storage().nbytes(),
                module=self.stack[-1] if self.stack else self.outside,
                shape=tuple(t.shape),
                dtype=t.dtype,
            )
        return t


@contextmanager
def _fake_compile_regions(model_config):
    """Bind local_compile regions with a backend that runs on fake tensors."""
    real_compile = torch.compile

    def compile_for_fake_tensors(fn=None, **kwargs):
        kwargs["backend"] = "aot_eager_decomp_partition"
        return real_compile(fn, **kwargs) if fn is not None else real_compile(**kwargs)

    # The min-cut partitioner's ban_recompute_materialized_backward (default
    # True) saves e.g. an fp32 upcast feeding a bmm instead of recomputing it
    # from its bf16 input. TorchTitan's memory-bound regions recompute them.
    prev = torch._functorch.config.ban_recompute_materialized_backward
    torch._functorch.config.ban_recompute_materialized_backward = False
    torch._dynamo.reset()
    try:
        with mock.patch.object(torch, "compile", compile_for_fake_tensors):
            model_config.local_compile.apply()
        yield
    finally:
        torch._functorch.config.ban_recompute_materialized_backward = prev


def measure_saved_activations(
    model_config,
    *,
    seq_len: int,
    activation_remat=None,
) -> ActivationInventory:
    """Saved storages of one forward + loss over one packed document of
    ``seq_len`` tokens, at the model's compute dtype (bf16).

    Args:
        model_config: The model config with every transform the recipe
            applies (it decides what each op saves).
        seq_len: Tokens in the microbatch.
        activation_remat: The recipe's ``ActivationRematConfig``, or None for
            no remat.
    """
    device = torch.accelerator.current_accelerator()
    fake_mode = FakeTensorMode(allow_non_fake_inputs=True)
    # TODO: VarlenInnerAttention picks a FlashAttention kernel at build time,
    # which needs flash_attn on Blackwell; under fake tensors no kernel runs.
    no_fa = mock.patch(
        "torchtitan.tools.utils.get_cuda_flash_attention_impl", return_value=None
    )
    with _fake_compile_regions(model_config), no_fa:
        with fake_mode:
            torch.set_default_dtype(torch.bfloat16)
            try:
                with torch.device(device):
                    model = model_config.build()
            finally:
                torch.set_default_dtype(torch.float32)
        if activation_remat is not None:
            activation_remat.apply(
                model, block_container_fqns=model._remat_block_container_fqns()
            )
        # Attention metadata depends on the data (document boundaries): build
        # it from real tensors; the fake mode takes them as constants.
        positions = torch.arange(seq_len, dtype=torch.int32, device=device)
        attention_metadata = model._get_attention_metadata(positions)

        rec = _Recorder(model)
        handles = [
            torch.nn.modules.module.register_module_forward_pre_hook(rec.pre_hook),
            torch.nn.modules.module.register_module_forward_hook(
                rec.post_hook, always_call=True
            ),
        ]
        try:
            with fake_mode:
                vocab = model_config.vocab_size
                tokens = torch.randint(0, vocab, (seq_len,), device=device)
                labels = torch.randint(0, vocab, (seq_len,), device=device)
                kwargs = {}
                if (
                    "aux_loss_denominators"
                    in inspect.signature(type(model).forward).parameters
                ):
                    # The trainer passes the global batch's routing-token
                    # counts (one per depth, MTP included); any positive
                    # value saves the same tensors.
                    depths = 1 + len(getattr(model, "mtp_layers", None) or [])
                    kwargs["aux_loss_denominators"] = torch.full(
                        (depths,), float(seq_len), device=device
                    )
                with remat.saved_tensors_hooks(rec.pack, lambda t: t):
                    logits = model(
                        tokens,
                        positions=positions,
                        attention_metadata=attention_metadata,
                        **kwargs,
                    )
                    rec.outside = LOSS
                    loss = cross_entropy_loss(logits, labels)
                assert loss.requires_grad
        finally:
            for h in handles:
                h.remove()
    return ActivationInventory(
        seq_len=seq_len,
        num_layers=len(model_config.layers),
        saved=tuple(rec.saved.values()),
    )
