"""Apply a QuantConfig to a fresh FP16 model (owner: A, tasks A2 and A5)."""

import copy
from collections.abc import Callable

import torch
from torch import nn

from ..calib.salience import layer_index
from ..config import TINYLLAMA, QuantConfig
from .channels import select_channels, weight_norm_scores
from .qlinear import QuantLinear

# The linears inside one decoder block that are quantized (embeddings and lm_head stay FP16).
BLOCK_LINEARS = frozenset(lin.name for lin in TINYLLAMA.linears)


def copy_sharing_block_linears(model: nn.Module) -> nn.Module:
    """deepcopy of `model` that shares the block linears (88% of TinyLlama's parameters) with the original.

    QuantLinear only reads a linear's weight and bias, and apply_uniform_quant replaces the module in the
    copy's parents, so the shared linears are never mutated and the original stays a clean FP16 model.
    Embeddings, norms and lm_head (untied in TinyLlama) are really copied, about 0.26 GB in FP16; the
    1.9 GB of block weights are not.
    """
    memo = {}
    for _, parent in model.named_modules():
        for name, child in parent.named_children():
            if name in BLOCK_LINEARS and isinstance(child, nn.Linear):
                memo[id(child)] = child
    return copy.deepcopy(model, memo)


def _quantize_blocks(
    model: nn.Module,
    alloc_for: Callable[[str], tuple[float, float]],
    w_bits: int,
    a_bits: int,
    group_size: int,
    scores_fn: Callable[[torch.Tensor, str], torch.Tensor],
) -> int:
    """Replace every decoder-block linear with a QuantLinear, IN PLACE. Returns how many were replaced.

    `alloc_for(key)` gives that linear's (weight_frac, act_frac). Protected weight channels are chosen by
    `scores_fn(weight, key)` with key like "model.layers.3.self_attn.q_proj"."""
    if any(isinstance(m, QuantLinear) for m in model.modules()):
        raise ValueError("model already contains QuantLinear; apply to a freshly loaded FP16 model")
    n = 0
    for parent_name, parent in list(model.named_modules()):
        for name, child in list(parent.named_children()):
            if name in BLOCK_LINEARS and isinstance(child, nn.Linear):
                key = f"{parent_name}.{name}" if parent_name else name
                weight_frac, act_frac = alloc_for(key)
                idx = select_channels(scores_fn(child.weight, key), weight_frac) if weight_frac else None
                quant = QuantLinear(
                    child,
                    weight_idx=idx,
                    act_frac=act_frac,
                    w_bits=w_bits,
                    a_bits=a_bits,
                    group_size=group_size,
                )
                setattr(parent, name, quant)
                n += 1
    return n


def apply_uniform_quant(
    model: nn.Module,
    w_bits: int = 4,
    a_bits: int = 4,
    group_size: int = 128,
    weight_frac: float = 0.0,
    act_frac: float = 0.0,
    scores_fn: Callable[[torch.Tensor, str], torch.Tensor] = weight_norm_scores,
) -> int:
    """`_quantize_blocks` with the same weight_frac (A3) and act_frac (A4) in every layer, IN PLACE.

    Quantizes the weights currently in `model`: call it on a freshly loaded FP16 model, never on one that
    was already quantized (QuantLinear keeps only the quantized weight, so it cannot be re-applied).
    To evaluate many configs use `apply_config`, which builds each from the cached FP16 model."""
    return _quantize_blocks(model, lambda _: (weight_frac, act_frac), w_bits, a_bits, group_size, scores_fn)


def apply_config(
    fp16_model: nn.Module,
    cfg: QuantConfig,
    scores_fn: Callable[[torch.Tensor, str], torch.Tensor] = weight_norm_scores,
) -> nn.Module:
    """A quantized copy of `fp16_model` for `cfg`: block `l` gets `cfg.allocs[l]` (weight and act fractions).

    `fp16_model` is never modified (copy_sharing_block_linears), so one cached model serves every config.
    `scores_fn` picks each linear's protected weight channels, e.g. `table_scores(load_channel_scores())`
    for the A6 AWQ-style scores. w_bits, a_bits and group_size come from `cfg`."""
    n_blocks = len(
        {layer_index(k) for k, m in fp16_model.named_modules() if isinstance(m, nn.Linear) and "layers." in k}
    )
    if n_blocks != len(cfg.allocs):
        raise ValueError(f"model has {n_blocks} decoder blocks but cfg has {len(cfg.allocs)} allocs")
    model = copy_sharing_block_linears(fp16_model)
    allocs = cfg.allocs
    _quantize_blocks(
        model,
        lambda key: (allocs[layer_index(key)].weight_frac, allocs[layer_index(key)].act_frac),
        cfg.w_bits,
        cfg.a_bits,
        cfg.group_size,
        scores_fn,
    )
    return model
