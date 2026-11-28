"""Apply a QuantConfig to a fresh FP16 model (owner: A, tasks A2 and A5)."""

import copy
from collections.abc import Callable

import torch
from torch import nn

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


def apply_uniform_quant(
    model: nn.Module,
    w_bits: int = 4,
    a_bits: int = 4,
    group_size: int = 128,
    weight_frac: float = 0.0,
    act_frac: float = 0.0,
    scores_fn: Callable[[torch.Tensor, str], torch.Tensor] = weight_norm_scores,
) -> int:
    """Replace every decoder-block linear with a QuantLinear, IN PLACE. Returns how many were replaced.

    `weight_frac` > 0 protects that fraction of each linear's input channels (A3), chosen by
    `scores_fn(weight, key)` with key like "model.layers.3.self_attn.q_proj"; the same fraction in
    every layer. `act_frac` > 0 keeps that fraction of each token's input channels in FP16 (A4), also the
    same in every layer. A5's apply_config will set both per layer.

    Quantizes the weights currently in `model`, so call it on a freshly loaded FP16 model and never
    on one that was already quantized (that would quantize twice). QuantLinear keeps only the
    quantized weight, so this cannot be re-applied with new settings: A5's apply_config needs a
    cached FP16 model to copy per config, or a QuantLinear that keeps the FP16 weight (A3 needs the
    FP16 channels anyway). Do not build A5 on re-calling this function.
    """
    if any(isinstance(m, QuantLinear) for m in model.modules()):
        raise ValueError("model already contains QuantLinear; apply to a freshly loaded FP16 model")
    n = 0
    for parent_name, parent in list(model.named_modules()):
        for name, child in list(parent.named_children()):
            if name in BLOCK_LINEARS and isinstance(child, nn.Linear):
                key = f"{parent_name}.{name}" if parent_name else name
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


def apply_config(fp16_model: nn.Module, cfg: QuantConfig, channel_scores: dict) -> nn.Module:
    """Return a copy of the model with every decoder-block linear replaced by QuantLinear.

    channel_scores[layer][linear_name] -> per-input-channel salience tensor, from calib/salience.py.
    The top cfg.allocs[layer].weight_frac channels go to the FP16 weight path.
    """
    raise NotImplementedError("A5")
