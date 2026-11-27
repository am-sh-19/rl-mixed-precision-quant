"""Apply a QuantConfig to a fresh FP16 model (owner: A, tasks A2 and A5)."""

from torch import nn

from ..config import TINYLLAMA, QuantConfig
from .qlinear import QuantLinear

# The linears inside one decoder block that are quantized (embeddings and lm_head stay FP16).
BLOCK_LINEARS = frozenset(lin.name for lin in TINYLLAMA.linears)


def apply_uniform_quant(model: nn.Module, w_bits: int = 4, a_bits: int = 4, group_size: int = 128) -> int:
    """Replace every decoder-block linear with a QuantLinear, IN PLACE. Returns how many were replaced.

    Quantizes the weights currently in `model`, so call it on a freshly loaded FP16 model and never
    on one that was already quantized (that would quantize twice). QuantLinear keeps only the
    quantized weight, so this cannot be re-applied with new settings: A5's apply_config needs a
    cached FP16 model to copy per config, or a QuantLinear that keeps the FP16 weight (A3 needs the
    FP16 channels anyway). Do not build A5 on re-calling this function.
    """
    if any(isinstance(m, QuantLinear) for m in model.modules()):
        raise ValueError("model already contains QuantLinear; apply to a freshly loaded FP16 model")
    n = 0
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if name in BLOCK_LINEARS and isinstance(child, nn.Linear):
                setattr(parent, name, QuantLinear(child, w_bits=w_bits, a_bits=a_bits, group_size=group_size))
                n += 1
    return n


def apply_config(fp16_model: nn.Module, cfg: QuantConfig, channel_scores: dict) -> nn.Module:
    """Return a copy of the model with every decoder-block linear replaced by QuantLinear.

    channel_scores[layer][linear_name] -> per-input-channel salience tensor, from calib/salience.py.
    The top cfg.allocs[layer].weight_frac channels go to the FP16 weight path.
    """
    raise NotImplementedError("A5")
