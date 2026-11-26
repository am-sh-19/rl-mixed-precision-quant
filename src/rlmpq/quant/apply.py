"""Apply a QuantConfig to a fresh FP16 model (owner: A, task A5)."""
from torch import nn

from ..config import QuantConfig
from ..evaluator import SalienceStats


def apply_config(fp16_model: nn.Module, cfg: QuantConfig, channel_scores: dict) -> nn.Module:
    """Return a copy of the model with every decoder-block linear replaced by QuantLinear.

    channel_scores[layer][linear_name] -> per-input-channel salience tensor, from calib/salience.py.
    The top cfg.allocs[layer].weight_frac channels go to the FP16 weight path.
    """
    raise NotImplementedError("A5")
