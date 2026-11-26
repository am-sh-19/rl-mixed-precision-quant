"""Uniform 4-bit fake quantization (owner: A, task A2).

Fake quant = quantize then dequantize in FP16, so accuracy is exact and no kernel is needed.
Latency from this path is NOT a deployment number; say so on the poster (C).
"""

import torch


def quantize_weight_per_group(w: torch.Tensor, bits: int = 4, group_size: int = 128) -> torch.Tensor:
    """Asymmetric per-group quantization along in_features. Returns dequantized FP16 weight."""
    raise NotImplementedError("A2")


def quantize_act_per_token(x: torch.Tensor, bits: int = 4) -> torch.Tensor:
    """Symmetric per-token quantization of activations. Returns dequantized FP16 activations."""
    raise NotImplementedError("A2")
