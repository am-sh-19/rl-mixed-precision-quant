"""Uniform 4-bit fake quantization (owner: A, task A2).

Fake quant = quantize then dequantize in FP16, so accuracy is exact and no kernel is needed.
Latency from this path is NOT a deployment number; say so on the poster (C).

Both functions are plain round-to-nearest: no clipping search, no GPTQ, no smoothing or rotation.
Scales and zero-points are computed in fp32; weight scale and zero-point are then rounded to FP16
because memory.py counts them as one FP16 scale and one FP16 zero per group.
"""

import torch

FP16_MAX = 65504.0


def quantize_weight_per_group(w: torch.Tensor, bits: int = 4, group_size: int = 128) -> torch.Tensor:
    """Asymmetric per-group quantization along in_features. Returns dequantized weight (w.dtype).

    Each group of `group_size` consecutive input channels in one output row gets its own
    scale and zero-point from its min and max, so it takes at most 2**bits distinct values.
    """
    out_features, in_features = w.shape
    if in_features % group_size:
        raise ValueError(f"in_features {in_features} is not a multiple of group_size {group_size}")
    qmax = 2**bits - 1
    wg = w.reshape(out_features, in_features // group_size, group_size)
    wmin, wmax = wg.amin(-1, keepdim=True).float(), wg.amax(-1, keepdim=True).float()
    rng = wmax - wmin
    scale = torch.where(rng > 0, rng / qmax, torch.ones_like(rng))  # constant group: any scale is exact
    scale = scale.half().float()
    # Real-valued FP16 zero-point: wmin maps to level 0. The clamp keeps it finite for a group far from
    # zero with a tiny range (it saturates, so that group quantizes poorly but never becomes inf);
    # it never binds for zero-centred weights, so results are unchanged there.
    zero = (-wmin / scale).clamp(-FP16_MAX, FP16_MAX).half().float()
    q = wg / scale  # promotes to fp32: the only full-size temporary, then updated in place
    q.add_(zero).round_().clamp_(0, qmax).sub_(zero).mul_(scale)
    return q.reshape(out_features, in_features).to(w.dtype)


def quantize_act_per_token(x: torch.Tensor, bits: int = 4) -> torch.Tensor:
    """Symmetric per-token quantization over the last dim. Returns dequantized activations (x.dtype).

    Levels are -2**(bits-1) .. 2**(bits-1)-1 with scale = absmax / (2**(bits-1)-1), so each
    token takes at most 2**bits distinct values. All-zero tokens stay zero.
    """
    qmax = 2 ** (bits - 1) - 1
    scale = (x.abs().amax(-1, keepdim=True).float() / qmax).clamp_min(1e-12)
    q = torch.round(x / scale)  # promotes to fp32: the only full-size temporary
    return q.clamp_(-qmax - 1, qmax).mul_(scale).to(x.dtype)
