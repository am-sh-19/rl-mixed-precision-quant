"""Uniform 4-bit fake quantization (owner: A, task A2).

Fake quant = quantize then dequantize in FP16, so accuracy is exact and no kernel is needed.
Latency from this path is NOT a deployment number; say so on the poster (C).

Both functions are plain round-to-nearest: no clipping search, no GPTQ, no smoothing or rotation.
Scales and zero-points are computed in fp32; weight scale and zero-point are then rounded to FP16
because memory.py counts them as one FP16 scale and one FP16 zero per group.
"""

import torch


def quantize_weight_per_group(w: torch.Tensor, bits: int = 4, group_size: int = 128) -> torch.Tensor:
    """Asymmetric per-group quantization along in_features. Returns dequantized weight (w.dtype).

    Each group of `group_size` consecutive input channels in one output row gets its own
    scale and zero-point from its min and max, so it takes at most 2**bits distinct values.
    """
    out_features, in_features = w.shape
    if in_features % group_size:
        raise ValueError(f"in_features {in_features} is not a multiple of group_size {group_size}")
    qmax = 2**bits - 1
    wg = w.float().reshape(out_features, in_features // group_size, group_size)
    wmin, wmax = wg.amin(-1, keepdim=True), wg.amax(-1, keepdim=True)
    rng = wmax - wmin
    scale = torch.where(rng > 0, rng / qmax, torch.ones_like(rng))  # constant group: any scale is exact
    scale = scale.half().float()
    zero = (-wmin / scale).half().float()  # real-valued FP16 zero-point: wmin maps to level 0
    q = torch.clamp(torch.round(wg / scale + zero), 0, qmax)
    return ((q - zero) * scale).reshape(out_features, in_features).to(w.dtype)


def quantize_act_per_token(x: torch.Tensor, bits: int = 4) -> torch.Tensor:
    """Symmetric per-token quantization over the last dim. Returns dequantized activations (x.dtype).

    Levels are -2**(bits-1) .. 2**(bits-1)-1 with scale = absmax / (2**(bits-1)-1), so each
    token takes at most 2**bits distinct values. All-zero tokens stay zero.
    """
    qmax = 2 ** (bits - 1) - 1
    xf = x.float()
    scale = (xf.abs().amax(-1, keepdim=True) / qmax).clamp_min(1e-12)
    q = torch.clamp(torch.round(xf / scale), -qmax - 1, qmax)
    return (q * scale).to(x.dtype)
