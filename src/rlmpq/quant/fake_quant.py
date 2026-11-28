"""Uniform 4-bit fake quantization (owner: A, task A2).

Fake quant = quantize then dequantize in FP16, so accuracy is exact and no kernel is needed.
Latency from this path is NOT a deployment number; say so on the poster (C).

Both functions are plain round-to-nearest: no clipping search, no GPTQ, no smoothing or rotation.
Scales and zero-points are computed in fp32; weight scale and zero-point are then rounded to FP16
because memory.py counts them as one FP16 scale and one FP16 zero per group.
"""

import torch

FP16_MAX = 65504.0


def quantize_weight_per_group(
    w: torch.Tensor, bits: int = 4, group_size: int = 128, protect: torch.Tensor | None = None
) -> torch.Tensor:
    """Asymmetric per-group quantization along in_features. Returns dequantized weight (w.dtype).

    Each group of `group_size` consecutive input channels in one output row gets its own
    scale and zero-point from its min and max, so it takes at most 2**bits distinct values.

    `protect` (decision A-3): indices of input channels that keep their exact FP16 weights. They are
    left out of every group's min/max, so outliers no longer stretch the scale of the others, and
    the returned weight holds the original values in those columns. The tensor stays dense, which is
    what memory.py's accounting assumes (dense 4-bit tensor plus an FP16 sidecar).
    """
    out_features, in_features = w.shape
    if in_features % group_size:
        raise ValueError(f"in_features {in_features} is not a multiple of group_size {group_size}")
    qmax = 2**bits - 1
    wg = w.reshape(out_features, in_features // group_size, group_size)
    if protect is not None and len(protect) == 0:
        protect = None
    if protect is None:
        wmin, wmax = wg.amin(-1, keepdim=True).float(), wg.amax(-1, keepdim=True).float()
    else:
        protect = protect.long()
        drop = torch.zeros(in_features, dtype=torch.bool, device=w.device)
        drop[protect] = True
        drop = drop.reshape(1, -1, group_size)
        wmin = wg.masked_fill(drop, float("inf")).amin(-1, keepdim=True).float()
        wmax = wg.masked_fill(drop, float("-inf")).amax(-1, keepdim=True).float()
        empty = drop.all(-1, keepdim=True)  # every channel of the group is protected: nothing to scale
        wmin, wmax = wmin.masked_fill(empty, 0.0), wmax.masked_fill(empty, 0.0)
    rng = wmax - wmin
    scale = torch.where(rng > 0, rng / qmax, torch.ones_like(rng))  # constant group: any scale is exact
    scale = scale.half().float()
    # Real-valued FP16 zero-point: wmin maps to level 0. The clamp keeps it finite for a group far from
    # zero with a tiny range (it saturates, so that group quantizes poorly but never becomes inf);
    # it never binds for zero-centred weights, so results are unchanged there.
    zero = (-wmin / scale).clamp(-FP16_MAX, FP16_MAX).half().float()
    q = wg / scale  # promotes to fp32: the only full-size temporary, then updated in place
    q.add_(zero).round_().clamp_(0, qmax).sub_(zero).mul_(scale)
    out = q.reshape(out_features, in_features).to(w.dtype)
    if protect is not None:
        out[:, protect] = w[:, protect]
    return out


def _quantize_symmetric(x: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = 2 ** (bits - 1) - 1
    scale = (x.abs().amax(-1, keepdim=True).float() / qmax).clamp_min(1e-12)
    q = torch.round(x / scale)  # promotes to fp32: the only full-size temporary
    return q.clamp_(-qmax - 1, qmax).mul_(scale).to(x.dtype)


def split_outliers(
    x: torch.Tensor, k: int, select: str = "topk", generator: torch.Generator | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per token, the `k` channels kept in exact precision: (values in x.dtype, indices int32), [..., k].

    This is the runtime representation that memory.py charges for: FP16 value + int32 index per kept
    channel per token. select "topk" keeps the k largest |x| (the method); "random" keeps k random
    channels per token (a control, seeded through `generator`)."""
    k = min(k, x.shape[-1])
    if select == "topk":
        idx = x.abs().topk(k, dim=-1).indices
    elif select == "random":
        idx = torch.rand(x.shape, generator=generator, device=x.device).topk(k, dim=-1).indices
    else:
        raise ValueError(f"unknown outlier selection {select!r}")
    return x.gather(-1, idx), idx.to(torch.int32)


def quantize_act_per_token(
    x: torch.Tensor,
    bits: int = 4,
    k: int = 0,
    select: str = "topk",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Symmetric per-token quantization over the last dim. Returns dequantized activations (x.dtype).

    Levels are -2**(bits-1) .. 2**(bits-1)-1 with scale = absmax / (2**(bits-1)-1), so each
    token takes at most 2**bits distinct values. All-zero tokens stay zero.

    `k` > 0 (decision A-4, the activation-outlier path): per token, k channels stay in exact precision
    (see split_outliers) and the rest are quantized with a scale computed WITHOUT them, so a large
    outlier no longer stretches the step of the other channels. Multiplying the result by W is
    Q4(x_inlier) @ W^T + x_outlier @ W^T, the outlier part using the same dequantized weights.
    k = 0 is exactly the plain per-token quantizer.
    """
    if k <= 0:
        return _quantize_symmetric(x, bits)
    values, idx = split_outliers(x, k, select, generator)
    index = idx.long()
    return _quantize_symmetric(x.scatter(-1, index, 0), bits).scatter(-1, index, values)
