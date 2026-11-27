"""W4A4 linear with two FP16 exception paths (owner: A, tasks A2, A3 and A4; A3/A4 pending).

y = Q4(x_inlier) @ Q4(W)^T                          # main 4-bit path
  + x[:, w_idx] @ W_fp16[:, w_idx]^T  (minus its 4-bit share)   # A3: salient weight channels, static
  + x_outlier_fp16 @ deq(W)^T                       # A4: per-token top-k activation outliers, dynamic

With no exception channels (weight_idx empty, act_frac 0) this is exactly uniform W4A4, the
sanity check in AGENTS.md. Exact composition of the exception paths (do protected channels get
excluded from the 4-bit path, or added as a correction?) is DECISION A-3. Whatever you pick
must match memory.py's byte counting.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .fake_quant import quantize_act_per_token, quantize_weight_per_group

FULL_PRECISION_BITS = 16  # w_bits / a_bits of 16 leaves that side unquantized (W4A16 / W16A4 diagnostics)


class QuantLinear(nn.Module):
    """Fake-quantized replacement for an nn.Linear. The weight is quantized once, at construction.

    Bits below 16 quantize that side; 16 leaves it untouched (so w_bits=a_bits=16 is the identity).
    """

    def __init__(
        self,
        linear: nn.Linear,
        weight_idx: torch.Tensor | None = None,
        act_frac: float = 0.0,
        w_bits: int = 4,
        a_bits: int = 4,
        group_size: int = 128,
    ):
        super().__init__()
        if weight_idx is not None and len(weight_idx):
            raise NotImplementedError("A3: FP16 salient weight-channel path")
        if act_frac:
            raise NotImplementedError("A4: FP16 activation-outlier path")
        self.a_bits = a_bits
        with torch.no_grad():
            weight = linear.weight.detach()
            if w_bits < FULL_PRECISION_BITS:
                weight = quantize_weight_per_group(weight, w_bits, group_size)
            else:
                weight = weight.clone()  # own the buffer; the quantizer already returns a new tensor
            self.register_buffer("weight", weight)
            bias = linear.bias.detach().clone() if linear.bias is not None else None
            self.register_buffer("bias", bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.a_bits < FULL_PRECISION_BITS:
            x = quantize_act_per_token(x, self.a_bits)
        return F.linear(x, self.weight, self.bias)
