"""W4A4 linear with two FP16 exception paths (owner: A, tasks A2, A3 and A4; A3/A4 pending).

y = Q4(x) @ W_eff^T                                 # main 4-bit path, A3 folded into W_eff
  + x_outlier_fp16 @ deq(W)^T                       # A4: per-token top-k activation outliers, dynamic

DECISION A-3 (weight path): protected input channels keep their exact FP16 weight columns and are
left out of every quantization group's min/max (so outliers do not stretch the others' scale).
W_eff is the dense dequantized weight with those columns replaced by the FP16 originals. Their
input activations stay 4-bit like every other channel's, so the only memory is the FP16 sidecar
(out_features x 2 B per channel) plus an int32 index, exactly what memory.py counts; the dense
4-bit tensor is unchanged. With no protected channels and act_frac 0 this is exactly uniform W4A4,
the sanity check in AGENTS.md.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .bits import FULL_PRECISION_BITS
from .fake_quant import quantize_act_per_token, quantize_weight_per_group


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
        if act_frac:
            raise NotImplementedError("A4: FP16 activation-outlier path")
        self.a_bits = a_bits
        idx = torch.empty(0, dtype=torch.long) if weight_idx is None else torch.as_tensor(weight_idx).long()
        idx = idx.to(linear.weight.device)
        if len(idx) and w_bits >= FULL_PRECISION_BITS:
            raise ValueError(
                "protected channels need quantized weights (w_bits < 16): nothing to protect otherwise"
            )
        with torch.no_grad():
            weight = linear.weight.detach()
            if w_bits < FULL_PRECISION_BITS:
                weight = quantize_weight_per_group(weight, w_bits, group_size, protect=idx)
            else:
                weight = weight.clone()  # own the buffer; the quantizer already returns a new tensor
            self.register_buffer("weight", weight)
            # the allocated sidecar, counted by exception_bytes(); the forward uses the dense weight above
            self.register_buffer("weight_idx", idx.to(torch.int32))
            self.register_buffer("weight_sidecar", linear.weight.detach()[:, idx].half())
            bias = linear.bias.detach().clone() if linear.bias is not None else None
            self.register_buffer("bias", bias)

    def exception_bytes(self) -> int:
        """Bytes of the FP16 exception storage actually allocated (sidecar + indices).

        Must match memory.layer_exception_bytes for the weight path: AGENTS.md sanity check.
        """
        return sum(t.numel() * t.element_size() for t in (self.weight_sidecar, self.weight_idx))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.a_bits < FULL_PRECISION_BITS:
            x = quantize_act_per_token(x, self.a_bits)
        return F.linear(x, self.weight, self.bias)
