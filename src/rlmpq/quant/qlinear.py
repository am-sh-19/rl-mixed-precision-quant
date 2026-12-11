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

DECISION A-4 (activation path): per token, the act_frac * in_features channels with the largest |x| keep
exact FP16 values and are left out of that token's quantization scale; they multiply the same dequantized
4-bit weights. Runtime memory is the FP16 values plus int32 indices per token, which memory.py counts at
REF_TOKENS tokens, per linear (q/k/v and gate/up share an input; the per-linear count over-charges them,
a known conservative choice).
"""

import torch
from torch import nn
from torch.nn import functional as F

from .bits import FULL_PRECISION_BITS
from .fake_quant import MODES, quantize_act_per_token, quantize_weight_per_group, split_outliers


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
        device: torch.device | str | None = None,
    ):
        super().__init__()
        self.a_bits = a_bits
        self.in_features = linear.in_features
        self.set_activation_path(act_frac)
        target_dev = linear.weight.device if device is None else torch.device(device)
        idx = torch.empty(0, dtype=torch.long) if weight_idx is None else torch.as_tensor(weight_idx).long()
        idx = idx.to(target_dev)
        if len(idx) and w_bits >= FULL_PRECISION_BITS:
            raise ValueError(
                "protected channels need quantized weights (w_bits < 16): nothing to protect otherwise"
            )
        with torch.no_grad():
            src_weight = linear.weight.detach()
            if src_weight.device != target_dev:
                src_weight = src_weight.to(target_dev)
            if w_bits < FULL_PRECISION_BITS:
                weight = quantize_weight_per_group(src_weight, w_bits, group_size, protect=idx)
            else:
                weight = src_weight.clone()  # own the buffer; the quantizer already returns a new tensor
            self.register_buffer("weight", weight)
            # the allocated sidecar, counted by exception_bytes(); the forward uses the dense weight above
            sidecar_dtype = torch.bfloat16 if src_weight.dtype == torch.bfloat16 else torch.float16
            self.register_buffer("weight_idx", idx.to(torch.int32))
            self.register_buffer("weight_sidecar", src_weight[:, idx].to(sidecar_dtype))
            bias = linear.bias.detach().to(target_dev).clone() if linear.bias is not None else None
            self.register_buffer("bias", bias)

    def set_activation_path(
        self,
        act_frac: float,
        select: str = "topk",
        seed: int = 0,
        mode: str = "exact",
        channels: torch.Tensor | None = None,
    ) -> None:
        """Choose how many channels per token stay in exact precision (decision A-4).

        k = round(act_frac * in_features), the rounding memory.py uses. Resets the random control's
        generator, so repeated evaluations of the same setting see the same random picks. `select` and
        `mode` pick the method or one of its controls (fake_quant.outlier_index, fake_quant.MODES);
        select "static" needs `channels`, k indices fixed for every token."""
        if select not in ("topk", "random", "static") or mode not in MODES:
            raise ValueError(f"unknown outlier selection {select!r} or mode {mode!r}")
        if act_frac and self.a_bits >= FULL_PRECISION_BITS:
            raise ValueError("outlier channels need quantized activations (a_bits < 16)")
        self.act_k = round(act_frac * self.in_features)
        if select == "static" and (channels is None or len(channels) != self.act_k):
            raise ValueError(f"static selection needs exactly {self.act_k} channels")
        self.act_select, self.act_mode, self.act_seed, self._generator = select, mode, seed, None
        self.act_channels = None if channels is None else torch.as_tensor(channels).long()

    def activation_exception_bytes(self, tokens: int) -> int:
        """Bytes the activation path stores for `tokens` tokens: FP16 values + int32 indices per token.

        Counted from the tensors it builds on a random probe, so it checks memory.py's formula
        (k * tokens * (2 + 4) per linear). A static channel set stores the indices once, not per token."""
        if self.act_k == 0:
            return 0
        probe = torch.randn(1, tokens, self.in_features, device=self.weight.device, dtype=self.weight.dtype)
        values, idx = split_outliers(probe, self.act_k, "topk")
        if self.act_select == "static":
            return values.numel() * values.element_size() + self.act_k * 4
        return sum(t.numel() * t.element_size() for t in (values, idx))

    def exception_bytes(self) -> int:
        """Bytes of the FP16 exception storage actually allocated (sidecar + indices).

        Must match memory.layer_exception_bytes for the weight path: AGENTS.md sanity check.
        """
        return sum(t.numel() * t.element_size() for t in (self.weight_sidecar, self.weight_idx))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.a_bits < FULL_PRECISION_BITS:
            if self.act_k and self.act_select == "random":
                if self._generator is None or self._generator.device != x.device:
                    self._generator = torch.Generator(device=x.device).manual_seed(self.act_seed)
            x = quantize_act_per_token(
                x, self.a_bits, self.act_k, self.act_select, self._generator, self.act_channels, self.act_mode
            )
        return F.linear(x, self.weight, self.bias)
