"""W4A4 linear with two FP16 exception paths (owner: A, tasks A3 and A4).

y = Q4(x_inlier) @ Q4(W)^T                          # main 4-bit path
  + x[:, w_idx] @ W_fp16[:, w_idx]^T  (minus its 4-bit share)   # A3: salient weight channels, static
  + x_outlier_fp16 @ deq(W)^T                       # A4: per-token top-k activation outliers, dynamic

Exact composition (do protected channels get excluded from the 4-bit path, or added as a
correction?) is DECISION A-3. Whatever you pick must match memory.py's byte counting.
"""

import torch
from torch import nn


class QuantLinear(nn.Module):
    def __init__(
        self,
        linear: nn.Linear,
        weight_idx: torch.Tensor,
        act_frac: float,
        w_bits: int = 4,
        a_bits: int = 4,
        group_size: int = 128,
    ):
        super().__init__()
        raise NotImplementedError("A3/A4")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
