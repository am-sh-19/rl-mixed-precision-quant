"""Memory accounting. The budget is enforced with these numbers, so A and B must agree on them.

Assumptions (DECISION A-2, A to confirm or change before the poster freeze):
- 4-bit weights are packed at 0.5 B/weight plus one FP16 scale and one FP16 zero
  per group of `group_size` weights.
- Weight path: protected input channels are stored as an FP16 sidecar
  (out_features x 2 B per channel) plus an int32 index. The packed 4-bit tensor is
  left dense, which matches a reference implementation with no custom kernel.
- Activation path: top-k outliers per token are stored as FP16 value + int32 index,
  counted at a reference context of REF_TOKENS tokens, batch 1. This is runtime
  memory, converted to bytes so both paths share one budget.
"""

from __future__ import annotations

from .config import ACT_FRAC_GRID, WEIGHT_FRAC_GRID, LayerAlloc, ModelSpec, QuantConfig

FP16_BYTES = 2
INDEX_BYTES = 4
REF_TOKENS = 512


def w4_bytes_per_weight(group_size: int = 128) -> float:
    return 0.5 + (2 * FP16_BYTES) / group_size


def w4a4_weight_bytes(spec: ModelSpec, group_size: int = 128) -> float:
    """Bytes for all quantized linears at uniform W4. The budget denominator."""
    return spec.quantized_params * w4_bytes_per_weight(group_size)


def budget_bytes(spec: ModelSpec, budget_frac: float, group_size: int = 128) -> float:
    return budget_frac * w4a4_weight_bytes(spec, group_size)


def layer_exception_bytes(spec: ModelSpec, alloc: LayerAlloc) -> float:
    total = 0.0
    for lin in spec.linears:
        n_w = round(alloc.weight_frac * lin.in_features)
        total += n_w * (lin.out_features * FP16_BYTES + INDEX_BYTES)
        n_a = round(alloc.act_frac * lin.in_features)
        total += n_a * REF_TOKENS * (FP16_BYTES + INDEX_BYTES)
    return float(total)


def exception_bytes(cfg: QuantConfig) -> float:
    return sum(layer_exception_bytes(cfg.model, a) for a in cfg.allocs)


def is_feasible(cfg: QuantConfig) -> bool:
    return exception_bytes(cfg) <= budget_bytes(cfg.model, cfg.budget_frac, cfg.group_size) + 1e-6


def action_cost_table(spec: ModelSpec) -> dict[tuple[float, float], float]:
    """Cost in bytes of every grid action for one layer. Same for every layer in TinyLlama."""
    return {
        (wf, af): layer_exception_bytes(spec, LayerAlloc(wf, af))
        for wf in WEIGHT_FRAC_GRID
        for af in ACT_FRAC_GRID
    }
