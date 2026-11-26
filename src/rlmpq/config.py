"""Shared contract between workstreams. Change only by PR with all three reviewing.

Everything the quantizer (A), the search (B) and the evaluation/poster (C)
pass between each other is defined here: the model shape, the per-layer
allocation, the action grid and the budgets.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

# --- Action grid (B owns tuning; A must support every value) ----------------
# Fraction of each linear layer's INPUT channels kept in FP16 (weight path).
WEIGHT_FRAC_GRID: tuple[float, ...] = (0.0, 0.005, 0.01, 0.02, 0.04)
# Fraction of each token's input activations routed through FP16 (top-k outliers).
ACT_FRAC_GRID: tuple[float, ...] = (0.0, 0.005, 0.01, 0.02, 0.04)

# FP16 exception budgets, as a fraction of the W4A4 weight memory (proposal sec. 3).
BUDGETS: tuple[float, ...] = (0.05, 0.10)


@dataclass(frozen=True)
class LinearShape:
    name: str
    in_features: int
    out_features: int

    @property
    def params(self) -> int:
        return self.in_features * self.out_features


@dataclass(frozen=True)
class ModelSpec:
    hf_id: str
    n_layers: int
    linears: tuple[LinearShape, ...]  # the quantized linears inside ONE decoder block

    @property
    def params_per_layer(self) -> int:
        return sum(l.params for l in self.linears)

    @property
    def quantized_params(self) -> int:
        return self.n_layers * self.params_per_layer


# TinyLlama 1.1B: 22 blocks, hidden 2048, MLP 5632, GQA with 4 KV heads x 64 dims.
# Embeddings and lm_head stay FP16 and are outside the budget.
# DECISION A-1 (A to confirm): base checkpoint, not the chat model.
TINYLLAMA = ModelSpec(
    hf_id="TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T",
    n_layers=22,
    linears=(
        LinearShape("q_proj", 2048, 2048),
        LinearShape("k_proj", 2048, 256),
        LinearShape("v_proj", 2048, 256),
        LinearShape("o_proj", 2048, 2048),
        LinearShape("gate_proj", 2048, 5632),
        LinearShape("up_proj", 2048, 5632),
        LinearShape("down_proj", 5632, 2048),
    ),
)


@dataclass(frozen=True)
class LayerAlloc:
    """One decoder block's allocation. Applied uniformly to all its linears.

    DECISION B-1: one action per block (22 decisions per episode), not per linear.
    """

    weight_frac: float = 0.0
    act_frac: float = 0.0


@dataclass
class QuantConfig:
    budget_frac: float
    allocs: list[LayerAlloc]
    model: ModelSpec = TINYLLAMA
    w_bits: int = 4
    a_bits: int = 4
    group_size: int = 128
    meta: dict = field(default_factory=dict)  # method, seed, etc. Not part of the key.

    def __post_init__(self) -> None:
        if len(self.allocs) != self.model.n_layers:
            raise ValueError(f"need {self.model.n_layers} allocs, got {len(self.allocs)}")

    @classmethod
    def uniform(cls, budget_frac: float, weight_frac: float = 0.0, act_frac: float = 0.0,
                model: ModelSpec = TINYLLAMA) -> "QuantConfig":
        return cls(budget_frac, [LayerAlloc(weight_frac, act_frac)] * model.n_layers, model)

    def to_dict(self) -> dict:
        return {
            "model": self.model.hf_id,
            "budget_frac": self.budget_frac,
            "w_bits": self.w_bits,
            "a_bits": self.a_bits,
            "group_size": self.group_size,
            "allocs": [asdict(a) for a in self.allocs],
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "QuantConfig":
        if d["model"] != TINYLLAMA.hf_id:
            raise ValueError(f"unknown model {d['model']}")
        return cls(
            budget_frac=d["budget_frac"],
            allocs=[LayerAlloc(**a) for a in d["allocs"]],
            w_bits=d.get("w_bits", 4),
            a_bits=d.get("a_bits", 4),
            group_size=d.get("group_size", 128),
            meta=d.get("meta", {}),
        )

    def key(self) -> str:
        """Stable hash of everything that changes the quantized model (cache key)."""
        d = self.to_dict()
        d.pop("meta")
        d.pop("budget_frac")
        return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]
