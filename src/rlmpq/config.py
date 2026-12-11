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
    dtype: str = "float16"  # 2-byte compute/storage dtype ("float16" or "bfloat16")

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

# Qwen2.5-7B: 28 blocks, hidden 3584, MLP 18944, GQA with 4 KV heads x 128 dims (bias on QKV).
# Native bfloat16 (prevents float16 activation overflow on >65,504 spikes; same 2 B/param storage).
# Embeddings and lm_head stay full 16-bit precision and are outside the budget.
QWEN25_7B = ModelSpec(
    hf_id="Qwen/Qwen2.5-7B",
    n_layers=28,
    linears=(
        LinearShape("q_proj", 3584, 3584),
        LinearShape("k_proj", 3584, 512),
        LinearShape("v_proj", 3584, 512),
        LinearShape("o_proj", 3584, 3584),
        LinearShape("gate_proj", 3584, 18944),
        LinearShape("up_proj", 3584, 18944),
        LinearShape("down_proj", 18944, 3584),
    ),
    dtype="bfloat16",
)

MODELS: dict[str, ModelSpec] = {
    "tinyllama": TINYLLAMA,
    "qwen2.5-7b": QWEN25_7B,
}


def get_model_spec(name: str) -> ModelSpec:
    """Resolve a short name ('tinyllama', 'qwen2.5-7b') or Hugging Face model ID."""
    if name in MODELS:
        return MODELS[name]
    for spec in MODELS.values():
        if spec.hf_id == name:
            return spec
    raise ValueError(f"unknown model {name!r}; expected one of {sorted(MODELS)}")


def model_slug(spec: ModelSpec) -> str:
    """Short filesystem-safe identifier for `spec` (e.g. 'tinyllama', 'qwen2.5-7b')."""
    for slug, registered in MODELS.items():
        if registered.hf_id == spec.hf_id:
            return slug
    return spec.hf_id.rsplit("/", 1)[-1].lower()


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
    def uniform(
        cls, budget_frac: float, weight_frac: float = 0.0, act_frac: float = 0.0, model: ModelSpec = TINYLLAMA
    ) -> "QuantConfig":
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
        spec = get_model_spec(d["model"])
        return cls(
            budget_frac=d["budget_frac"],
            allocs=[LayerAlloc(**a) for a in d["allocs"]],
            model=spec,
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
