"""The seam between workstreams. B and C code against `Evaluator`; A delivers `TorchEvaluator`.

`StubEvaluator` returns SYNTHETIC numbers so the search and plotting code can be
built and tested before the real quantizer exists. Every result it produces is
tagged evaluator="stub", and scripts/make_figures.py refuses to plot those
without --allow-stub. Stub numbers must never appear on the poster.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import TINYLLAMA, ModelSpec, QuantConfig
from .memory import exception_bytes

SPLITS = ("val_subset", "val", "test")  # val_subset = RL reward; test = held out, final only


@dataclass
class SalienceStats:
    """Per-layer calibration statistics (A produces from 128 x 512-token C4 sequences).

    weight[l]: salience of layer l's weight channels, normalized so the mean over layers is 1.
    act[l]:    activation-outlier severity of layer l, same normalization.
    Feeds the RL state (B) and the static-saliency baseline (B).
    """

    weight: list[float]
    act: list[float]
    source: str = "unknown"

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "SalienceStats":
        return cls(**json.loads(Path(path).read_text()))


@dataclass
class EvalResult:
    ppl: float
    exception_bytes: float
    latency_ms: float | None = None  # fixed-prompt latency, C's harness
    peak_mem_bytes: int | None = None
    extra: dict = field(default_factory=dict)


class Evaluator(Protocol):
    name: str

    def salience(self) -> SalienceStats: ...

    def evaluate(self, cfg: QuantConfig, split: str = "val_subset") -> EvalResult: ...


class StubEvaluator:
    """Deterministic fake. Diminishing returns per layer, edge layers more sensitive."""

    name = "stub"

    def __init__(
        self,
        seed: int = 0,
        spec: ModelSpec = TINYLLAMA,
        fp16_ppl: float = 8.0,
        w4a4_ppl: float = 30.0,
        noise: float = 0.02,
    ):
        self.spec = spec
        self.fp16_ppl, self.w4a4_ppl, self.noise = fp16_ppl, w4a4_ppl, noise
        rng = np.random.default_rng(seed)
        n = spec.n_layers
        edge = 1.0 + 1.5 * np.exp(-np.minimum(np.arange(n), n - 1 - np.arange(n)) / 2.0)
        self._w_sens = edge * rng.lognormal(0, 0.5, n)
        self._a_sens = edge * rng.lognormal(0, 0.7, n)
        self.calls = 0

    def salience(self) -> SalienceStats:
        return SalienceStats(
            weight=list(self._w_sens / self._w_sens.mean()),
            act=list(self._a_sens / self._a_sens.mean()),
            source="stub",
        )

    def evaluate(self, cfg: QuantConfig, split: str = "val_subset") -> EvalResult:
        if split not in SPLITS:
            raise ValueError(split)
        self.calls += 1
        damage, total = 0.0, 0.0
        for alloc, ws, as_ in zip(cfg.allocs, self._w_sens, self._a_sens, strict=True):
            w_left = 1 - 0.6 * (1 - math.exp(-alloc.weight_frac / 0.01))
            a_left = 1 - 0.6 * (1 - math.exp(-alloc.act_frac / 0.01))
            damage += ws * w_left + as_ * a_left
            total += ws + as_
        ppl = self.fp16_ppl + (self.w4a4_ppl - self.fp16_ppl) * damage / total
        rng = np.random.default_rng(int(cfg.key(), 16) % 2**32 + SPLITS.index(split))
        ppl *= 1 + self.noise * rng.standard_normal()
        act_load = sum(a.act_frac for a in cfg.allocs) / len(cfg.allocs)
        return EvalResult(
            ppl=float(ppl),
            exception_bytes=exception_bytes(cfg),
            latency_ms=float(40.0 * (1 + 3.0 * act_load)),
            extra={"split": split},
        )


class TorchEvaluator:
    """Real evaluator. Owner: A (task A5). Loads TinyLlama once, applies cfg, runs ppl.

    Must cache the FP16 model and calibration stats, and re-quantize from the FP16
    weights for every cfg (never quantize an already-quantized model).
    """

    name = "torch"

    def __init__(self, device: str = "cuda", salience_path: str | None = None):
        raise NotImplementedError("A5: wire quant.apply_config + eval.perplexity here")

    def salience(self) -> SalienceStats:
        raise NotImplementedError

    def evaluate(self, cfg: QuantConfig, split: str = "val_subset") -> EvalResult:
        raise NotImplementedError


def get_evaluator(name: str, **kw) -> Evaluator:
    return {"stub": StubEvaluator, "torch": TorchEvaluator}[name](**kw)
