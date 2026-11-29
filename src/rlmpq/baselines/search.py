"""Static-saliency and random baselines (owner: B). Same budget and evaluator as RL."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from ..config import ACT_FRAC_GRID, WEIGHT_FRAC_GRID, LayerAlloc, QuantConfig
from ..evaluator import EvalResult, Evaluator, SalienceStats
from ..memory import budget_bytes, layer_exception_bytes
from ..rl.env import ACTIONS


def _cost(cfg_model, w: float, a: float) -> float:
    return layer_exception_bytes(cfg_model, LayerAlloc(w, a))


def static_saliency(sal: SalienceStats, budget_frac: float) -> QuantConfig:
    """Greedy: repeatedly raise the layer/path with the highest diminishing-returns value per byte.

    Each step moves one layer one notch up the weight or activation grid.
    DECISION B-3: candidate value uses concave diminishing-returns utility
    ``du = log1p(grid[idx + 1] / 0.005) - log1p(grid[idx] / 0.005)`` so that
    ``val = s * du / dc``, spreading budget across layers instead of saturating
    a single high-salience path. Stops when nothing affordable remains.
    """
    spec = QuantConfig.uniform(budget_frac).model
    remaining = budget_bytes(spec, budget_frac)
    wi = [0] * spec.n_layers
    ai = [0] * spec.n_layers
    while True:
        best, best_val = None, 0.0
        for l in range(spec.n_layers):
            here = _cost(spec, WEIGHT_FRAC_GRID[wi[l]], ACT_FRAC_GRID[ai[l]])
            for path, idx, grid, s in (
                ("w", wi[l], WEIGHT_FRAC_GRID, sal.weight[l]),
                ("a", ai[l], ACT_FRAC_GRID, sal.act[l]),
            ):
                if idx + 1 >= len(grid):
                    continue
                nw = WEIGHT_FRAC_GRID[wi[l] + (path == "w")]
                na = ACT_FRAC_GRID[ai[l] + (path == "a")]
                dc = _cost(spec, nw, na) - here
                if dc > remaining or dc <= 0:
                    continue
                du = math.log1p(grid[idx + 1] / 0.005) - math.log1p(grid[idx] / 0.005)
                val = s * du / dc
                if val > best_val:
                    best, best_val = (l, path, dc), val
        if best is None:
            break
        l, path, dc = best
        if path == "w":
            wi[l] += 1
        else:
            ai[l] += 1
        remaining -= dc
    allocs = [LayerAlloc(WEIGHT_FRAC_GRID[w], ACT_FRAC_GRID[a]) for w, a in zip(wi, ai, strict=True)]
    return QuantConfig(budget_frac, allocs, meta={"method": "static"})


def random_valid(budget_frac: float, rng: np.random.Generator) -> QuantConfig:
    """Visit layers in random order; each picks uniformly among actions it can still afford."""
    spec = QuantConfig.uniform(budget_frac).model
    remaining = budget_bytes(spec, budget_frac)
    costs = np.array([_cost(spec, w, a) for w, a in ACTIONS])
    allocs: list[LayerAlloc] = [LayerAlloc()] * spec.n_layers
    for l in rng.permutation(spec.n_layers):
        ok = np.flatnonzero(costs <= remaining + 1e-6)
        i = int(rng.choice(ok))
        allocs[l] = LayerAlloc(*ACTIONS[i])
        remaining -= costs[i]
    return QuantConfig(budget_frac, allocs, meta={"method": "random"})


def random_search(
    ev: Evaluator,
    budget_frac: float,
    n: int,
    seed: int = 0,
    on_eval: Callable[[QuantConfig, EvalResult], None] | None = None,
    unique: bool = True,
) -> tuple[QuantConfig, EvalResult, list[tuple[QuantConfig, EvalResult]]]:
    """Evaluate n random valid configs on val_subset; return (best_cfg, best_result, all)."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    rng = np.random.default_rng(seed)
    trials: list[tuple[QuantConfig, EvalResult]] = []
    seen: set[str] = set()
    max_attempts = max(n * 20, 1000) if unique else n
    for _ in range(max_attempts):
        if len(trials) >= n:
            break
        cfg = random_valid(budget_frac, rng)
        if unique:
            k = cfg.key()
            if k in seen:
                continue
            seen.add(k)
        res = ev.evaluate(cfg, split="val_subset")
        trials.append((cfg, res))
        if on_eval is not None:
            on_eval(cfg, res)
    best = min(trials, key=lambda t: t[1].ppl)
    return best[0], best[1], trials
