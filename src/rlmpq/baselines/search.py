"""Static-saliency and random baselines (owner: B). Same budget and evaluator as RL."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from ..config import ACT_FRAC_GRID, TINYLLAMA, WEIGHT_FRAC_GRID, LayerAlloc, ModelSpec, QuantConfig
from ..evaluator import EvalResult, Evaluator, SalienceStats
from ..memory import budget_bytes, is_feasible, layer_exception_bytes
from ..rl.env import ACTIONS, AllocationEnv


def _cost(cfg_model, w: float, a: float) -> float:
    return layer_exception_bytes(cfg_model, LayerAlloc(w, a))


def static_saliency(sal: SalienceStats, budget_frac: float, spec: ModelSpec = TINYLLAMA) -> QuantConfig:
    """Greedy: repeatedly raise the layer/path with the highest diminishing-returns value per byte.

    Each step moves one layer one notch up the weight or activation grid.
    DECISION B-3: candidate value uses concave diminishing-returns utility
    ``du = log1p(grid[idx + 1] / 0.005) - log1p(grid[idx] / 0.005)`` so that
    ``val = s * du / dc``, spreading budget across layers instead of saturating
    a single high-salience path. Stops when nothing affordable remains.
    """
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
    return QuantConfig(budget_frac, allocs, model=spec, meta={"method": "static"})


def random_valid(
    budget_frac: float, rng: np.random.Generator, min_act_frac: float = 0.0, spec: ModelSpec = TINYLLAMA
) -> QuantConfig:
    """Visit layers in random order; each picks uniformly among actions it can still afford."""
    if min_act_frac not in ACT_FRAC_GRID:
        raise ValueError(f"min_act_frac must be in {ACT_FRAC_GRID}, got {min_act_frac!r}")
    remaining = budget_bytes(spec, budget_frac)
    reserve_unit = _cost(spec, 0.0, min_act_frac) if min_act_frac > 0.0 else 0.0
    if reserve_unit * spec.n_layers > remaining + 1e-6:
        raise ValueError("budget too small to reserve min_act_frac across all layers")
    costs = np.array([_cost(spec, w, a) for w, a in ACTIONS])
    allowed = np.array([a >= min_act_frac for _, a in ACTIONS], dtype=bool)
    allocs: list[LayerAlloc] = [LayerAlloc()] * spec.n_layers
    for step_idx, l in enumerate(rng.permutation(spec.n_layers)):
        avail = remaining - (spec.n_layers - 1 - step_idx) * reserve_unit
        ok = np.flatnonzero(allowed & (costs <= avail + 1e-6))
        i = int(rng.choice(ok))
        allocs[l] = LayerAlloc(*ACTIONS[i])
        remaining -= costs[i]
    meta: dict = {"method": "random"}
    if min_act_frac > 0.0:
        meta["min_act_frac"] = float(min_act_frac)
    return QuantConfig(budget_frac, allocs, model=spec, meta=meta)


def random_search(
    ev: Evaluator,
    budget_frac: float,
    n: int,
    seed: int = 0,
    on_eval: Callable[[QuantConfig, EvalResult], None] | None = None,
    unique: bool = True,
    min_act_frac: float = 0.0,
) -> tuple[QuantConfig, EvalResult, list[tuple[QuantConfig, EvalResult]]]:
    """Evaluate n random valid configs on val_subset; return (best_cfg, best_result, all)."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    spec = getattr(ev, "spec", TINYLLAMA)
    rng = np.random.default_rng(seed)
    trials: list[tuple[QuantConfig, EvalResult]] = []
    seen: set[str] = set()
    max_attempts = max(n * 20, 1000) if unique else n
    for _ in range(max_attempts):
        if len(trials) >= n:
            break
        cfg = random_valid(budget_frac, rng, min_act_frac=min_act_frac, spec=spec)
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


def random_policy_search(
    ev: Evaluator,
    budget_frac: float,
    n: int,
    seed: int = 0,
    mode: str = "anchored",
    min_act_frac: float = 0.005,
    pace_cap: float | None = None,
    on_eval: Callable[[QuantConfig, EvalResult], None] | None = None,
    notches: int = 1,
    anchor: LayerAlloc | None = None,
    fine_weight_fracs: tuple[float, ...] | None = None,
    fine_act_fracs: tuple[float, ...] | None = None,
) -> tuple[QuantConfig, EvalResult, list[tuple[QuantConfig, EvalResult]]]:
    """n unique configs from uniformly random rollouts of `AllocationEnv(mode)`: the same action space,
    masks and pace cap as the RL method, with no learning. Returns (best_cfg, best_result, all)."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    env = AllocationEnv(
        ev,
        budget_frac,
        mode=mode,
        ref_ppl=1.0,
        min_act_frac=min_act_frac,
        pace_cap=pace_cap,
        notches=notches,
        anchor=anchor,
        fine_weight_fracs=fine_weight_fracs,
        fine_act_fracs=fine_act_fracs,
    )
    rng = np.random.default_rng(seed)
    trials: list[tuple[QuantConfig, EvalResult]] = []
    seen: set[str] = set()
    for _ in range(max(n * 20, 1000)):
        if len(trials) >= n:
            break
        cfg = env.random_rollout(rng)
        if cfg.key() in seen:
            continue
        seen.add(cfg.key())
        res = ev.evaluate(cfg, split="val_subset")
        trials.append((cfg, res))
        if on_eval is not None:
            on_eval(cfg, res)
    best = min(trials, key=lambda t: t[1].ppl)
    return best[0], best[1], trials


UNIFORM_FILL_STEP = 0.0005  # 0.05%: about one channel of a 2048-wide linear


def uniform_fill_weight_fracs(
    budget_frac: float,
    min_act_frac: float = 0.0,
    step: float = UNIFORM_FILL_STEP,
    spec: ModelSpec = TINYLLAMA,
) -> tuple[float, ...]:
    """Weight fractions 0, step, 2*step, ... up to the largest that still fits with `min_act_frac`."""
    out, k = [], 0
    while is_feasible(QuantConfig.uniform(budget_frac, round(k * step, 6), min_act_frac, model=spec)):
        out.append(round(k * step, 6))
        k += 1
    return tuple(out)


def uniform_fill_act_frac(
    budget_frac: float,
    weight_frac: float,
    step: float = UNIFORM_FILL_STEP,
    spec: ModelSpec = TINYLLAMA,
) -> float:
    """Largest activation fraction, a multiple of `step`, that a uniform split with `weight_frac` in every
    block can add without exceeding the budget. Off the action grid on purpose: it fills the budget."""
    k = 0
    while is_feasible(QuantConfig.uniform(budget_frac, weight_frac, round((k + 1) * step, 6), model=spec)):
        k += 1
    return round(k * step, 6)


def uniform_fill_search(
    ev: Evaluator,
    budget_frac: float,
    weight_fracs: tuple[float, ...] | None = None,
    on_eval: Callable[[QuantConfig, EvalResult], None] | None = None,
    min_act_frac: float = 0.0,
) -> tuple[QuantConfig, EvalResult, list[tuple[QuantConfig, EvalResult]]]:
    """Uniform splits (the same in every block) that fill the budget: for each weight fraction, the most
    activation exceptions that still fit. Evaluates each on val_subset.
    Returns (best_cfg, best_result, all)."""
    spec = getattr(ev, "spec", TINYLLAMA)
    if weight_fracs is None:
        weight_fracs = uniform_fill_weight_fracs(budget_frac, min_act_frac, spec=spec)
    trials: list[tuple[QuantConfig, EvalResult]] = []
    for w in weight_fracs:
        if not is_feasible(QuantConfig.uniform(budget_frac, w, min_act_frac, model=spec)):
            continue
        a = uniform_fill_act_frac(budget_frac, w, spec=spec)
        cfg = QuantConfig.uniform(budget_frac, w, a, model=spec)
        cfg = QuantConfig(budget_frac, cfg.allocs, model=spec, meta={"method": "uniform_fill"})
        res = ev.evaluate(cfg, split="val_subset")
        trials.append((cfg, res))
        if on_eval is not None:
            on_eval(cfg, res)
    if not trials:
        raise ValueError(f"no uniform split fits budget {budget_frac}")
    best = min(trials, key=lambda t: t[1].ppl)
    return best[0], best[1], trials
