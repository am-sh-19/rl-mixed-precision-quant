"""RL environment (owner: B). Visits decoder blocks in order; one discrete action per block.

State (7 floats): layer position, normalized remaining budget pace, log1p weight
salience, log1p activation salience, previous weight frac, previous act frac,
remaining budget fraction.
Action: index into WEIGHT_FRAC_GRID x ACT_FRAC_GRID.
Infeasible actions (and out-of-mode actions when mode != "joint") are clipped to the
costliest feasible in-mode action that does not exceed the chosen fractions
(AMC-style), and `action_masks()` is exposed for MaskablePPO. Reward arrives only
at the last block.

mode="anchored": each block may only move up to `notches` grid steps (default 1, 9 actions) down or
up from ANCHOR (the best uniform split, 0.5% weights + 1% activations) on each axis; the reward is
measured against ANCHOR itself, so a positive reward means beating the uniform split. A pace cap
(default 2x) masks actions costing more than `pace_cap` times this block's even share of the budget
still left, so early blocks cannot spend what later blocks need.

mode="anchored_fine" (RL v3): the same 3 x 3 shape around ANCHOR_FINE, the best uniform split that fills
the 5% budget (B9.3, run_id a2e85e4a), on a finer grid of its own (FINE_WEIGHT_FRACS x FINE_ACT_FRACS).
The reward is measured against ANCHOR_FINE, so a positive reward means beating that uniform split.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import gymnasium as gym
import numpy as np

from ..config import ACT_FRAC_GRID, TINYLLAMA, WEIGHT_FRAC_GRID, LayerAlloc, QuantConfig
from ..evaluator import EvalResult, Evaluator
from ..memory import budget_bytes, is_feasible, layer_exception_bytes

ACTIONS: list[tuple[float, float]] = [(w, a) for w in WEIGHT_FRAC_GRID for a in ACT_FRAC_GRID]
_VALID_MODES = ("joint", "weight_only", "act_only", "anchored", "anchored_fine")
ANCHOR = LayerAlloc(0.005, 0.01)  # best uniform split on val (run_id 46cde15f)
# RL v3: the best budget-filling uniform split (B9.3-02, run_id a2e85e4a) and one finer step either side.
ANCHOR_FINE = LayerAlloc(0.001, 0.0195)
FINE_WEIGHT_FRACS: tuple[float, ...] = (0.0, 0.001, 0.002)  # 0 lets a block drop weights entirely
FINE_ACT_FRACS: tuple[float, ...] = (0.015, 0.0195, 0.025)
FINE_ACTIONS: list[tuple[float, float]] = [(w, a) for w in FINE_WEIGHT_FRACS for a in FINE_ACT_FRACS]


def _neighbours(grid: tuple[float, ...], value: float, radius: int = 1) -> set[float]:
    i = grid.index(value)
    return set(grid[max(i - radius, 0) : i + radius + 1])


def fine_grid_around(
    anchor: LayerAlloc, w_step: float = 0.001, a_step_frac: float = 0.25
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Build a 3x3 local (weight_fracs, act_fracs) grid centered on a model's uniform_fill anchor."""
    w = float(anchor.weight_frac)
    if w >= w_step:
        w_fracs = (round(w - w_step, 6), w, round(w + w_step, 6))
    elif w > 0.0:
        w_fracs = (0.0, w, round(2.0 * w, 6))
    else:
        w_fracs = (0.0, w_step, round(2.0 * w_step, 6))

    a = float(anchor.act_frac)
    if a <= 0.0:
        raise ValueError(f"anchor.act_frac must be > 0 for fine_grid_around, got {a}")
    da = max(round(a * a_step_frac, 4), 0.0005)
    a_lo = max(0.0005, round(a - da, 6))
    if a_lo >= a:
        a_lo = round(a * 0.5, 6)
    a_hi = round(a + da, 6)
    a_fracs = (a_lo, a, a_hi)
    return w_fracs, a_fracs


def reward_fn(
    res: EvalResult, ref_ppl: float, ref_latency_ms: float | None, latency_weight: float = 0.0
) -> float:
    """Higher is better. log-ppl improvement over uniform W4A4, minus a latency penalty.

    DECISION B-2: latency_weight defaults to 0.0 because TorchEvaluator does not set latency_ms.
    """
    r = math.log(ref_ppl) - math.log(res.ppl)
    if latency_weight and res.latency_ms and ref_latency_ms:
        r -= latency_weight * (res.latency_ms / ref_latency_ms - 1.0)
    return float(r)


class AllocationEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        evaluator: Evaluator,
        budget_frac: float,
        latency_weight: float = 0.0,
        mode: str = "joint",
        ref_ppl: float | None = None,
        on_eval: Callable[[QuantConfig, EvalResult], None] | None = None,
        min_act_frac: float = 0.0,
        reward_scale: float = 1.0,
        pace_cap: float | None = None,
        notches: int = 1,
        anchor: LayerAlloc | None = None,
        fine_weight_fracs: tuple[float, ...] | None = None,
        fine_act_fracs: tuple[float, ...] | None = None,
    ):
        super().__init__()
        if notches < 1:
            raise ValueError(f"notches must be >= 1, got {notches}")
        if mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
        if pace_cap is not None and pace_cap < 1.0:
            raise ValueError(f"pace_cap below 1 can leave no affordable action, got {pace_cap}")
        self.spec = getattr(evaluator, "spec", TINYLLAMA)
        custom_fine = any(x is not None for x in (anchor, fine_weight_fracs, fine_act_fracs))
        if custom_fine and mode != "anchored_fine":
            raise ValueError("custom anchor/fine grids apply only to mode='anchored_fine'")

        self._anchor: LayerAlloc | None = None
        self._w_fracs: tuple[float, ...] | None = None
        self._a_fracs: tuple[float, ...] | None = None
        if mode == "anchored_fine":
            if notches != 1:
                raise ValueError("anchored_fine has one step either side of its anchor; notches must be 1")
            if not custom_fine:
                if budget_frac != 0.05:
                    raise ValueError(
                        "anchored_fine is anchored at the split that fills the 5% budget; use 0.05"
                    )
                self._anchor = ANCHOR_FINE
                w_fracs, a_fracs = FINE_WEIGHT_FRACS, FINE_ACT_FRACS
            else:
                if anchor is None:
                    raise ValueError("custom fine grids require an explicit anchor")
                default_w, default_a = fine_grid_around(anchor)
                w_fracs = tuple(fine_weight_fracs) if fine_weight_fracs is not None else default_w
                a_fracs = tuple(fine_act_fracs) if fine_act_fracs is not None else default_a
                if len(w_fracs) != 3 or len(a_fracs) != 3 or len(set(w_fracs)) != 3 or len(set(a_fracs)) != 3:
                    raise ValueError(
                        "anchored_fine grids must have 3 distinct weight and 3 distinct act values"
                    )
                if w_fracs != tuple(sorted(w_fracs)) or a_fracs != tuple(sorted(a_fracs)):
                    raise ValueError(f"anchored_fine grids must be sorted ascending: ({w_fracs}, {a_fracs})")
                if not (0.0 <= w_fracs[0] and 0.0 < w_fracs[-1] <= 1.0):
                    raise ValueError(f"fine_weight_fracs must lie in [0, 1] with max > 0, got {w_fracs}")
                if not (0.0 < a_fracs[0] and a_fracs[-1] <= 1.0):
                    raise ValueError(f"fine_act_fracs must lie in (0, 1], got {a_fracs}")
                if anchor.weight_frac not in w_fracs or anchor.act_frac not in a_fracs:
                    raise ValueError(f"anchor {anchor} must lie on fine grid ({w_fracs}, {a_fracs})")
                if not is_feasible(
                    QuantConfig.uniform(budget_frac, anchor.weight_frac, anchor.act_frac, model=self.spec)
                ):
                    raise ValueError(f"anchor {anchor} exceeds budget {budget_frac} for {self.spec.hf_id}")
                self._anchor = anchor
            if min_act_frac != min(a_fracs):
                raise ValueError(
                    f"anchored_fine reserves its cheapest action: min_act_frac must be {min(a_fracs)}"
                )
            self._w_fracs, self._a_fracs = w_fracs, a_fracs
            self.actions = [(w, a) for w in w_fracs for a in a_fracs]
        else:
            if min_act_frac not in ACT_FRAC_GRID:
                raise ValueError(f"min_act_frac must be in {ACT_FRAC_GRID}, got {min_act_frac!r}")
            if mode == "weight_only" and min_act_frac > 0.0:
                raise ValueError("weight_only mode requires min_act_frac=0.0")
            if mode == "anchored":
                if min_act_frac != min(_neighbours(ACT_FRAC_GRID, ANCHOR.act_frac)):
                    raise ValueError("anchored mode reserves its cheapest action: min_act_frac must be 0.005")
                if not is_feasible(
                    QuantConfig.uniform(budget_frac, ANCHOR.weight_frac, ANCHOR.act_frac, model=self.spec)
                ):
                    raise ValueError(
                        f"anchored mode ANCHOR {ANCHOR} exceeds budget {budget_frac} for {self.spec.hf_id}; "
                        "use mode='anchored_fine' with a model-calibrated anchor"
                    )
                self._anchor = ANCHOR
            self.actions = ACTIONS
        self.pace_cap = 2.0 if pace_cap is None and mode.startswith("anchored") else pace_cap
        # previous-block features scaled by this action set's maxima (the full grid's 0.04 outside fine mode)
        self._max_w = max(w for w, _ in self.actions)
        self._max_a = max(a for _, a in self.actions)
        self.ev = evaluator
        self.budget_frac = budget_frac
        self.latency_weight = latency_weight
        self.mode = mode
        self.on_eval = on_eval
        self.min_act_frac = float(min_act_frac)
        self.reward_scale = float(reward_scale)
        self.budget = budget_bytes(self.spec, budget_frac)
        sal = evaluator.salience()
        self.w_sal, self.a_sal = np.asarray(sal.weight), np.asarray(sal.act)
        if len(self.w_sal) != self.spec.n_layers or len(self.a_sal) != self.spec.n_layers:
            raise ValueError(
                f"salience has ({len(self.w_sal)}, {len(self.a_sal)}) layers, "
                f"expected {self.spec.n_layers} for {self.spec.hf_id}"
            )
        acts_list = self.actions
        self.costs = np.array([layer_exception_bytes(self.spec, LayerAlloc(w, a)) for w, a in acts_list])
        if mode in ("joint", "anchored_fine"):
            self._mode_mask = np.ones(len(acts_list), dtype=bool)
        elif mode == "weight_only":
            self._mode_mask = np.array([a == 0.0 for _, a in acts_list], dtype=bool)
        elif mode == "act_only":
            self._mode_mask = np.array([w == 0.0 for w, _ in acts_list], dtype=bool)
        else:
            ws = _neighbours(WEIGHT_FRAC_GRID, ANCHOR.weight_frac, notches)
            acts = _neighbours(ACT_FRAC_GRID, ANCHOR.act_frac, notches)
            self._mode_mask = np.array([w in ws and a in acts for w, a in acts_list], dtype=bool)
        if self.min_act_frac > 0.0:
            self._mode_mask &= np.array([a >= self.min_act_frac for _, a in acts_list], dtype=bool)
        # Every later block must still afford the cheapest allowed action: reserve its cost for each of them.
        self._reserve_unit = float(self.costs[self._mode_mask].min())
        if self._reserve_unit * self.spec.n_layers > self.budget + 1e-6:
            raise ValueError("budget too small to reserve the cheapest action across all layers")
        if ref_ppl is not None:
            self.ref_ppl, self.ref_latency = float(ref_ppl), None
        else:
            ref_cfg = (
                QuantConfig.uniform(
                    budget_frac, self._anchor.weight_frac, self._anchor.act_frac, model=self.spec
                )
                if self._anchor is not None
                else QuantConfig.uniform(budget_frac, act_frac=self.min_act_frac, model=self.spec)
            )
            ref = evaluator.evaluate(ref_cfg, split="val_subset")
            self.ref_ppl, self.ref_latency = ref.ppl, ref.latency_ms
        self.action_space = gym.spaces.Discrete(len(self.actions))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(7,), dtype=np.float32)

    def _obs(self) -> np.ndarray:
        n = self.spec.n_layers
        l = min(self.layer, n - 1)
        prev = self.allocs[-1] if self.allocs else LayerAlloc()
        if self._reserve_unit > 0.0:
            rem_layers = max(n - l, 1)
            surplus_rem = max(self.remaining - rem_layers * self._reserve_unit, 0.0)
            surplus_tot = max(self.budget - n * self._reserve_unit, 0.0)
            if surplus_tot > 0:
                pace = min((surplus_rem / rem_layers) / max(surplus_tot / n, 1.0), 5.0)
            else:
                pace = 0.0
        else:
            pace = min((self.remaining / max(n - l, 1)) / max(self.budget / n, 1.0), 5.0)
        return np.array(
            [
                l / max(n - 1, 1),
                pace,
                math.log1p(max(float(self.w_sal[l]), 0.0)),
                math.log1p(max(float(self.a_sal[l]), 0.0)),
                prev.weight_frac / self._max_w,
                prev.act_frac / self._max_a,
                0.0 if self.budget <= 0 else self.remaining / self.budget,
            ],
            dtype=np.float32,
        )

    def _available_budget(self) -> float:
        return self.remaining - max(self.spec.n_layers - 1 - self.layer, 0) * self._reserve_unit

    def _pace_limit(self) -> float:
        """`pace_cap` x this block's share if what is left were split evenly over the remaining blocks."""
        if self.pace_cap is None:
            return math.inf
        rem_layers = max(self.spec.n_layers - self.layer, 1)
        share = self._reserve_unit + max(self.remaining - rem_layers * self._reserve_unit, 0.0) / rem_layers
        return self.pace_cap * share

    def action_masks(self) -> np.ndarray:
        limit = min(self._available_budget(), self._pace_limit())
        return self._mode_mask & (self.costs <= limit + 1e-6)

    def _clip(self, idx: int) -> int:
        avail = min(self._available_budget(), self._pace_limit())
        if self._mode_mask[idx] and self.costs[idx] <= avail + 1e-6:
            return idx
        w0, a0 = self.actions[idx]
        ok = [
            i
            for i, (w, a) in enumerate(self.actions)
            if self._mode_mask[i]
            and w <= w0
            and a <= max(a0, self.min_act_frac)
            and self.costs[i] <= avail + 1e-6
        ]
        return max(ok, key=lambda i: self.costs[i])  # the cheapest in-mode action is reserved, so ok != []

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self.layer, self.allocs, self.remaining, self.n_clipped = 0, [], self.budget, 0
        return self._obs(), {}

    def random_rollout(self, rng: np.random.Generator) -> QuantConfig:
        """One episode with uniformly random allowed actions and no evaluation: the untrained-policy control
        for RL in the same action space, masks and pace cap."""
        self.reset()
        while self.layer < self.spec.n_layers:
            idx = int(rng.choice(np.flatnonzero(self.action_masks())))
            self.allocs.append(LayerAlloc(*self.actions[idx]))
            self.remaining -= self.costs[idx]
            self.layer += 1
        return QuantConfig(self.budget_frac, list(self.allocs), model=self.spec)

    def step(self, action: int):
        idx = self._clip(int(action))
        self.n_clipped += int(idx != int(action))
        self.allocs.append(LayerAlloc(*self.actions[idx]))
        self.remaining -= self.costs[idx]
        self.layer += 1
        if self.layer < self.spec.n_layers:
            return self._obs(), 0.0, False, False, {}
        cfg = QuantConfig(self.budget_frac, list(self.allocs), model=self.spec)
        res = self.ev.evaluate(cfg, split="val_subset")
        if self.on_eval is not None:
            self.on_eval(cfg, res)
        r = self.reward_scale * reward_fn(res, self.ref_ppl, self.ref_latency, self.latency_weight)
        return self._obs(), r, True, False, {"cfg": cfg, "result": res, "n_clipped": self.n_clipped}
