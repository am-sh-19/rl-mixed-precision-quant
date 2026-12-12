"""Exact allocation under a separable per-block proxy (B12.4): a multiple-choice knapsack, no RL.

err[l, k] is block l's proxy error with choice k (each block fed its FP16 input, so it depends only on that
block's own choice). Every block takes exactly one choice; total exception bytes stay within the budget;
the sum of errors is minimised exactly as a small integer program (scipy.optimize.milp).
"""

from __future__ import annotations

import numpy as np


def solve_knapsack(err: np.ndarray, costs: np.ndarray, budget: float) -> list[int]:
    """Choice index per block minimising err.sum() subject to sum of costs <= budget. Raises if infeasible."""
    from scipy.optimize import Bounds, LinearConstraint, milp

    err, costs = np.asarray(err, dtype=float), np.asarray(costs, dtype=float)
    n, k = err.shape
    if costs.shape != (k,):
        raise ValueError(f"costs must have {k} entries, got {costs.shape}")
    one_each = np.kron(np.eye(n), np.ones(k))  # row l sums block l's indicators
    spend = np.tile(costs, n)[None, :]
    res = milp(
        c=err.ravel(),
        constraints=[LinearConstraint(one_each, 1, 1), LinearConstraint(spend, -np.inf, budget)],
        integrality=np.ones(n * k),
        bounds=Bounds(0, 1),
    )
    if not res.success:
        raise ValueError(f"no allocation fits the budget: {res.message}")
    x = np.round(res.x).reshape(n, k)
    return [int(i) for i in x.argmax(axis=1)]
