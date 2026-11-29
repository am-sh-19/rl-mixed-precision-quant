"""Joint-grid helpers shared by scripts/run_joint_grid.py (the table) and scripts/make_figures.py (the
figures), so both select cells and cost bytes the same way. Torch-free."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable

from .config import TINYLLAMA
from .eval.provenance import row_env
from .memory import FP16_BYTES, INDEX_BYTES, REF_TOKENS, budget_bytes
from .results import latest_row

METHOD = "joint_grid"  # AWQ-style scores; controls are METHOD_wnorm and METHOD_random_layer
RECOST_TOKENS = (256, 512, 1024, 2048)
SHARED_INPUTS = ({"q_proj", "k_proj", "v_proj"}, {"gate_proj", "up_proj"})  # linears reading one tensor
MIB = 2**20

Cell = tuple[float, float]  # (weight_frac, act_frac)


def cost_bytes(weight_frac: float, act_frac: float, ref_tokens: int, shared: bool) -> float:
    """memory.exception_bytes for a uniform config at another reference context, optionally storing the
    outliers of a tensor that several linears read (q/k/v, gate/up) once instead of once per linear."""
    total, seen = 0, set()
    for lin in TINYLLAMA.linears:
        total += round(weight_frac * lin.in_features) * (lin.out_features * FP16_BYTES + INDEX_BYTES)
        group = next((i for i, names in enumerate(SHARED_INPUTS) if lin.name in names), None)
        if shared and group is not None:
            if group in seen:
                continue
            seen.add(group)
        total += round(act_frac * lin.in_features) * ref_tokens * (FP16_BYTES + INDEX_BYTES)
    return float(TINYLLAMA.n_layers * total)


def blocks(rows: list[dict]) -> dict[tuple, list[dict]]:
    """Rows grouped so that nothing incomparable shares a block, keyed (gpu, batch, torch, draw[:12]): one per
    environment, and one per calibration draw when several are present (rows without weight protection use
    no draw: in each). Each block is in timestamp order."""
    by_env: dict[tuple, list[dict]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["timestamp"]):
        by_env[row_env(r)].append(r)
    out = {}
    for env, rs in by_env.items():
        draws = sorted({d for r in rs if (d := r["config"]["meta"].get("calibration_ids_sha256"))})
        if len(draws) <= 1:
            out[(*env, draws[0][:12] if draws else None)] = rs
            continue
        for d in draws:
            out[(*env, d[:12])] = [
                r for r in rs if r["config"]["meta"].get("calibration_ids_sha256") in (None, d)
            ]
    return out


def grid_cells(
    rows: list[dict], split: str, env: tuple | None = None, noise: bool = False
) -> dict[Cell, dict]:
    """Latest METHOD row per (weight_frac, act_frac) on `split`, within the `blocks` key `env` if given (else
    the caller passes one block). The noise-floor extras are left out unless `noise`."""
    rs = [r for r in rows if r["method"] == METHOD and r["split"] == split]
    if env is not None:
        rs = blocks(rs).get(env, [])
    cells: dict[Cell, list[dict]] = defaultdict(list)
    for r in rs:
        m = r["config"]["meta"]
        if noise or not m.get("noise_point"):
            cells[(m["weight_frac"], m["act_frac"])].append(r)
    return {k: latest_row(g) for k, g in cells.items()}


def best_feasible(
    ppl: dict[Cell, float],
    cap_bytes: float,
    ref_tokens: int,
    shared: bool,
    keep: Callable[[Cell], bool] = lambda k: True,
) -> Cell | None:
    """Lowest-perplexity cell that `keep` accepts and whose bytes fit `cap_bytes` under the given
    accounting, or None if none fits."""
    ok = {k: p for k, p in ppl.items() if keep(k) and cost_bytes(*k, ref_tokens, shared) <= cap_bytes}
    return min(ok, key=ok.get) if ok else None


def weight_only(k: Cell) -> bool:
    return k[0] > 0 and k[1] == 0


def act_only(k: Cell) -> bool:
    return k[0] == 0 and k[1] > 0


def joint(k: Cell) -> bool:
    return k[0] > 0 and k[1] > 0


KINDS = {"weight-only": weight_only, "activation-only": act_only, "joint": joint, "any": lambda k: True}


def best_cells(
    grid: dict[Cell, dict], budget_frac: float, ref_tokens: int = REF_TOKENS, shared: bool = False
) -> dict[str, Cell | None]:
    """Best feasible cell of each of the KINDS at `budget_frac`, by the perplexity of the rows in `grid`."""
    ppl = {k: r["ppl"] for k, r in grid.items()}
    cap = budget_bytes(TINYLLAMA, budget_frac)
    return {name: best_feasible(ppl, cap, ref_tokens, shared, keep) for name, keep in KINDS.items()}
