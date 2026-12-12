"""Paired intervals for perplexity gaps, from per-window validation losses (window_rescore.py rows).

python scripts/window_intervals.py results/B10.4.jsonl

Every configuration was scored on the same windows, so a gap is measured window by window. Windows are
resampled in blocks of consecutive windows (neighbouring windows often come from the same article) and the
gap recomputed each time; the 2.5th and 97.5th percentiles give a 95% interval. By default only windows
outside the quick slice (the first VAL_SUBSET_WINDOWS, which every search picked on) are used.
"""

from __future__ import annotations

import argparse
import itertools
import math

import numpy as np

from rlmpq.eval.perplexity import VAL_SUBSET_WINDOWS
from rlmpq.eval.provenance import assert_one_environment
from rlmpq.results import load_results

BLOCK = 10  # consecutive windows per resampled block: about 5k tokens, roughly one WikiText-2 article
N_BOOT = 10_000
SEED = 0


def paired_gap(
    a: np.ndarray, b: np.ndarray, block: int = BLOCK, n_boot: int = N_BOOT, seed: int = SEED
) -> tuple[float, float, float]:
    """Relative perplexity gap of a over b, ppl_a / ppl_b - 1, with a 95% block-bootstrap interval.

    `a` and `b` are summed losses of the same windows, in order, each window predicting the same number of
    tokens, so the ratio of perplexities is exp(mean(a - b) / tokens per window)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"window losses must be paired 1-D arrays, got {a.shape} and {b.shape}")
    d = a - b
    n_blocks = math.ceil(len(d) / block)
    starts = np.arange(n_blocks) * block
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, n_blocks, size=(n_boot, n_blocks))
    sums = np.add.reduceat(d, starts)  # loss difference summed within each block
    sizes = np.diff(np.append(starts, len(d)))
    boot = sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    return float(d.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def as_ratio(mean_window_diff: float, tokens_per_window: int) -> float:
    return math.exp(mean_window_diff / tokens_per_window) - 1.0


def window_losses(row: dict, held_out: bool = True) -> np.ndarray:
    w = np.asarray(row["window_nll"], dtype=float)
    return w[VAL_SUBSET_WINDOWS:] if held_out else w


def checked_rows(rows: list[dict]) -> list[dict]:
    """window_rescore.py rows that can be paired: one per exp_id, full validation, one token set, one
    evaluation environment. Anything else stops the comparison."""
    rows = [r for r in rows if "window_nll" in r]
    if not rows:
        raise SystemExit("no rows with window losses")
    ids = [r["config"]["meta"]["exp_id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"more than one row for {sorted({i for i in ids if ids.count(i) > 1})}")
    for r in rows:
        m = r["config"]["meta"]
        full = r["split"] == "val" and m["n_windows"] > VAL_SUBSET_WINDOWS
        if not full or len(r["window_nll"]) != m["n_windows"]:
            raise SystemExit(f"{r['run_id']} is not a full validation row with one loss per window")
    if len({r["config"]["meta"]["token_sha256"] for r in rows}) != 1:
        raise SystemExit("rows scored different token sets; they cannot be paired")
    try:
        assert_one_environment(rows)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    return rows


def label(row: dict) -> str:
    m = row["config"]["meta"]
    return f"{m['exp_id']} ({m.get('selected_from_exp_id') or row['method']}, {row['run_id']})"


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", help="window_rescore.py output, e.g. results/B10.4.jsonl")
    p.add_argument("--all-windows", action="store_true", help="include the quick slice")
    a = p.parse_args(argv)

    rows = checked_rows(load_results(a.path))
    tpw = rows[0]["config"]["meta"]["n_tokens"] // rows[0]["config"]["meta"]["n_windows"]
    held = not a.all_windows
    print(f"windows: {'outside the quick slice' if held else 'all'}; {N_BOOT} resamples; blocks of 5/10/20")
    for x, y in itertools.combinations(rows, 2):
        xs, ys = window_losses(x, held), window_losses(y, held)
        cells = []
        for block in (BLOCK, 5, 20):  # the registered block first; the others show sensitivity to it
            mean, lo, hi = paired_gap(xs, ys, block=block)
            pct = [100 * as_ratio(v, tpw) for v in (mean, lo, hi)]
            cells.append(f"[{pct[1]:+.2f}%, {pct[2]:+.2f}%]")
        gap = f"{pct[0]:+.2f}% {cells[0]}"  # the point estimate does not depend on the block size
        print(f"{label(x)} vs {label(y)}: {gap} (block 5 {cells[1]}, block 20 {cells[2]})")


if __name__ == "__main__":
    main()
