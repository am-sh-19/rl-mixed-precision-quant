"""B12.1 go/no-go: does a block-error proxy rank configurations like held-out perplexity does?

python scripts/b12_rank_check.py

Held-out perplexity of each configuration comes from its per-window validation losses (B10.4 and B12.1 rows,
windows outside the quick subset); the proxy from results/B12.1_proxy.jsonl. The registered rule: a proxy
variant passes if its rank correlation with held-out perplexity is at least PASS_RHO and higher than the
quick subset's rank correlation on the same configurations.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from rlmpq.eval.perplexity import VAL_SUBSET_WINDOWS
from rlmpq.results import load_results

PASS_RHO = 0.6
WINDOW_STEPS = ("B10.4", "B12.1")


def spearman(x, y) -> float:
    """Rank correlation (average ranks for ties)."""

    def ranks(v):
        v = np.asarray(v, dtype=float)
        order = np.argsort(v, kind="stable")
        r = np.empty(len(v))
        r[order] = np.arange(len(v), dtype=float)
        for val in np.unique(v):  # average ties
            m = v == val
            r[m] = r[m].mean()
        return r

    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def _ppl(window_nll, tpw: int) -> float:
    return math.exp(float(np.sum(window_nll)) / (len(window_nll) * tpw))


def table(results: str | Path = "results") -> list[dict]:
    """One entry per configuration with a window row and a proxy row: held-out and quick ppl, proxies."""
    res = Path(results)
    win: dict[str, dict] = {}
    for step in WINDOW_STEPS:
        for r in load_results(res / f"{step}.jsonl"):
            if "window_nll" in r:
                win.setdefault(r["config"]["meta"]["selected_from"], r)
    out = []
    for p in load_results(res / "B12.1_proxy.jsonl", allow_stub=True):  # proxy rows are not RunRecords
        w = win.get(p["selected_from"])
        if w is None:
            raise SystemExit(f"no per-window row for {p['selected_from']}")
        m = w["config"]["meta"]
        tpw = m["n_tokens"] // m["n_windows"]
        out.append(
            {
                "run_id": p["selected_from"],
                "method": p["method"],
                "held_out": _ppl(w["window_nll"][VAL_SUBSET_WINDOWS:], tpw),
                "quick": _ppl(w["window_nll"][:VAL_SUBSET_WINDOWS], tpw),
                **{f"proxy_{k}": v for k, v in p["proxy"].items()},
            }
        )
    return out


def verdict(rows: list[dict]) -> dict:
    held = [r["held_out"] for r in rows]
    rho_quick = spearman([r["quick"] for r in rows], held)
    out = {"n": len(rows), "rho_quick": rho_quick}
    for v in ("propagated", "separable"):
        rho = spearman([r[f"proxy_{v}"] for r in rows], held)
        out[v] = {"rho": rho, "passes": rho >= PASS_RHO and rho > rho_quick}
    return out


def main() -> None:
    rows = table()
    v = verdict(rows)
    print(
        f"{v['n']} configurations; quick subset rank correlation with held-out perplexity "
        f"{v['rho_quick']:+.3f}"
    )
    for k in ("propagated", "separable"):
        print(f"{k}: rank correlation {v[k]['rho']:+.3f} -> {'PASS' if v[k]['passes'] else 'fail'}")


if __name__ == "__main__":
    main()
