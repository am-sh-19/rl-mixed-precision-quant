"""Write poster/numbers.tex: every number on the poster as a LaTeX macro with a traceable source.

    python scripts/poster_numbers.py            # writes poster/numbers.tex
    python scripts/poster_numbers.py --check    # fails if numbers.tex is stale

The poster uses only these macros, never a typed number. Results come from named run_ids in
results/final_*.jsonl (stub rows, unknown and duplicated run_ids are refused); memory sizes come
from the accounting in src/rlmpq/memory.py, the same numbers the budget is enforced with.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rlmpq import memory
from rlmpq.config import ACT_FRAC_GRID, TINYLLAMA, WEIGHT_FRAC_GRID, LayerAlloc

ROOT = Path(__file__).resolve().parents[1]

# macro name -> (kind, run_ids, decimals). Kinds:
#   ppl: perplexity of one row
#   mib: exception bytes of one row, in MiB
#   pct: percent change in ppl from the first row to the second
# All rows: Tesla T4, batch size 8 unless noted, deterministic (1 run each).
NUMBERS: dict[str, tuple[str, tuple[str, ...], int]] = {
    # Motivation: FP16, W4A16, W16A4, W4A4, full WikiText-2 validation
    "FpValPpl": ("ppl", ("9ae6c39f",), 1),
    "WFourASixteenValPpl": ("ppl", ("42f84869",), 1),
    "WSixteenAFourValPpl": ("ppl", ("803a07d1",), 0),
    "WFourAFourValPpl": ("ppl", ("fa5b2bd1",), 0),
    # A4 mechanism dissection, W4A4, 0.5% of activations per token, full validation
    "TopkHalfValPpl": ("ppl", ("ea18c2cc",), 1),
    "ExactOnlyHalfValPpl": ("ppl", ("34e64bd7",), 0),
    "ScaleOnlyHalfValPpl": ("ppl", ("1948d915",), 0),
    "StaticHalfValPpl": ("ppl", ("d67e3da9",), 0),
    "TopkHalfMiB": ("mib", ("ea18c2cc",), 1),
    "StaticHalfMiB": ("mib", ("d67e3da9",), 1),
    # Where the budget goes: A3 joint grid, W4A4, validation subset (the RL reward split)
    "FpSubPpl": ("ppl", ("10bd56af",), 2),
    "NoneSubPpl": ("ppl", ("b5477f0e",), 0),
    "WeightHalfSubPpl": ("ppl", ("2b806bf0",), 0),
    "ActHalfSubPpl": ("ppl", ("305a1f3f",), 1),
    "BothHalfSubPpl": ("ppl", ("98c78786",), 1),
    "WeightHalfMiB": ("mib", ("2b806bf0",), 1),
    "ActHalfMiB": ("mib", ("305a1f3f",), 1),
    "BothHalfMiB": ("mib", ("98c78786",), 1),
    # Reward noise: same config, batch size 8 -> 1, validation subset (one file, one session)
    "BatchShiftPct": ("pct", ("bbe94279", "f0c4743f"), 1),
    "BatchShiftActPct": ("pct", ("c3289ab5", "9ac44704"), 1),
}

# Best uniform (weight_frac, act_frac) cell that fits the 5% budget when activation outliers are
# charged for a context of T tokens (memory.py charges them at REF_TOKENS). Chosen on val from the
# A3 joint grid: a diagnostic, not a final result. macro prefix -> context tokens.
BEST_UNIFORM_CONTEXTS: dict[str, int] = {"Ctx": 512, "CtxTwo": 1024, "CtxFour": 2048, "CtxBeyond": 4096}
BEST_UNIFORM_BUDGET = 0.05

# macro name -> (bytes from memory.py, divisor, unit decimals)
ACCOUNTING: dict[str, tuple[float, float, int]] = {
    "FpLinearGB": (TINYLLAMA.quantized_params * memory.FP16_BYTES, 1e9, 1),
    "WFourLinearGB": (memory.w4a4_weight_bytes(TINYLLAMA), 1e9, 1),
    "BudgetFiveMiB": (memory.budget_bytes(TINYLLAMA, 0.05), 2**20, 1),
}


def load_rows(pattern: str = "results/final_*.jsonl") -> dict[str, dict]:
    rows: dict[str, dict] = {}
    for path in sorted(ROOT.glob(pattern)):
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r["run_id"] in rows:
                    raise SystemExit(f"run_id {r['run_id']} appears twice ({path.name})")
                rows[r["run_id"]] = r
    return rows


def value(kind: str, run_ids: tuple[str, ...], rows: dict[str, dict]) -> float:
    for rid in run_ids:
        if rid not in rows:
            raise SystemExit(f"run_id {rid} not in results/final_*.jsonl")
        if rows[rid]["evaluator"] == "stub":
            raise SystemExit(f"run_id {rid} is a stub row; stub numbers never go on the poster")
    r = [rows[rid] for rid in run_ids]
    if kind == "ppl":
        return r[0]["ppl"]
    if kind == "mib":
        return r[0]["exception_bytes"] / 2**20
    if kind == "pct":
        return 100 * (r[1]["ppl"] / r[0]["ppl"] - 1)
    raise ValueError(kind)


def uniform_bytes(weight_frac: float, act_frac: float, tokens: int) -> float:
    """Exception bytes of a uniform config, with activation outliers charged for `tokens` tokens."""
    n = TINYLLAMA.n_layers
    w = memory.layer_exception_bytes(TINYLLAMA, LayerAlloc(weight_frac, 0.0))
    a = memory.layer_exception_bytes(TINYLLAMA, LayerAlloc(0.0, act_frac))
    return n * (w + a * tokens / memory.REF_TOKENS)


def best_uniform(rows: dict[str, dict], tokens: int, budget_frac: float) -> dict:
    cap = memory.budget_bytes(TINYLLAMA, budget_frac)
    grid = [
        r
        for r in rows.values()
        if r["method"] == "joint_grid"
        and r["split"] == "val"
        and not r["config"]["meta"].get("noise_point")
        and r["config"]["meta"]["weight_frac"] in WEIGHT_FRAC_GRID
        and r["config"]["meta"]["act_frac"] in ACT_FRAC_GRID
    ]
    fits = [
        r
        for r in grid
        if uniform_bytes(r["config"]["meta"]["weight_frac"], r["config"]["meta"]["act_frac"], tokens) <= cap
    ]
    return min(fits, key=lambda r: r["ppl"])


def render(rows: dict[str, dict]) -> str:
    out = ["% Generated by scripts/poster_numbers.py. Do not edit."]
    for name, (kind, run_ids, dec) in NUMBERS.items():
        v = value(kind, run_ids, rows)
        out.append(f"\\newcommand{{\\n{name}}}{{{v:,.{dec}f}}}  % {kind} {' '.join(run_ids)}")
    for prefix, tokens in BEST_UNIFORM_CONTEXTS.items():
        r = best_uniform(rows, tokens, BEST_UNIFORM_BUDGET)
        m, src = r["config"]["meta"], f"% best uniform at {tokens} tokens: {r['run_id']}"
        out.append(f"\\newcommand{{\\n{prefix}Tokens}}{{{tokens:,}}}  {src}")
        out.append(f"\\newcommand{{\\n{prefix}W}}{{{100 * m['weight_frac']:g}}}  {src}")
        out.append(f"\\newcommand{{\\n{prefix}A}}{{{100 * m['act_frac']:g}}}  {src}")
        out.append(f"\\newcommand{{\\n{prefix}Ppl}}{{{r['ppl']:.{1 if r['ppl'] < 100 else 0}f}}}  {src}")
        mib = uniform_bytes(m["weight_frac"], m["act_frac"], tokens) / 2**20
        out.append(f"\\newcommand{{\\n{prefix}MiB}}{{{mib:.1f}}}  {src}")
    for name, (nbytes, div, dec) in ACCOUNTING.items():
        out.append(f"\\newcommand{{\\n{name}}}{{{nbytes / div:,.{dec}f}}}  % src/rlmpq/memory.py")
    return "\n".join(out) + "\n"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "poster/numbers.tex")
    p.add_argument("--check", action="store_true", help="fail if --out differs from a fresh render")
    a = p.parse_args()
    text = render(load_rows())
    if a.check:
        if not a.out.exists() or a.out.read_text() != text:
            sys.exit(f"{a.out} is stale; rerun scripts/poster_numbers.py")
        return
    a.out.write_text(text)
    print(f"wrote {text.count(chr(92) + 'newcommand')} numbers to {a.out}")


if __name__ == "__main__":
    main()
