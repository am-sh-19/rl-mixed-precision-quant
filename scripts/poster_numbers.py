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
import statistics
import sys
from pathlib import Path

from rlmpq import memory
from rlmpq.config import TINYLLAMA

ROOT = Path(__file__).resolve().parents[1]

RL_SEEDS = ("372b1cc3", "fe75461d", "ef2cdf6b")
RANDOM_SEEDS = ("ca17bf13", "da310c2b", "191a08f1")

# macro name -> (kind, run_ids, decimals). Kinds:
#   ppl: perplexity of one row
#   mib: exception bytes of one row, in MiB
#   pct: percent change in ppl from the first row to the mean of the others
#   lower: percent by which the second row's ppl is lower than the first's
#   n: unique configurations the row's search evaluated (n_configs_evaluated)
#   mean / sd: mean and sample standard deviation of ppl over the rows (seeds)
#   xppl / xmib: ratio of the second row's ppl (or exception bytes) to the first's
#   hs / hsse: HellaSwag acc_norm (or its standard error) of one row, in percent
#   hsrange: max minus min HellaSwag acc_norm over the rows, in percentage points
#   hsgap / hsgapz: first row's acc_norm minus the best of the others, in points / in standard
#     errors of that difference (independent samples: sqrt(se_a^2 + se_b^2))
# All rows: Tesla T4, batch size 8 unless noted, deterministic (1 run each).
NUMBERS: dict[str, tuple[str, tuple[str, ...], int]] = {
    # Motivation: FP16 vs W4A4, full WikiText-2 validation
    "FpValPpl": ("ppl", ("9ae6c39f",), 1),
    "WFourAFourValPpl": ("ppl", ("fa5b2bd1",), 0),
    # A4: W4A4 + 0.5% activations per token, full validation (per-token top-k vs exact-only)
    "TopkHalfValPpl": ("ppl", ("ea18c2cc",), 1),
    "ExactOnlyHalfValPpl": ("ppl", ("34e64bd7",), 0),
    # Reward noise: same config, batch size 8 -> 1, validation subset (one file, one session)
    "BatchShiftPct": ("pct", ("bbe94279", "f0c4743f"), 1),
    "BatchShiftActPct": ("pct", ("c3289ab5", "9ac44704"), 1),
    # B6: 5% budget, full validation, Tesla T4 batch 8; RL and random with a 0.5% activation
    # floor in every block (min_act_frac=0.005), 3 seeds x 100 unique evaluations each
    "RlMean": ("mean", RL_SEEDS, 2),
    "RlSd": ("sd", RL_SEEDS, 2),
    "RandMean": ("mean", RANDOM_SEEDS, 2),
    "RandSd": ("sd", RANDOM_SEEDS, 2),
    "StaticPpl": ("ppl", ("6f3d7cf5",), 2),
    "UniJointPpl": ("ppl", ("46cde15f",), 2),
    "UniJointMiB": ("mib", ("46cde15f",), 1),
    "UniActPpl": ("ppl", ("dbc7819d",), 2),
    "RlVsUniJointPct": ("pct", ("46cde15f", "372b1cc3", "fe75461d", "ef2cdf6b"), 1),
    # RL v2 (method rl_anchored, residual: one grid step around the uniform 0.5% w + 1% a split per block,
    # block spend capped at 2x its even share) and Random v2 (random_anchored, random choices from the same
    # options); 5% budget, full validation, Tesla T4 batch 8, 0.5% activation floor, 1 seed, 300 unique each
    "RlVtwoPpl": ("ppl", ("bac11966",), 2),
    "RandVtwoPpl": ("ppl", ("18926d15",), 2),
    "RlVtwoEvals": ("n", ("bac11966",), 0),
    "RlVtwoVsUniPct": ("lower", ("46cde15f", "bac11966"), 1),
    "RlVtwoVsRandPct": ("lower", ("18926d15", "bac11966"), 1),
    "RlVtwoMiB": ("mib", ("bac11966",), 1),
    # C2 HellaSwag, zero-shot acc_norm, full validation split (10,042 questions), Tesla T4, one session
    "HsFp": ("hs", ("1766273a",), 1),
    "HsRl": ("hs", ("345110f3",), 1),
    "HsUni": ("hs", ("a30c563c",), 1),
    "HsStatic": ("hs", ("e44735a5",), 1),
    "HsWFourAFour": ("hs", ("420c4cbf",), 1),
    "HsSe": ("hsse", ("1766273a",), 1),
    "HsRange": ("hsrange", ("345110f3", "a30c563c", "e44735a5"), 1),
    "HsGap": ("hsgap", ("1766273a", "345110f3", "a30c563c", "e44735a5"), 1),
    "HsGapZ": ("hsgapz", ("1766273a", "345110f3", "a30c563c", "e44735a5"), 1),
    # First B6 runs, no activation floor (min_act_frac=0.0), 1 seed each: kept and reported
    "RlNoFloorPpl": ("ppl", ("07f448e1",), 2),
    "RandNoFloorPpl": ("ppl", ("1a0527ef",), 2),
}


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
    if kind == "pct":  # first row vs the mean of the rest
        return 100 * (statistics.mean(x["ppl"] for x in r[1:]) / r[0]["ppl"] - 1)
    if kind == "lower":
        return 100 * (1 - r[1]["ppl"] / r[0]["ppl"])
    if kind == "n":
        return r[0]["n_configs_evaluated"]
    if kind == "hs":
        return 100 * r[0]["hellaswag_acc"]
    if kind == "hsse":
        return 100 * r[0]["config"]["meta"]["hellaswag"]["acc_norm_stderr"]
    if kind == "hsrange":
        accs = [100 * x["hellaswag_acc"] for x in r]
        return max(accs) - min(accs)
    if kind in ("hsgap", "hsgapz"):
        best = max(r[1:], key=lambda x: x["hellaswag_acc"])
        gap = 100 * (r[0]["hellaswag_acc"] - best["hellaswag_acc"])
        if kind == "hsgap":
            return gap
        se = [100 * x["config"]["meta"]["hellaswag"]["acc_norm_stderr"] for x in (r[0], best)]
        return gap / (se[0] ** 2 + se[1] ** 2) ** 0.5
    if kind == "xppl":
        return r[1]["ppl"] / r[0]["ppl"]
    if kind == "xmib":
        return r[1]["exception_bytes"] / r[0]["exception_bytes"]
    if kind == "mean":
        return statistics.mean(x["ppl"] for x in r)
    if kind == "sd":
        return statistics.stdev(x["ppl"] for x in r)
    raise ValueError(kind)


def render(rows: dict[str, dict]) -> str:
    out = ["% Generated by scripts/poster_numbers.py. Do not edit."]
    for name, (kind, run_ids, dec) in NUMBERS.items():
        v = value(kind, run_ids, rows)
        out.append(f"\\newcommand{{\\n{name}}}{{{v:,.{dec}f}}}  % {kind} {' '.join(run_ids)}")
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
