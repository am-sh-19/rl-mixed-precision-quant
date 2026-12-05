"""Write paper/numbers.tex and paper/tables/*.tex: every report number the poster lacks, from named run_ids.

    python scripts/paper_numbers.py            # writes paper/numbers.tex and paper/tables/joint_grid.tex
    python scripts/paper_numbers.py --check    # fails if either file is stale

Built on scripts/poster_numbers.py (same row loading, refusals and kinds); the report \\input's both
poster/numbers.tex and paper/numbers.tex, so macro names must not collide. Results come only from committed
results/final_*.jsonl rows; memory sizes from src/rlmpq/memory.py and rlmpq.joint_grid.cost_bytes.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import poster_numbers as pn  # noqa: E402
from rlmpq.config import ACT_FRAC_GRID, TINYLLAMA, WEIGHT_FRAC_GRID  # noqa: E402
from rlmpq.joint_grid import MIB, SHARED_INPUTS, blocks, cost_bytes, grid_cells  # noqa: E402
from rlmpq.memory import REF_TOKENS, budget_bytes  # noqa: E402

ROOT = pn.ROOT
RL_SEEDS, RANDOM_SEEDS = pn.RL_SEEDS, pn.RANDOM_SEEDS
ANCHOR = (0.005, 0.01)  # uniform joint split RL v2 is anchored on (rl/env.py ANCHOR)
LATE = 11  # "late" blocks: the last 11 of 22

# Extra kinds on top of poster_numbers.value:
#   nall: n_configs_evaluated, required equal across the rows (matched evaluation counts)
#   meanmib: mean exception MiB over the rows (seeds)
#   wallmin: mean search wall-clock time over the rows, in minutes
#   sdpct: sample sd of ppl over the rows as a percent of their mean
#   spread: (max - min) / min ppl over the rows, in percent
#   relpct: |second - first| / first ppl, in percent (harness cross-check)
#   mibdiff: second row's exception MiB minus the first's
#   latefloor_min / latefloor_max: over the rows, fewest / most of the last LATE blocks left at the
#     activation floor with no weight protection (weight_frac 0, act_frac = min_act_frac)
#   earlyw: mean over the rows of the share (%) of weight-sidecar bytes spent in the first 22 - LATE blocks;
#     earlyw_min / earlyw_max: the smallest / largest per-row share
NUMBERS: dict[str, tuple[str, tuple[str, ...], int]] = {
    # Precision 2x2 and FP16 references, full WikiText-2 validation, T4 batch 8
    "FpValPplTwo": ("ppl", ("9ae6c39f",), 2),
    "FpTestPpl": ("ppl", ("a55147c9",), 2),
    "FpRefDiffPct": ("relpct", ("edce4299", "a08e0863"), 4),
    "WFourASixteenValPpl": ("ppl", ("757c2ddc",), 2),
    "WSixteenAFourValPpl": ("ppl", ("a7c2ade2",), 1),
    "WFourAFourXFp": ("xppl", ("9ae6c39f", "fa5b2bd1"), 1),
    "GSixtyFourValPpl": ("ppl", ("9b7603d8",), 1),
    # A4 activation path at W4A4, full validation: per-token top-k and the mechanism controls
    "TopkHalfValPplTwo": ("ppl", ("ea18c2cc",), 2),
    "TopkOneValPpl": ("ppl", ("adfa4bde",), 2),
    "TopkTwoValPpl": ("ppl", ("9370eb05",), 2),
    "TopkFourValPpl": ("ppl", ("f46b2e2e",), 2),
    "ExactOnlyOneValPpl": ("ppl", ("d4b34e0e",), 0),
    "ScaleOnlyHalfValPpl": ("ppl", ("1948d915",), 0),
    "ScaleOnlyOneValPpl": ("ppl", ("76c456b5",), 0),
    "StaticActHalfValPpl": ("ppl", ("d67e3da9",), 1),
    "StaticActOneValPpl": ("ppl", ("f4a5d0a5",), 1),
    "RandActHalfMean": ("mean", ("bdca402e", "ea8ac1f4", "d224dd49"), 1),
    "RandActHalfSd": ("sd", ("bdca402e", "ea8ac1f4", "d224dd49"), 1),
    "RandActOneMean": ("mean", ("8c7c5bdb", "bf17a200", "88d6d0b1"), 1),
    "RandActOneSd": ("sd", ("8c7c5bdb", "bf17a200", "88d6d0b1"), 1),
    # Weight-channel controls at the uniform joint cell (w 0.5%, a 1%), full validation
    "WNoneAtJointPpl": ("ppl", ("e1872d8c",), 2),
    "WNormAtJointPpl": ("ppl", ("ddf572ed",), 2),
    "WRandAtJointMean": ("mean", ("be05de1c", "e69fff42", "339202f4"), 2),
    "WRandAtJointSd": ("sd", ("be05de1c", "e69fff42", "339202f4"), 2),
    "WOnlyBestPpl": ("ppl", ("5f2db905",), 1),
    "WOneAHalfPpl": ("ppl", ("6675a71b",), 2),
    "WOneAHalfMiB": ("mib", ("6675a71b",), 1),
    # Noise: channel perturbation (5 near-identical weight fractions at a 1%, val); batch size 8 -> 1
    "ChanSpreadPct": ("spread", ("603bc307", "709c96b6", "fce046ef", "127e8374", "d7e0c3eb"), 2),
    "BatchShiftBothPct": ("pct", ("140ad46a", "b61fd635"), 1),
    # 5% budget search results (full validation; 0.5% activation floor unless noted)
    "RlEvals": ("nall", RL_SEEDS, 0),
    "RandEvals": ("nall", RANDOM_SEEDS, 0),
    "RlMiB": ("meanmib", RL_SEEDS, 1),
    "RandMiB": ("meanmib", RANDOM_SEEDS, 1),
    "RlSdPct": ("sdpct", RL_SEEDS, 1),
    "StaticMiB": ("mib", ("6f3d7cf5",), 1),
    "UniActMiB": ("mib", ("dbc7819d",), 1),
    "RlWallMin": ("wallmin", RL_SEEDS, 0),
    "RlVtwoWallMin": ("wallmin", ("bac11966",), 0),
    "RandVtwoWallMin": ("wallmin", ("18926d15",), 0),
    "RlVsStaticPct": ("lower", ("6f3d7cf5", "372b1cc3"), 1),  # best RL v1 seed below static
    # Random v2 (random_anchored): random rollouts in RL v2's anchored space, same cap and floor, 1 seed
    "RandVtwoPpl": ("ppl", ("18926d15",), 2),
    "RandVtwoMiB": ("mib", ("18926d15",), 1),
    "RandVtwoEvals": ("n", ("18926d15",), 0),
    "RandVtwoVsUniPct": ("lower", ("46cde15f", "18926d15"), 1),
    "RlVtwoVsRandVtwoPct": ("lower", ("18926d15", "bac11966"), 1),
    "RlVtwoExtraMiB": ("mibdiff", ("46cde15f", "bac11966"), 1),
    "UniJointVsActPct": ("lower", ("dbc7819d", "46cde15f"), 1),
    "RlNoFloorMiB": ("mib", ("07f448e1",), 1),
    "RandNoFloorMiB": ("mib", ("1a0527ef",), 1),
    # How RL v1 spends its budget (allocations of the 3 seeds)
    "RlLateFloorMin": ("latefloor_min", RL_SEEDS, 0),
    "RlLateFloorMax": ("latefloor_max", RL_SEEDS, 0),
    "RlEarlyWeightPct": ("earlyw", RL_SEEDS, 0),
    "RandEarlyWeightPct": ("earlyw", RANDOM_SEEDS, 0),
    "RlEarlyWeightMinPct": ("earlyw_min", RL_SEEDS, 0),
    "RandEarlyWeightMaxPct": ("earlyw_max", RANDOM_SEEDS, 0),
}


def _alloc_bytes_weight(w: float) -> float:
    """Weight-sidecar bytes of one block at weight fraction w (memory.py's formula via cost_bytes)."""
    return cost_bytes(w, 0.0, REF_TOKENS, False) / TINYLLAMA.n_layers


def value(kind: str, run_ids: tuple[str, ...], rows: dict[str, dict]) -> float:
    if kind in ("ppl", "mib", "pct", "lower", "n", "mean", "sd", "xppl"):
        return pn.value(kind, run_ids, rows)
    pn.value("ppl", run_ids, rows)  # existence and stub refusal for every id
    r = [rows[rid] for rid in run_ids]
    if kind == "nall":
        ns = {x["n_configs_evaluated"] for x in r}
        if len(ns) != 1:
            raise SystemExit(f"unmatched evaluation counts {ns} over {run_ids}")
        return ns.pop()
    if kind == "meanmib":
        return statistics.mean(x["exception_bytes"] / MIB for x in r)
    if kind == "wallmin":
        return statistics.mean(x["search_wall_s"] for x in r) / 60
    if kind == "sdpct":
        p = [x["ppl"] for x in r]
        return 100 * statistics.stdev(p) / statistics.mean(p)
    if kind == "spread":
        p = [x["ppl"] for x in r]
        return 100 * (max(p) - min(p)) / min(p)
    if kind == "mibdiff":
        return (r[1]["exception_bytes"] - r[0]["exception_bytes"]) / MIB
    if kind == "relpct":
        return 100 * abs(r[1]["ppl"] - r[0]["ppl"]) / r[0]["ppl"]
    if kind in ("latefloor_min", "latefloor_max", "earlyw", "earlyw_min", "earlyw_max"):
        per_row = []
        for x in r:
            floor = x["config"]["meta"]["min_act_frac"]
            allocs = x["config"]["allocs"]
            if kind.startswith("earlyw"):
                wb = [_alloc_bytes_weight(a["weight_frac"]) for a in allocs]
                per_row.append(100 * sum(wb[: len(allocs) - LATE]) / sum(wb))
            else:
                late = allocs[-LATE:]
                per_row.append(sum(a["weight_frac"] == 0.0 and a["act_frac"] == floor for a in late))
        if kind == "earlyw":
            return statistics.mean(per_row)
        return (min if kind.endswith("_min") else max)(per_row)
    raise ValueError(kind)


def accounting() -> dict[str, tuple[float, int]]:
    """Memory numbers from memory.py / joint_grid.cost_bytes: name -> (value, decimals)."""
    in_all = sum(lin.in_features for lin in TINYLLAMA.linears)
    shared_names = set().union(*SHARED_INPUTS)
    in_shared = sum(lin.in_features for lin in TINYLLAMA.linears if lin.name not in shared_names) + sum(
        next(lin.in_features for lin in TINYLLAMA.linears if lin.name in names) for names in SHARED_INPUTS
    )
    return {
        "ActHalfMiB": (cost_bytes(0.0, 0.005, REF_TOKENS, False) / MIB, 1),
        "ActHalfFourKMiB": (cost_bytes(0.0, 0.005, 4096, False) / MIB, 1),
        "WHalfMiB": (cost_bytes(0.005, 0.0, REF_TOKENS, False) / MIB, 1),
        "AnchorMiB": (cost_bytes(*ANCHOR, REF_TOKENS, False) / MIB, 1),
        "UniSlackMiB": ((budget_bytes(TINYLLAMA, 0.05) - cost_bytes(*ANCHOR, REF_TOKENS, False)) / MIB, 1),
        "SharedOvercharge": (in_all / in_shared, 2),
        "RefTokens": (REF_TOKENS, 0),
        "BudgetFiveBytesM": (budget_bytes(TINYLLAMA, 0.05) / 1e6, 1),
        "QuantParamsM": (TINYLLAMA.quantized_params / 1e6, 0),
    }


def render_numbers(rows: dict[str, dict]) -> str:
    out = ["% Generated by scripts/paper_numbers.py. Do not edit. Poster numbers: poster/numbers.tex."]
    clash = set(NUMBERS) & set(pn.NUMBERS) | set(accounting()) & set(pn.ACCOUNTING)
    if clash:
        raise SystemExit(f"macro names already in poster/numbers.tex: {sorted(clash)}")
    for name, (kind, run_ids, dec) in NUMBERS.items():
        v = value(kind, run_ids, rows)
        out.append(f"\\newcommand{{\\n{name}}}{{{v:,.{dec}f}}}  % {kind} {' '.join(run_ids)}")
    for name, (v, dec) in accounting().items():
        out.append(f"\\newcommand{{\\n{name}}}{{{v:,.{dec}f}}}  % src/rlmpq/memory.py, rlmpq.joint_grid")
    return "\n".join(out) + "\n"


def render_grid(rows: dict[str, dict]) -> str:
    """The 5x5 uniform joint grid on full validation: ppl and MiB per cell; cells over 5% greyed."""
    grid_rows = [r for r in rows.values() if r["method"] == "joint_grid"]
    full = []
    for key in blocks(grid_rows):
        cells = grid_cells(grid_rows, "val", key)
        if all((w, a) in cells for w in WEIGHT_FRAC_GRID for a in ACT_FRAC_GRID):
            full.append(cells)
    if len(full) != 1:
        raise SystemExit(f"need one complete joint grid on val, found {len(full)}")
    cells = full[0]
    cap = budget_bytes(TINYLLAMA, 0.05)
    pct = lambda f: f"{100 * f:g}\\%"  # noqa: E731
    out = [
        "% Generated by scripts/paper_numbers.py from results/final_joint_grid.jsonl. Do not edit.",
        "% run_ids (w, a): "
        + ", ".join(f"({w:g},{a:g}) {cells[(w, a)]['run_id']}" for w, a in sorted(cells)),
        "\\begin{tabular}{@{}l" + "r" * len(ACT_FRAC_GRID) + "@{}}",
        "\\toprule",
        "& \\multicolumn{" + str(len(ACT_FRAC_GRID)) + "}{c}{activation outliers in FP16 ($a$)} \\\\",
        "\\cmidrule(l){2-" + str(len(ACT_FRAC_GRID) + 1) + "}",
        "weights ($w$) & " + " & ".join(pct(a) for a in ACT_FRAC_GRID) + " \\\\",
        "\\midrule",
    ]
    for w in WEIGHT_FRAC_GRID:
        row = []
        for a in ACT_FRAC_GRID:
            r = cells[(w, a)]
            ppl = f"{r['ppl']:.0f}" if r["ppl"] >= 100 else f"{r['ppl']:.2f}"
            mib = r["exception_bytes"] / MIB
            text = f"{ppl} {{\\scriptsize({mib:.1f})}}"
            if r["exception_bytes"] > cap:
                text = f"\\textcolor{{gray}}{{{text}}}"
            elif (w, a) == ANCHOR:
                text = f"\\textbf{{{ppl}}} {{\\scriptsize({mib:.1f})}}"
            row.append(text)
        out.append(f"{pct(w)} & " + " & ".join(row) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def outputs(rows: dict[str, dict]) -> dict[Path, str]:
    return {
        ROOT / "paper/numbers.tex": render_numbers(rows),
        ROOT / "paper/tables/joint_grid.tex": render_grid(rows),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true", help="fail if a written file differs from a fresh render")
    a = p.parse_args()
    files = outputs(pn.load_rows())
    for path, text in files.items():
        if a.check:
            if not path.exists() or path.read_text() != text:
                sys.exit(f"{path} is stale; rerun scripts/paper_numbers.py")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
