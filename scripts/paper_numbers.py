"""Write paper/numbers.tex and paper/tables/*.tex: every report number the poster lacks, from named run_ids.

    python scripts/paper_numbers.py            # writes paper/numbers.tex and paper/tables/joint_grid.tex
    python scripts/paper_numbers.py --check    # fails if either file is stale

Built on scripts/poster_numbers.py (same row loading, refusals and kinds); the report \\input's both
poster/numbers.tex and paper/numbers.tex, so macro names must not collide. Results come only from committed
results/final_*.jsonl rows and step files results/<step>.jsonl with a heading in docs/EXPERIMENTS.md;
memory sizes from src/rlmpq/memory.py and rlmpq.joint_grid.cost_bytes.
"""

from __future__ import annotations

import argparse
import re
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
ENV_KEYS = ("gpu", "batch_size", "torch", "transformers", "datasets", "python")  # as scripts/score_test.py

# B8 tuning and B9 frozen-settings runs (docs/EXPERIMENTS.md). Frozen RL v2: pace cap 1.5, chosen in B8.
RL_FZ_VAL = ("a730d399", "3afcf537", "1c977865")  # B8.1-04, B9.1-01, B9.1-06: seeds 0, 1, 2
RL_FZ_TEST = ("42bdd638", "2aeb110c", "1e05869e")  # B9.2-01..03: the same configurations, test once each
RAND_FZ_VAL = ("db817968", "50b88070", "d61c3ab8")  # B9.1-03..05: random_anchored, pace cap 1.5, seeds 0-2
RAND_FZ_TEST = ("d25e346d", "03f9ca11", "e82fcd5c")  # B9.2-04..06
STATIC_TEST, W4A4_TEST, FP_TEST = "0e502ee6", "d3167a8e", "a55147c9"  # B9.2-08, B9.2-07, FP16 test
RAND_V2_CAP2 = ("18926d15", "f001b15f", "5d1085cf")  # random_anchored, default pace cap 2, seeds 0-2
TUNE_SETTINGS = (
    "bac11966",
    "873e5104",
    "a8c6e6b7",
    "1c0b5d94",
    "a730d399",
    "d55e185c",
    "4dbd1a21",
    "23958343",
    "1edfc75f",
)  # the RL v2 default and the 8 B8 variations it was chosen from
TUNE_RUNS = (
    "873e5104",
    "a8c6e6b7",
    "1c0b5d94",
    "a730d399",
    "d55e185c",
    "4dbd1a21",
    "3a819b7c",
    "23958343",
    "1edfc75f",
)  # every RL run in B8 (B8.1, B8.2-01, B8.3)
SAME_ENV = (RL_FZ_TEST + RAND_FZ_TEST + (STATIC_TEST, W4A4_TEST),)  # groups that must share ENV_KEYS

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
#   count: number of rows; nsum: sum of n_configs_evaluated; nenv: distinct software environments (ENV_KEYS)
#   min / max: lowest / highest ppl over the rows
#   meanlower: the rows split in two equal halves A, B: 100 * (1 - mean ppl B / mean ppl A)
#   gapclosed: rows (static, fp16, *group): share (%) of the static-to-FP16 gap the group's mean closes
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
    # Random v2 at the default pace cap 2, 3 seeds (B8.2 added seeds 1 and 2), full validation
    "RandVtwoMean": ("mean", RAND_V2_CAP2, 2),
    "RandVtwoSd": ("sd", RAND_V2_CAP2, 2),
    "RandVtwoEnvs": ("nenv", RAND_V2_CAP2, 0),
    # B8 tuning: frozen settings chosen from these on the validation subset
    "TuneSettings": ("count", TUNE_SETTINGS, 0),
    "TuneRuns": ("count", TUNE_RUNS, 0),
    "TuneEvals": ("nsum", TUNE_RUNS, 0),
    # B9.1: frozen RL v2 and Random v2 at pace cap 1.5, 3 seeds each, full validation
    "RlFzValMean": ("mean", RL_FZ_VAL, 2),
    "RlFzValSd": ("sd", RL_FZ_VAL, 2),
    "RlFzEvals": ("nall", RL_FZ_VAL + RAND_FZ_VAL, 0),
    "RlFzMiB": ("meanmib", RL_FZ_VAL, 1),
    "RlFzValEnvs": ("nenv", RL_FZ_VAL, 0),
    "RandFzValMean": ("mean", RAND_FZ_VAL, 2),
    "RandFzValSd": ("sd", RAND_FZ_VAL, 2),
    "RandFzMiB": ("meanmib", RAND_FZ_VAL, 1),
    "RlFzVsRandValPct": ("meanlower", RAND_FZ_VAL + RL_FZ_VAL, 1),
    # B9.2: test split, each configuration scored once, all in one session (SAME_ENV)
    "RlFzTestZero": ("ppl", RL_FZ_TEST[:1], 2),
    "RlFzTestOne": ("ppl", RL_FZ_TEST[1:2], 2),
    "RlFzTestTwo": ("ppl", RL_FZ_TEST[2:], 2),
    "RlFzTestMean": ("mean", RL_FZ_TEST, 2),
    "RlFzTestSd": ("sd", RL_FZ_TEST, 2),
    "RlFzTestMax": ("max", RL_FZ_TEST, 2),
    "RlFzTestHeldMean": ("mean", RL_FZ_TEST[1:], 2),
    "RandFzTestZero": ("ppl", RAND_FZ_TEST[:1], 2),
    "RandFzTestOne": ("ppl", RAND_FZ_TEST[1:2], 2),
    "RandFzTestTwo": ("ppl", RAND_FZ_TEST[2:], 2),
    "RandFzTestMean": ("mean", RAND_FZ_TEST, 2),
    "RandFzTestSd": ("sd", RAND_FZ_TEST, 2),
    "RandFzTestMin": ("min", RAND_FZ_TEST, 2),
    "RlFzVsRandTestPct": ("meanlower", RAND_FZ_TEST + RL_FZ_TEST, 1),
    "StaticTestPpl": ("ppl", (STATIC_TEST,), 2),
    "WFourAFourTestPpl": ("ppl", (W4A4_TEST,), 1),
    "RlFzGapClosedPct": ("gapclosed", (STATIC_TEST, FP_TEST, *RL_FZ_TEST), 0),
    "RandFzGapClosedPct": ("gapclosed", (STATIC_TEST, FP_TEST, *RAND_FZ_TEST), 0),
}


def _alloc_bytes_weight(w: float) -> float:
    """Weight-sidecar bytes of one block at weight fraction w (memory.py's formula via cost_bytes)."""
    return cost_bytes(w, 0.0, REF_TOKENS, False) / TINYLLAMA.n_layers


def load_rows() -> dict[str, dict]:
    """Final rows plus the rows of every step file results/<step>.jsonl registered in docs/EXPERIMENTS.md."""
    rows = pn.load_rows()
    registered = set(re.findall(r"^#{3} ([A-Z]\d+\.\d+):", (ROOT / "docs/EXPERIMENTS.md").read_text(), re.M))
    for path in sorted((ROOT / "results").glob("[A-Z]*.jsonl")):
        if ".trials." in path.name:
            continue
        if path.stem not in registered:
            raise SystemExit(f"{path.name}: step {path.stem} has no heading in docs/EXPERIMENTS.md")
        for rid, r in pn.load_rows(f"results/{path.name}").items():
            if rid in rows:
                raise SystemExit(f"run_id {rid} appears twice ({path.name})")
            rows[rid] = r
    return rows


def env(r: dict) -> tuple:
    m = (r.get("config") or {}).get("meta") or {}
    return tuple(m.get(k) for k in ENV_KEYS)


def check_same_env(rows: dict[str, dict]) -> None:
    for group in SAME_ENV:
        envs = {env(rows[rid]) for rid in group}
        if len(envs) != 1 or None in next(iter(envs)):
            raise SystemExit(f"rows {group} were not scored in one recorded environment: {envs}")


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
    if kind == "count":
        return len(r)
    if kind == "nsum":
        return sum(x["n_configs_evaluated"] for x in r)
    if kind == "nenv":
        return len({env(x) for x in r})
    if kind in ("min", "max"):
        return (min if kind == "min" else max)(x["ppl"] for x in r)
    if kind == "meanlower":
        if len(r) % 2:
            raise ValueError("meanlower needs two equal groups")
        h = len(r) // 2
        return 100 * (1 - statistics.mean(x["ppl"] for x in r[h:]) / statistics.mean(x["ppl"] for x in r[:h]))
    if kind == "gapclosed":
        static, fp = r[0]["ppl"], r[1]["ppl"]
        return 100 * (static - statistics.mean(x["ppl"] for x in r[2:])) / (static - fp)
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
    check_same_env(rows)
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
    files = outputs(load_rows())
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
