"""README results block for B9 (frozen RL v2 against matched random search), straight from committed rows.

    python scripts/b9_table.py                  # print the block
    python scripts/b9_table.py --check README.md  # exit 1 if README's block differs from the rows

Every number in the block is computed here from results/B9.2.jsonl and results/B9.3.jsonl (test), the
validation rows each test row was selected from, results/B8.*.jsonl (tuning cost) and the fp16 reference
rows. The README holds the block between the two markers below; edit this script, not the README.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

from rlmpq.config import TINYLLAMA
from rlmpq.eval.provenance import fp16_reference
from rlmpq.memory import budget_bytes
from rlmpq.results import load_results
from score_test import find_val_row

BEGIN, END = "<!-- b9-table:begin (scripts/b9_table.py) -->", "<!-- b9-table:end -->"
MIB = 2**20
SEARCHED = ("rl_anchored", "random_anchored", "uniform_fill")
ROWS = (  # (method in the rows, label in the table)
    ("uniform_fill", "Uniform split that fills the budget (same in every block)"),
    ("rl_anchored", "RL policy, settings frozen after tuning"),
    ("random_anchored", "Random search, same choices per block"),
    ("static", "Static saliency allocation"),
    ("uniform_w4a4", "Uniform W4A4, no exceptions"),
)


def _rows(results: Path, committed_only: bool) -> tuple[dict, dict, list[dict]]:
    """Test rows by method (sorted by seed), the committed val row each was selected from, and B8 RL rows."""
    test: dict[str, list[dict]] = {}
    for step in ("B9.2", "B9.3"):
        for r in load_results(results / f"{step}.jsonl"):
            if r["split"] == "test":
                test.setdefault(r["method"], []).append(r)
    for rows in test.values():
        rows.sort(key=lambda r: r["seed"])
    sources = {r["config"]["meta"]["selected_from"] for rows in test.values() for r in rows}
    val = {rid: find_val_row(rid, results, committed_only=committed_only) for rid in sources}
    tuning = [
        r
        for p in sorted(results.glob("B8.*.jsonl"))
        if not p.name.endswith(".trials.jsonl")
        for r in load_results(p)
        if r["method"] == "rl_anchored" and r.get("is_final") and r.get("split") == "val"
    ]
    return test, val, tuning


def render(results: str | Path = "results", committed_only: bool = True) -> str:
    test, val, tuning = _rows(Path(results), committed_only)
    mean = lambda rows: statistics.mean(r["ppl"] for r in rows)  # noqa: E731
    src = {m: [val[r["config"]["meta"]["selected_from"]] for r in rows] for m, rows in test.items()}
    budget = budget_bytes(TINYLLAMA, 0.05) / MIB
    fp16_test, fp16_val = fp16_reference("test"), fp16_reference("val")

    out = [
        BEGIN,
        "",
        "| Method | Test perplexity by seed (0 / 1 / 2) | Test mean | Validation mean "
        f"| FP16 exceptions used (MiB; budget {budget:.2f}) | Configurations evaluated per run |",
        "|---|---|---|---|---|---|",
    ]
    for method, label in ROWS:
        rows = test[method]
        mib = sorted(r["exception_bytes"] / MIB for r in rows)
        evals = {r["n_configs_evaluated"] for r in rows}
        by_seed = " / ".join(f"{r['ppl']:.3f}" for r in rows)
        out.append(
            f"| {label} | {by_seed} | "
            f"{mean(rows):.3f} | {mean(src[method]):.3f} | "
            f"{mib[0]:.2f}" + (f" to {mib[-1]:.2f}" if mib[-1] - mib[0] >= 0.005 else "") + " | "
            f"{', '.join(str(e) for e in sorted(evals)) if method in SEARCHED else '1 (no search)'} |"
        )
    out.append(
        f"| FP16, no quantization (reference) | {fp16_test['ppl']:.3f} | | {fp16_val['ppl']:.3f} | | |"
    )

    rl, rnd, static = test["rl_anchored"], test["random_anchored"], test["static"][0]["ppl"]
    uni = test["uniform_fill"][0]
    held_out = [r for r in rl if r["config"]["meta"].get("selected_from_exp_id", "").startswith("B9")]
    gap = static - fp16_test["ppl"]
    out += [
        "",
        f"- Uniform split that fills the budget: {uni['config']['allocs'][0]['weight_frac']:.2%} weights and "
        f"{uni['config']['allocs'][0]['act_frac']:.2%} activations in every block, chosen from "
        f"{uni['n_configs_evaluated']} uniform splits. Test {uni['ppl']:.3f}, below every RL seed "
        f"(best {min(r['ppl'] for r in rl):.3f}).",
        f"- The test-mean difference between random search and RL is {mean(rnd) - mean(rl):.3f} "
        f"(validation: {mean(src['random_anchored']) - mean(src['rl_anchored']):.3f}). "
        f"Worst RL seed {max(r['ppl'] for r in rl):.3f}, best random seed {min(r['ppl'] for r in rnd):.3f}.",
        f"- RL seeds not used to choose the settings ({', '.join(str(r['seed']) for r in held_out)}): "
        f"test mean {mean(held_out):.3f}.",
        f"- Share of the static-to-FP16 test gap closed: RL {(static - mean(rl)) / gap:.0%}, "
        f"random search {(static - mean(rnd)) / gap:.0%}.",
        f"- Tuning before the settings were frozen (B8): {len(tuning)} RL runs, "
        f"{sum(r['n_configs_evaluated'] for r in tuning)} configurations evaluated in total.",
        "- Best quick-slice perplexity found by each search (the score it selects on): RL "
        + " / ".join(f"{r['config']['meta']['best_val_subset_ppl']:.3f}" for r in src["rl_anchored"])
        + "; random search pooled over its 3 runs ("
        + f"{sum(r['n_configs_evaluated'] for r in src['random_anchored'])} configurations): "
        + f"{min(r['config']['meta']['best_val_subset_ppl'] for r in src['random_anchored']):.3f}.",
        "",
        "Rows (`run_id`; the validation row each test row scores is in its `selected_from`):",
        "",
    ]
    for method, label in ROWS:
        ids = ", ".join(f"`{r['run_id']}` ({r['config']['meta']['exp_id']})" for r in test[method])
        out.append(f"- {label}: {ids}")
    out += [f"- FP16: `{fp16_test['run_id']}` (test), `{fp16_val['run_id']}` (validation)", "", END]
    return "\n".join(out)


def readme_block(text: str, begin: str = BEGIN, end: str = END) -> str:
    """The README text from `begin` to `end` inclusive."""
    i, j = text.index(begin), text.index(end) + len(end)
    return text[i:j]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", metavar="README", default=None, help="compare against this file's block")
    p.add_argument("--write", metavar="README", default=None, help="replace this file's block")
    a = p.parse_args(argv)
    block = render()
    if a.check:
        if readme_block(Path(a.check).read_text()) != block:
            sys.exit(f"{a.check}: B9 block differs from the rows; run b9_table.py --write {a.check}")
        print(f"{a.check}: B9 block matches the committed rows")
    elif a.write:
        path = Path(a.write)
        text = path.read_text()
        path.write_text(text.replace(readme_block(text), block))
    else:
        print(block)


if __name__ == "__main__":
    main()
