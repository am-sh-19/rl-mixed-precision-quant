"""README results block for B10 (RL v3 around the budget-filling uniform split), straight from committed rows.

    python scripts/b10_table.py                   # print the block
    python scripts/b10_table.py --check README.md  # exit 1 if README's block differs from the rows

Every number in the block is computed here from results/B9.2.jsonl, B9.3.jsonl, B10.1.jsonl, B10.2.jsonl,
B10.3.jsonl and B10.4.jsonl, and the B10.1 trial logs. The README holds the block between the two markers
below; edit this script, not the README, to change it.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

from b9_table import MIB, readme_block
from rlmpq.eval.perplexity import VAL_SUBSET_WINDOWS
from rlmpq.results import load_results
from score_test import find_val_row
from window_intervals import BLOCK, as_ratio, checked_rows, paired_gap

BEGIN, END = "<!-- b10-table:begin (scripts/b10_table.py) -->", "<!-- b10-table:end -->"
SEARCHED = (  # (method, label)
    ("rl_anchored_fine", "RL policy, finer choices per block"),
    ("random_anchored_fine", "Random search, same choices per block"),
)


def _by_seed(rows: list[dict], method: str) -> list[dict]:
    return sorted((r for r in rows if r["method"] == method), key=lambda r: r["seed"])


def _ppls(rows: list[dict]) -> str:
    return " / ".join(f"{r['ppl']:.3f}" for r in rows)


def _ids(rows: list[dict]) -> str:
    return ", ".join(f"`{r['run_id']}` ({r['config']['meta']['exp_id']})" for r in rows)


def _ranks(x: list[float]) -> np.ndarray:
    return np.argsort(np.argsort(x)).astype(float)


def render(results: str | Path = "results", committed_only: bool = True) -> str:
    res = Path(results)
    rows = lambda step: load_results(res / f"{step}.jsonl")  # noqa: E731
    uni_test = next(r for r in rows("B9.3") if r["split"] == "test")
    uni_val = find_val_row(uni_test["config"]["meta"]["selected_from"], res, committed_only)
    rl2 = [r for r in rows("B9.2") if r["method"] == "rl_anchored"]
    test = {m: _by_seed(rows("B10.3"), m) for m, _ in SEARCHED}
    val = {
        m: [find_val_row(r["config"]["meta"]["selected_from"], res, committed_only) for r in test[m]]
        for m, _ in SEARCHED
    }
    longer = _by_seed(rows("B10.2"), "rl_anchored_fine")
    win = {r["config"]["meta"]["selected_from"]: r for r in checked_rows(rows("B10.4"))}
    w_uni = np.asarray(win[uni_val["run_id"]]["window_nll"])
    tpw = uni_test["config"]["meta"]["n_tokens"] // uni_test["config"]["meta"]["n_windows"]

    def held_out(pick: dict) -> tuple[float, float, float]:
        """Pick minus uniform on the validation windows outside the quick slice, as % perplexity."""
        w = np.asarray(win[pick["run_id"]]["window_nll"])
        mean, lo, hi = paired_gap(w[VAL_SUBSET_WINDOWS:], w_uni[VAL_SUBSET_WINDOWS:])
        return tuple(100 * as_ratio(v, tpw) for v in (mean, lo, hi))

    U = uni_test["ppl"]
    delta = max(r["ppl"] for r in rl2) - min(r["ppl"] for r in rl2)
    a = uni_test["config"]["allocs"][0]
    n_uni = uni_test["n_configs_evaluated"]
    out = [
        BEGIN,
        "",
        "| Method | Test perplexity by seed (0 / 1 / 2) | Validation perplexity by seed "
        "| Held-out validation windows: perplexity change against the uniform split (positive = worse), "
        "95% interval "
        "| FP16 exceptions used (MiB) | Configurations evaluated per run |",
        "|---|---|---|---|---|---|",
        f"| Uniform split, {a['weight_frac']:.2%} weights + {a['act_frac']:.2%} activations in every block "
        f"| {U:.3f} | {uni_val['ppl']:.3f} | (reference) "
        f"| {uni_test['exception_bytes'] / MIB:.2f} | {n_uni} |",
    ]
    for m, label in SEARCHED:
        gaps = " / ".join(f"{g[0]:+.2f}% [{g[1]:+.2f}, {g[2]:+.2f}]" for g in map(held_out, val[m]))
        mib = sorted(r["exception_bytes"] / MIB for r in test[m])
        evals = sorted({r["n_configs_evaluated"] for r in test[m]})
        out.append(
            f"| {label} | {_ppls(test[m])} | {_ppls(val[m])} | {gaps} "
            f"| {mib[0]:.2f} to {mib[-1]:.2f} | {n_uni} + {', '.join(map(str, evals))} |"
        )

    rl, rnd = test["rl_anchored_fine"], test["random_anchored_fine"]
    best_rl = min(r["ppl"] for r in rl)
    rl_gaps = [held_out(v) for v in val["rl_anchored_fine"]]
    uni_wins = best_rl >= U and all(g[1] > 0 for g in rl_gaps)
    learning = max(r["ppl"] for r in rl) < min(r["ppl"] for r in rnd)

    # what the searches selected on: the quick slice, the first VAL_SUBSET_WINDOWS validation windows
    def quick(r: dict) -> float:
        return math.exp(sum(r["window_nll"][:VAL_SUBSET_WINDOWS]) / (VAL_SUBSET_WINDOWS * tpw))

    def rest(r: dict) -> float:
        n = len(r["window_nll"]) - VAL_SUBSET_WINDOWS
        return math.exp(sum(r["window_nll"][VAL_SUBSET_WINDOWS:]) / (n * tpw))

    cfgs = list(win.values())
    picks = [win[v["run_id"]] for m, _ in SEARCHED for v in val[m]]
    rho = float(np.corrcoef(_ranks([quick(r) for r in cfgs]), _ranks([rest(r) for r in cfgs]))[0, 1])
    noise = []
    for p in picks:
        d = np.asarray(p["window_nll"][:VAL_SUBSET_WINDOWS]) - w_uni[:VAL_SUBSET_WINDOWS]
        noise.append(100 * as_ratio(d.std(ddof=1) / math.sqrt(VAL_SUBSET_WINDOWS), tpw))
    curves = {}
    for m, _ in SEARCHED:
        for v in val[m]:
            trial = [
                r["ppl"]
                for r in load_results(res / f"{v['config']['meta']['exp_id']}.trials.jsonl")
                if r["split"] == "val_subset"
            ]
            curves.setdefault(m, []).append((np.mean(trial[:50]), np.mean(trial[-50:])))
    span = lambda xs: f"{min(xs):.2f} to {max(xs):.2f}"  # noqa: E731
    q_uni = quick(win[uni_val["run_id"]])
    all_gaps = [held_out(v) for m, _ in SEARCHED for v in val[m]]
    n_quick_better = sum(quick(p) < q_uni for p in picks)
    k = len(picks) - n_quick_better
    others = "the other search" if k == 1 else f"the other {k} searches"
    n_worse, n_clearly = sum(g[0] > 0 for g in all_gaps), sum(g[1] > 0 for g in all_gaps)

    out += [
        "",
        "- The decision rule was registered before the runs: the RL policy wins if all three seeds score "
        f"below "
        f"{U:.3f} − {delta:.3f} = {U - delta:.3f} on test (the uniform split minus the RL v2 seed spread); "
        f"the uniform split wins if the best RL seed is at or above {U:.3f}. "
        f"Best RL seed: {best_rl:.3f}. **{'Uniform split wins' if best_rl >= U else 'Not a uniform win'}.**",
        "- The amended rule was added after two RL validation scores were seen and before any test score: "
        f"a win also needs every held-out interval to exclude zero. "
        f"**{'Uniform split still wins' if uni_wins else 'Tie under the amended rule'}.** "
        "Both RL validation scores seen were worse than the uniform split's, so the amendment could only "
        "turn a uniform win into a tie: it could not favour the reported outcome.",
        f"- With the same choices available to both methods, "
        f"{'every RL seed beats every random seed on test' if learning else 'RL does not beat random search'}"
        f" (best random seed {min(r['ppl'] for r in rnd):.3f}).",
        "- With 600 evaluations instead of 300 (B10.2, validation only), the RL scores are "
        + " / ".join(f"{r['ppl']:.3f}" for r in longer)
        + ".",
        f"- RL learned the quick slice: mean quick-slice perplexity of its first 50 evaluations "
        f"{span([c[0] for c in curves['rl_anchored_fine']])}, of its last 50 "
        f"{span([c[1] for c in curves['rl_anchored_fine']])}; random search "
        f"{span([c[0] for c in curves['random_anchored_fine']])} and "
        f"{span([c[1] for c in curves['random_anchored_fine']])}. The uniform split scores "
        f"{q_uni:.3f} there.",
        f"- {n_quick_better} of the {len(picks)} picks scored better than the uniform split on the quick "
        f"slice ({others} never found one that did). {n_worse} of {len(picks)} scored worse on the "
        f"held-out windows, {n_clearly} of them by more than the noise (interval above zero).",
        "- The quick slice is too noisy to rank these configurations: comparing a pick with the uniform "
        f"split on its {VAL_SUBSET_WINDOWS} windows has a standard error of {min(noise):.2f}% to "
        f"{max(noise):.2f}%, about the size of the differences searched for. Across the {len(cfgs)} "
        "configurations rescored in B10.4, the quick-slice and held-out rankings are unrelated "
        f"(rank correlation {rho:+.2f}; nine close configurations, so weak evidence on its own).",
        f"- The intervals use {len(w_uni) - VAL_SUBSET_WINDOWS} validation windows "
        f"that no search selected on, resampled in blocks of {BLOCK} consecutive windows; test cannot be "
        "rescored, so they provide validation evidence rather than intervals on the test gap.",
        "",
        "Rows (`run_id`; the validation row each test row scores is in its `selected_from`):",
        "",
        f"- Uniform split: `{uni_test['run_id']}` (B9.3-03), validation `{uni_val['run_id']}` (B9.3-02)",
    ]
    for m, label in SEARCHED:
        out.append(f"- {label}: {_ids(test[m])}")
    out.append(f"- RL policy at 600 evaluations: {_ids(longer)}")
    out.append("- Per-window rescoring: `results/B10.4.jsonl` (B10.4-01 to B10.4-09)")
    out += ["", END]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", metavar="README", default=None, help="compare against this file's block")
    p.add_argument("--write", metavar="README", default=None, help="replace this file's block")
    a = p.parse_args(argv)
    block = render()
    if a.check:
        if readme_block(Path(a.check).read_text(), BEGIN, END) != block:
            sys.exit(f"{a.check}: B10 block differs from the rows; run b10_table.py --write {a.check}")
        print(f"{a.check}: B10 block matches the committed rows")
    elif a.write:
        path = Path(a.write)
        text = path.read_text()
        path.write_text(text.replace(readme_block(text, BEGIN, END), block))
    else:
        print(block)


if __name__ == "__main__":
    main()
