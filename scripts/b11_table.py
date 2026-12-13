"""README results block for Qwen2.5-7B at 2.5% (B11, with B14.1 held-out intervals), from committed rows.

    python scripts/b11_table.py                   # print the block
    python scripts/b11_table.py --check README.md  # exit 1 if README's block differs from the rows
    python scripts/b11_table.py --write README.md  # replace README's block

Rows are the ones the report cites, by run_id (scripts/paper_numbers.py); every B14.1 row must reproduce its
source's validation score. The README holds the block between the two markers below; edit this script, not
the README, to change it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import paper_numbers as pnum
from b9_table import MIB, readme_block

BEGIN, END = "<!-- b11-table:begin (scripts/b11_table.py) -->", "<!-- b11-table:end -->"
QW_FP_VAL = "68cb6ff9"  # B11.1-01: BF16 on full validation (the test row has no selected_from)


def render() -> str:
    rows = pnum.load_rows()
    uni_win = rows[pnum.QW_UNI_WIN]

    def held(win: str, val: str) -> str:
        w = rows[win]
        if w["config"]["meta"]["selected_from"] != val or abs(w["ppl"] / rows[val]["ppl"] - 1) > 1e-9:
            raise SystemExit(f"{win} does not reproduce {val}")
        g, lo, hi = pnum.held_out_gap(w, uni_win)
        return f"{g:+.2f}% [{lo:+.2f}, {hi:+.2f}]"

    def mib(ids) -> str:
        m = [rows[i]["exception_bytes"] / MIB for i in ids]
        return f"{m[0]:.1f}" if len(m) == 1 else f"{min(m):.1f} to {max(m):.1f}"

    def ppl(ids) -> str:
        return " / ".join(f"{rows[i]['ppl']:.3f}" for i in ids)

    uni_test, n_uni = rows[pnum.QW_UNI_TEST], rows[pnum.QW_UNI_TEST]["n_configs_evaluated"]
    n_search = int(pnum.value("nall", pnum.QW_RL_TEST + pnum.QW_RAND_TEST, rows))
    u = uni_test["ppl"]
    rl = [rows[i]["ppl"] for i in pnum.QW_RL_TEST]
    rand = [rows[i]["ppl"] for i in pnum.QW_RAND_TEST]
    thresh = pnum.value("rulethresh", (pnum.QW_UNI_TEST, *pnum.QW_RL_TEST), rows)
    rl_gaps = [pnum.held_out_gap(rows[w], uni_win) for w in pnum.QW_RL_WIN]
    rand_gaps = [pnum.held_out_gap(rows[w], uni_win) for w in pnum.QW_RAND_WIN]
    n_held = len(uni_win["window_nll"]) - pnum.VAL_SUBSET_WINDOWS
    budget = pnum.accounting()["QwBudgetMiB"][0]
    if not (min(rl) >= u or all(x < thresh for x in rl)):
        verdict = "tie"
    else:
        raise SystemExit("the B11 outcome changed; revise the README text in b11_table.py")
    rl_below = sum(g[2] < 0 for g in rl_gaps)
    fp_val = rows[QW_FP_VAL]
    assert (fp_val["method"], fp_val["split"]) == ("fp16", "val")
    assert fp_val["config"]["model"] == "Qwen/Qwen2.5-7B"

    w4a4_val = rows[rows[pnum.QW_W4A4_TEST]["config"]["meta"]["selected_from"]]["ppl"]

    def val_of(test_id: str) -> str:
        return f"{rows[rows[test_id]['config']['meta']['selected_from']]['ppl']:,.3f}"

    # the fixed wording below holds only for these outcomes; revise the text if a guard fails
    if not (max(rl) < u and min(rl) >= thresh and max(rl) > min(rand) and rl_below < 3):
        raise SystemExit("the B11/B14.1 outcome changed; revise the README text in b11_table.py")
    if not all(g[0] < 0 for g in rl_gaps + rand_gaps):
        raise SystemExit("a searched pick is no longer below the uniform split on held-out windows")
    q = pnum
    head = (
        "| Method | Test perplexity by seed (0 / 1 / 2) | Validation perplexity by seed "
        "| Held-out validation windows: perplexity change against the uniform split (positive = worse), "
        f"95% interval | BF16 exceptions used (MiB; budget {budget:.1f}) | Configurations evaluated per run |"
    )
    rl_held = " / ".join(held(w, v) for w, v in zip(q.QW_RL_WIN, q.QW_RL_VAL, strict=True))
    rand_held = " / ".join(held(w, v) for w, v in zip(q.QW_RAND_WIN, q.QW_RAND_VAL, strict=True))
    evals = f"{n_uni} + {n_search}"
    rand_below = sum(g[2] < 0 for g in rand_gaps)
    largest = min(g[0] for g in rl_gaps + rand_gaps)
    ids = lambda xs: ", ".join(f"`{i}`" for i in xs)  # noqa: E731
    out = [
        BEGIN,
        "",
        head,
        "|---|---|---|---|---|---|",
        f"| Uniform split that fills the budget (same in every block) | {u:.3f} "
        f"| {rows[q.QW_UNI_VAL]['ppl']:.3f} | (reference) | {mib([q.QW_UNI_TEST])} | {n_uni} |",
        f"| RL policy, finer choices per block | {ppl(q.QW_RL_TEST)} | {ppl(q.QW_RL_VAL)} "
        f"| {rl_held} | {mib(q.QW_RL_TEST)} | {evals} |",
        f"| Random search, same choices per block | {ppl(q.QW_RAND_TEST)} | {ppl(q.QW_RAND_VAL)} "
        f"| {rand_held} | {mib(q.QW_RAND_TEST)} | {evals} |",
        f"| Static saliency allocation | {rows[q.QW_STATIC_TEST]['ppl']:.3f} | {val_of(q.QW_STATIC_TEST)} | "
        f"| {mib([q.QW_STATIC_TEST])} | 1 (no search) |",
        f"| Uniform W4A4, no exceptions | {rows[q.QW_W4A4_TEST]['ppl']:,.0f} "
        f"| {w4a4_val:,.0f} | | 0.0 | 1 (no search) |",
        f"| BF16, no quantization (reference) | {rows[q.QW_FP_TEST]['ppl']:.3f} "
        f"| {fp_val['ppl']:.3f} | | | |",
        "",
        f"- Test rule, registered before the runs: RL wins if all three seeds score below {thresh:.3f} "
        f"on test (the uniform split's {u:.3f} minus the larger of 1% and the RL seed spread); the "
        f"uniform split wins if the best RL seed is at or above {u:.3f}. All three RL seeds are below "
        f"the uniform split, but none below {thresh:.3f}, so the result is a **{verdict}**.",
        f"- RL does not separate from random search on test: RL mean {sum(rl) / 3:.3f}, random mean "
        f"{sum(rand) / 3:.3f}; the worst RL seed ({max(rl):.3f}) is above the best random seed "
        f"({min(rand):.3f}).",
        "- Held-out rule (B14.1), registered after the test scores and before any per-window loss: "
        f"RL's gain counts only if all three RL intervals lie below zero. {rl_below} of 3 do, so "
        f"**RL's gain is not established**. For random search, {rand_below} of 3 do.",
        "- Unlike TinyLlama in section 2, where all six picks were worse on held-out windows, every "
        f"searched pick has lower held-out perplexity than the uniform split; the largest improvement is "
        f"{largest:+.2f}%.",
        f"- The intervals use the {n_held} validation windows that no search selected on, resampled in "
        "blocks of 10 consecutive windows; each B14.1 rescoring reproduced its validation score exactly.",
        "",
        "Rows (`run_id`; the validation row each test row scores is in its `selected_from`):",
        "",
        f"- Uniform split: `{q.QW_UNI_TEST}` (test), `{q.QW_UNI_VAL}` (validation), "
        f"`{q.QW_UNI_WIN}` (windows)",
        f"- RL policy: test {ids(q.QW_RL_TEST)}; windows {ids(q.QW_RL_WIN)}",
        f"- Random search: test {ids(q.QW_RAND_TEST)}; windows {ids(q.QW_RAND_WIN)}",
        f"- Static saliency `{q.QW_STATIC_TEST}`, uniform W4A4 `{q.QW_W4A4_TEST}`, BF16 `{q.QW_FP_TEST}` "
        f"(test), `{QW_FP_VAL}` (validation)",
        "- Steps: B11.1 to B11.3 and B14.1 in `docs/EXPERIMENTS.md`",
        "",
        END,
    ]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", metavar="README", default=None, help="compare against this file's block")
    p.add_argument("--write", metavar="README", default=None, help="replace this file's block")
    a = p.parse_args(argv)
    block = render()
    if a.check:
        if readme_block(Path(a.check).read_text(), BEGIN, END) != block:
            sys.exit(f"{a.check}: B11 block differs from the rows; run b11_table.py --write {a.check}")
        print(f"{a.check}: B11 block matches the committed rows")
    elif a.write:
        path = Path(a.write)
        text = path.read_text()
        path.write_text(text.replace(readme_block(text, BEGIN, END), block))
    else:
        print(block)


if __name__ == "__main__":
    main()
