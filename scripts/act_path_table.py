"""Table of the A4 sweep, straight from results/final_act_path.jsonl (no torch needed).

    python scripts/act_path_table.py [--out results/final_act_path.jsonl] [--split val]

One line per (setting, selection, act_frac): perplexity (mean +- sd over seeds when there are several),
the exception bytes at memory.REF_TOKENS, whether that fits the 5% and 10% budgets, the same bytes at longer
contexts (the activation path is runtime memory, so its cost scales with tokens; the weight sidecar does not),
and the run_ids it comes from. Every number quoted for A4 should be read off this output.
"""

import argparse
import statistics
from collections import defaultdict

from rlmpq.config import TINYLLAMA, QuantConfig
from rlmpq.memory import REF_TOKENS, budget_bytes, exception_bytes
from rlmpq.results import load_results

MIB = 2**20
CONTEXTS = (4096, 32768)  # tokens, for the byte columns beyond REF_TOKENS


def bytes_at(row: dict, tokens: int) -> float:
    """Exception bytes of a row if the activation path held `tokens` tokens instead of REF_TOKENS."""
    weight = exception_bytes(QuantConfig.uniform(0.0, weight_frac=row["config"]["meta"]["weight_frac"]))
    return weight + (row["exception_bytes"] - weight) * tokens / REF_TOKENS


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="results/final_act_path.jsonl")
    p.add_argument("--split", default="val", choices=["val_subset", "val"])
    a = p.parse_args()
    groups = defaultdict(list)
    for r in load_results(a.out):
        if r["split"] == a.split:
            m = r["config"]["meta"]
            groups[(m["setting"], r["method"].removeprefix("act_path_"), m["act_frac"])].append(r)
    budgets = {f: budget_bytes(TINYLLAMA, f) / MIB for f in (0.05, 0.10)}
    print(
        f"split={a.split}; REF_TOKENS={REF_TOKENS}; budgets (MiB): "
        + ", ".join(f"{f:.0%} = {b:.1f}" for f, b in budgets.items())
    )
    head = f"{'setting':9} {'select':12} {'frac':>6} {'ppl':>16} {'MiB':>6} {'<=5%':>4} {'<=10%':>5}"
    print(head + "".join(f" {t:>6}tok" for t in CONTEXTS) + "  run_ids")
    for (setting, sel, frac), rows in sorted(groups.items()):
        ppls = [r["ppl"] for r in rows]
        spread = f"{ppls[0]:.2f}"
        if len(ppls) > 1:
            spread = f"{statistics.mean(ppls):.2f} +-{statistics.stdev(ppls):.2f}"
        mib = rows[0]["exception_bytes"] / MIB
        ctx = "".join(f" {bytes_at(rows[0], t) / MIB:9.1f}" for t in CONTEXTS)
        ids = ",".join(r["run_id"] for r in rows)
        fit = [("yes" if mib <= b else "NO") for b in budgets.values()]
        n = f" (n={len(ppls)})" if len(ppls) > 1 else ""
        line = f"{setting:9} {sel:12} {frac:6.4f} {spread:>16} {mib:6.1f} {fit[0]:>4} {fit[1]:>5}"
        print(line + f"{ctx}  {ids}{n}")


if __name__ == "__main__":
    main()
