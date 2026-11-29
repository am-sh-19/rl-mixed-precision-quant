"""Poster figures from results/runs.jsonl (owner: C, task C4).

python scripts/make_figures.py                 # real results only
python scripts/make_figures.py --allow-stub    # pipeline test; output is watermarked STUB
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rlmpq.eval.provenance import assert_one_environment
from rlmpq.results import load_results

INK, BODY, MUTED, GRID = "#1F1F1F", "#4F4F4F", "#8A8A8A", "#E6E6E3"
COLOR = {
    "rl_joint": "#E06C3B",
    "static": "#2a78d6",
    "rl_weight_only": "#1baf7a",
    "rl_act_only": "#1baf7a",
    "random": MUTED,
    "uniform_w4a4": INK,
}
LABEL = {
    "rl_joint": "Joint RL",
    "static": "Static saliency",
    "random": "Random valid",
    "rl_weight_only": "RL, weights only",
    "rl_act_only": "RL, activations only",
    "uniform_w4a4": "Uniform W4A4",
}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=BODY, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def pareto(rows, budget, out, stub):
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    style(ax)
    tr = [r for r in rows if r["budget_frac"] == budget and r["method"] == "random" and not r["is_final"]]
    if tr:
        ax.scatter(
            [r["exception_bytes"] / 2**20 for r in tr],
            [r["ppl"] for r in tr],
            s=14,
            color=MUTED,
            alpha=0.45,
            linewidths=0,
            label="Random trials",
        )
    for r in rows:
        if r["budget_frac"] != budget or not r["is_final"] or r["method"] == "uniform_w4a4":
            continue
        x, y = r["exception_bytes"] / 2**20, r["ppl"]
        ax.scatter(
            [x], [y], s=70, color=COLOR.get(r["method"], BODY), zorder=3, edgecolors="white", linewidths=1.5
        )
        ax.annotate(
            LABEL.get(r["method"], r["method"]),
            (x, y),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            color=INK,
            fontsize=9,
        )
    w4 = [r for r in rows if r["method"] == "uniform_w4a4" and r["is_final"]]
    if w4:
        ax.axhline(w4[0]["ppl"], color=MUTED, linewidth=1, linestyle="--")
        ax.text(ax.get_xlim()[0], w4[0]["ppl"], " Uniform W4A4", va="bottom", color=BODY, fontsize=8)
    ax.set_xlabel("FP16 exception memory (MiB)", color=BODY)
    ax.set_ylabel("WikiText-2 perplexity (lower is better)", color=BODY)
    ax.set_title(
        f"Perplexity vs. exception memory at a {budget:.0%} budget", color=INK, fontsize=11, loc="left"
    )
    if stub:
        fig.text(
            0.5,
            0.5,
            "STUB DATA",
            fontsize=48,
            color="#E06C3B",
            alpha=0.18,
            ha="center",
            va="center",
            rotation=20,
        )
    fig.tight_layout()
    fig.savefig(out)
    print("wrote", out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/runs.jsonl")
    p.add_argument("--out", default="poster/figures")
    p.add_argument("--allow-stub", action="store_true")
    p.add_argument(
        "--allow-mixed-env",
        action="store_true",
        help="plot quantized rows scored on different GPU types or batch sizes (their perplexities differ)",
    )
    a = p.parse_args()
    rows = load_results(a.results, allow_stub=a.allow_stub)
    if not rows:
        raise SystemExit("no results (stub rows are ignored unless --allow-stub)")
    if not a.allow_mixed_env:
        try:
            assert_one_environment(rows)
        except ValueError as e:
            raise SystemExit(f"{e}. Re-run them in one session, or pass --allow-mixed-env and say so.") from e
    Path(a.out).mkdir(parents=True, exist_ok=True)
    stub = any(r["evaluator"] == "stub" for r in rows)
    suffix = "_STUB" if stub else ""
    for b in sorted({r["budget_frac"] for r in rows}):
        pareto(rows, b, f"{a.out}/pareto_{int(b * 100)}pct{suffix}.png", stub)


if __name__ == "__main__":
    main()
