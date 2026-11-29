"""Poster figures from committed rows (results/final_*.jsonl), in the poster's colours.

    python scripts/poster_figures.py     # writes poster/figures/{context,bits,budget,mechanism}.pdf

Run ids come from poster_numbers.NUMBERS, so every bar traces to the same rows as the text.
These are diagnostics on validation (uniform allocations, 1 deterministic run each); the RL
comparison figure is C4 (make_figures.py).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import poster_numbers as pn  # noqa: E402

INK, BODY, MUTED, ACCENT, BLUE = "#1F1F1F", "#4F4F4F", "#8A8A8A", "#E06C3B", "#2F6DB5"
SPLIT_COLOUR = {"both": BLUE, "activations": ACCENT, "weights": MUTED}
CONTEXTS = (128, 256, 512, 1024, 2048, 4096, 8192)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 13,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": BODY,
        "xtick.color": BODY,
        "ytick.color": BODY,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def ppl(rows, macro):
    return pn.value(*pn.NUMBERS[macro][:2], rows)


def split_kind(meta) -> str:
    if meta["weight_frac"] and meta["act_frac"]:
        return "both"
    return "activations" if meta["act_frac"] else "weights"


def context_figure(rows, out):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for budget, style, label in ((0.05, "-", "5% budget"), (0.10, "--", "10% budget")):
        best = [pn.best_uniform(rows, t, budget) for t in CONTEXTS]
        y = [r["ppl"] for r in best]
        ax.plot(CONTEXTS, y, style, color=INK if budget == 0.05 else MUTED, lw=2.2, zorder=1)
        for t, r in zip(CONTEXTS, best, strict=True):
            kind = split_kind(r["config"]["meta"])
            ax.scatter(t, r["ppl"], s=150, color=SPLIT_COLOUR[kind], zorder=2, edgecolor="white")
        ax.plot([], [], style, color=INK if budget == 0.05 else MUTED, lw=2.2, label=label)
    ax.axhline(ppl(rows, "FpValPpl"), color=MUTED, lw=1, ls=":")
    ax.text(CONTEXTS[-1], ppl(rows, "FpValPpl") * 1.04, "FP16", color=MUTED, ha="right", va="bottom")
    ax.axhline(ppl(rows, "WFourAFourValPpl"), color=MUTED, lw=1, ls=":")
    ax.text(
        CONTEXTS[-1],
        ppl(rows, "WFourAFourValPpl") * 1.04,
        "W4A4, no protection",
        color=MUTED,
        ha="right",
        va="bottom",
    )
    ax.set(
        xscale="log",
        yscale="log",
        xlabel="context length charged for activation outliers (tokens)",
        ylabel="WikiText-2 val perplexity\n(best uniform split that fits)",
    )
    ax.set_xticks(CONTEXTS, [f"{t:,}" for t in CONTEXTS])
    ax.set_yticks([10, 20, 50, 100, 200], ["10", "20", "50", "100", "200"])
    ax.minorticks_off()
    for kind, c in SPLIT_COLOUR.items():
        ax.scatter(
            [],
            [],
            s=150,
            color=c,
            label={
                "both": "weights + activations",
                "activations": "activations only",
                "weights": "weights only",
            }[kind],
        )
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.9), alignment="left")
    fig.tight_layout()
    fig.savefig(out)


def bars(rows, items, out, ylabel, log, ref=None, figsize=(6, 4.2)):
    fig, ax = plt.subplots(figsize=figsize)
    labels = [i[0] for i in items]
    vals = [ppl(rows, i[1]) for i in items]
    colours = [i[2] for i in items]
    bars_ = ax.bar(labels, vals, color=colours, width=0.65)
    for b, v, i in zip(bars_, vals, items, strict=True):
        note = f"{v:,.1f}" if v < 100 else f"{v:,.0f}"
        if len(i) > 3:
            note += f"\n{pn.value(*pn.NUMBERS[i[3]][:2], rows):.1f} MiB"
        ax.annotate(
            note,
            (b.get_x() + b.get_width() / 2, v),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=INK,
            fontsize=12,
        )
    if ref:
        ax.axhline(ppl(rows, ref), color=MUTED, lw=1, ls=":")
        ax.text(
            1.0,
            ppl(rows, ref),
            " FP16",
            color=MUTED,
            ha="left",
            va="center",
            transform=ax.get_yaxis_transform(),
        )
    if log:
        ax.set_yscale("log")
        ax.minorticks_off()
        ticks = [t for t in (1, 3, 10, 30, 100, 300, 1000, 3000, 10000) if t <= max(vals) * 2]
        ax.set_yticks(ticks, [f"{t:,}" for t in ticks])
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=min(vals) * 0.6 if log else 0, top=max(vals) * (2.2 if log else 1.25))
    ax.tick_params(axis="x", length=0)
    fig.tight_layout()
    fig.savefig(out)


def main() -> None:
    rows = pn.load_rows()
    out = pn.ROOT / "poster/figures"
    out.mkdir(exist_ok=True)
    context_figure(rows, out / "context.pdf")
    bars(
        rows,
        [
            ("FP16", "FpValPpl", MUTED),
            ("W4A16", "WFourASixteenValPpl", MUTED),
            ("W16A4", "WSixteenAFourValPpl", ACCENT),
            ("W4A4", "WFourAFourValPpl", ACCENT),
        ],
        out / "bits.pdf",
        "val perplexity",
        log=True,
        figsize=(6, 3.6),
    )
    bars(
        rows,
        [
            ("none", "NoneSubPpl", MUTED),
            ("0.5%\nweights", "WeightHalfSubPpl", MUTED, "WeightHalfMiB"),
            ("0.5%\nactivations", "ActHalfSubPpl", ACCENT, "ActHalfMiB"),
            ("both", "BothHalfSubPpl", BLUE, "BothHalfMiB"),
        ],
        out / "budget.pdf",
        "val-subset perplexity",
        log=True,
        ref="FpSubPpl",
    )
    bars(
        rows,
        [
            ("per token,\nexact,\nout of scale", "TopkHalfValPpl", ACCENT),
            ("exact\nonly", "ExactOnlyHalfValPpl", MUTED),
            ("out of\nscale only", "ScaleOnlyHalfValPpl", MUTED),
            ("same channels\nevery token", "StaticHalfValPpl", MUTED),
        ],
        out / "mechanism.pdf",
        "val perplexity",
        log=True,
        ref="FpValPpl",
    )
    print(f"wrote 4 figures to {out}")


if __name__ == "__main__":
    main()
