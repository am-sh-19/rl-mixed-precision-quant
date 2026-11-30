"""Poster figure for the A4 activation-path dissection, from committed rows, in the poster's colours.

    python scripts/poster_figures.py     # writes poster/figures/mechanism.pdf

Bars use the run_ids in poster_numbers.NUMBERS, so figure and text cite the same rows
(full validation, 1 deterministic run each). The other poster figures (F1-F4) come from
make_figures.py and the method diagrams from poster/figures/*.tex.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import poster_numbers as pn  # noqa: E402

INK, BODY, MUTED, ACCENT = "#1F1F1F", "#4F4F4F", "#8A8A8A", "#E06C3B"

# (label, macro, colour); the first bar is the full mechanism, the rest remove one part of it
BARS = (
    ("per token,\nexact,\nout of scale", "TopkHalfValPpl", ACCENT),
    ("exact\nonly", "ExactOnlyHalfValPpl", MUTED),
    ("out of\nscale\nonly", "ScaleOnlyHalfValPpl", MUTED),
    ("same\nchannels,\nall tokens", "StaticHalfValPpl", MUTED),
)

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


def ppl(rows: dict, macro: str) -> float:
    return pn.value(*pn.NUMBERS[macro][:2], rows)


def mechanism_figure(rows: dict, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    vals = [ppl(rows, m) for _, m, _ in BARS]
    bars = ax.bar([b[0] for b in BARS], vals, color=[b[2] for b in BARS], width=0.65)
    for bar, v in zip(bars, vals, strict=True):
        ax.annotate(
            f"{v:,.1f}" if v < 100 else f"{v:,.0f}",
            (bar.get_x() + bar.get_width() / 2, v),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=INK,
            fontsize=12,
        )
    for macro, label in (("FpValPpl", " FP16"), ("WFourAFourValPpl", " W4A4,\n no protection")):
        y = ppl(rows, macro)
        ax.axhline(y, color=MUTED, lw=1, ls=":")
        ax.text(1.0, y, label, color=MUTED, va="center", transform=ax.get_yaxis_transform())
    ax.set_yscale("log")
    ax.minorticks_off()
    ticks = [t for t in (10, 30, 100, 300, 1000, 3000, 10000) if t <= max(vals) * 2]
    ax.set_yticks(ticks, [f"{t:,}" for t in ticks])
    ax.set_ylim(min(vals) * 0.6, max(vals) * 2.2)
    ax.set_ylabel("val perplexity")
    ax.tick_params(axis="x", length=0)
    fig.tight_layout()
    fig.savefig(out)


def main() -> None:
    out = pn.ROOT / "poster/figures"
    out.mkdir(exist_ok=True)
    mechanism_figure(pn.load_rows(), out / "mechanism.pdf")
    print(f"wrote {out / 'mechanism.pdf'}")


if __name__ == "__main__":
    main()
