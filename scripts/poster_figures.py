"""Poster HellaSwag chart from committed rows, in the poster's colours.

    python scripts/poster_figures.py     # writes poster/figures/hellaswag.pdf

Bars use committed run_ids, the same rows poster_numbers.NUMBERS cites in the text (zero-shot
acc_norm, full validation split, one T4 session). The other poster figures (F1-F4) come from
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

INK, BODY, MUTED, ACCENT, BLUE = "#1F1F1F", "#4F4F4F", "#8A8A8A", "#F59C1E", "#1A86A8"
GREEN = "#7FA82E"  # RL v2, as in F3
CHANCE = 25.0  # four endings per question

# (label, run_id, colour), top to bottom; as in F3: RL orange, fixed allocations blue, references grey
BARS = (
    ("FP16", "1766273a", MUTED),
    ("RL v1, best of 3 seeds", "345110f3", ACCENT),
    ("RL v2, 1 seed, preliminary", "078d1a9c", GREEN),
    ("Uniform split", "a30c563c", BLUE),
    ("Static saliency", "e44735a5", BLUE),
    ("W4A4, no protection", "420c4cbf", MUTED),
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


def hellaswag_figure(rows: dict, out: Path) -> None:
    accs = [pn.value("hs", (rid,), rows) for _, rid, _ in BARS]
    errs = [pn.value("hsse", (rid,), rows) for _, rid, _ in BARS]
    ys = list(range(len(BARS)))[::-1]
    fig, ax = plt.subplots(figsize=(0.65 * 6.6, 0.65 * 5.6))  # small canvas, so the text prints larger
    ax.barh(ys, accs, xerr=errs, color=[b[2] for b in BARS], height=0.62, capsize=3)
    for y, a in zip(ys, accs, strict=True):
        ax.text(a + 2.2, y, f"{a:.1f}%", va="center", color=INK, fontsize=12)
    ax.axvline(CHANCE, color=BODY, lw=1, ls=":")
    ax.text(CHANCE, len(BARS) - 0.45, " chance (25%)", color=BODY, va="bottom", fontsize=11)
    ax.set_yticks(ys, [b[0] for b in BARS])
    for label, (_, _, colour) in zip(ax.get_yticklabels(), BARS, strict=True):  # RL rows in bar colour
        if colour in (ACCENT, GREEN):
            label.set_color(colour)
    ax.set_xlim(0, 72)
    ax.set_ylim(-0.6, len(BARS) - 0.1)
    ax.set_xlabel("HellaSwag accuracy (%)")
    fig.suptitle("Zero-shot accuracy by setup", x=0.02, ha="left", color=INK, fontsize=15, fontweight="bold")
    ax.tick_params(axis="y", length=0)
    # no colour key: every bar is named on the axis
    fig.tight_layout()
    # tight bbox keeps the value labels; transparent so it sits on the poster panel
    fig.savefig(out, transparent=True, bbox_inches="tight", pad_inches=0.05)


def main() -> None:
    out = pn.ROOT / "poster/figures"
    out.mkdir(exist_ok=True)
    hellaswag_figure(pn.load_rows(), out / "hellaswag.pdf")
    print(f"wrote {out / 'hellaswag.pdf'}")


if __name__ == "__main__":
    main()
