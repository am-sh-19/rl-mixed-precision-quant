"""Poster figures F1-F4 from committed results/final_*.jsonl files (owner: C, task C4).

python scripts/make_figures.py                 # real results only
python scripts/make_figures.py --allow-stub    # pipeline test; output is watermarked STUB

F1 f1_precision_2x2   val ppl of FP16, W4A16, W16A4, W4A4
F2 f2_joint_grid      the 5x5 joint grid, budget frontiers, best feasible cells
F3 f3_methods_5pct    best feasible weight-only, activation-only and uniform joint cells at the first budget,
                      the random-channel control at the joint cell, and the final static / random / rl_* rows
                      of results/final_<method>.jsonl at that budget
F4 f4_accounting      joint vs activation-only gap at other reference contexts and with shared inputs

--paper writes the report's variants to paper/figures: F2-F4 at the 5% budget only (the one budget searched),
F3 with Random v2 (random_anchored, the matched control for RL v2) and no in-image title, and
F5 f5_allocations, the per-block (weight, activation) fractions each search method chose, and
F6 f6_heldout, each searched pick against the uniform split on held-out validation windows, with
95% intervals.

The joint grid is the one (GPU, batch size, torch, calibration draw) block of final_joint_grid.jsonl with all
25 cells on both splits; the reference rows come from their own final files, in the same environment when
they have it. Every cell is chosen on val_subset and shown on val. The latest row wins wherever the files
repeat a configuration (results.latest_row). Every plotted number and its run_id is printed.
"""

import argparse
import statistics
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, MultipleLocator, NullFormatter, NullLocator

from rlmpq.config import ACT_FRAC_GRID, BUDGETS, TINYLLAMA, WEIGHT_FRAC_GRID, QuantConfig
from rlmpq.eval.provenance import assert_one_environment, row_env
from rlmpq.joint_grid import METHOD, MIB, RECOST_TOKENS, best_cells, best_feasible, blocks, grid_cells
from rlmpq.memory import REF_TOKENS, budget_bytes, exception_bytes
from rlmpq.results import git_dirty, latest_row, load_results

INK, BODY, MUTED, GRID = "#1F1F1F", "#4F4F4F", "#8A8A8A", "#E6E6E3"
ACCENT, OFF = "#F59C1E", "#F2F2EF"  # OFF: cells outside every budget
ACCENT_LIGHT, BLUE = "#FACB86", "#1A86A8"  # F3: random search (light orange), fixed allocations (blue)
GREEN = "#7FA82E"  # RL v2 (darker shade of the logo green), so it stands apart from RL v1
GREEN_LIGHT = "#C9DE97"  # Random v2 (--paper), as random v1 is a lighter RL v1
SEQ = LinearSegmentedColormap.from_list("blue", ["#EDF4FC", "#2a78d6", "#0E3A70"])  # one hue, light to dark
LABEL = {
    "rl_joint": "RL v1",
    "static": "Static saliency",
    "random": "Random v1",
    "rl_anchored": "RL v2",  # residual: one grid step around the uniform split per block
    "rl_weight_only": "RL, weights only",
    "rl_act_only": "RL, activations only",
}
PAPER_LABEL = {"random_anchored": "Random v2"}  # --paper: RL v2's matched control in the anchored space
RAND_V2_STEP = "B8.2.jsonl"  # --paper: Random v2 seeds 1 and 2 at the default cap (EXPERIMENTS.md B8.2)
PRELIMINARY = {"rl_anchored", "random_anchored"}  # shown with "preliminary" until it has 3 seeds
RUN_METHODS = tuple(LABEL)  # search methods F3 adds, from committed results/final_<method>.jsonl
RANDOM_CONTROL = f"{METHOD}_random_layer"  # run_joint_grid.py --controls: seeded random weight channels
F1_ROWS = (  # (method, printed name, tick label, highlighted: activations at 4 bits), top to bottom
    ("fp16", "FP16", "FP16", False),
    ("uniform_w4a16", "W4A16", "W4A16\n4-bit weights", False),
    ("uniform_w16a4", "W16A4", "W16A4\n4-bit activations", True),
    ("uniform_w4a4", "W4A4", "W4A4\nboth 4-bit", True),
)
CELLS = [(w, a) for w in WEIGHT_FRAC_GRID for a in ACT_FRAC_GRID]
SELECT, SHOW = "val_subset", "val"  # cells are chosen on SELECT, their SHOW perplexity is plotted
F3_BUDGET = BUDGETS[0]
ALL_BUDGETS = BUDGETS  # main() narrows BUDGETS to the first for --paper
PPL_TICKS = (10, 20, 50, 100, 200)
# Sized for the poster. POSTER_W mirrors poster.tex: a 0.30\paperwidth column of the 48 in poster, figure at
# 0.96\linewidth (13.8 in). Every figure is FIG_W wide, so it is scaled by POSTER_W / FIG_W = 2.88 and TITLE,
# MAIN and SMALL print at about 37, 32 and 23 pt. Change both together.
POSTER_W, FIG_W = 0.96 * 0.30 * 48, 4.8
TITLE, MAIN, SMALL = 13, 11, 8
matplotlib.rcParams.update({"pdf.fonttype": 42, "font.size": SMALL})  # TrueType in the PDF, not Type 3


def pct(f):
    return f"{f * 100:g}%"


def style(ax, grid_axis="y"):
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=BODY, length=0, labelsize=SMALL)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def log_ppl_axis(ax, lo, hi, values):
    outside = [v for v in values if not lo < v < hi]
    if outside:
        raise ValueError(f"perplexities {outside} fall outside the axis {lo}..{hi}: widen it")
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.xaxis.set_major_locator(FixedLocator([t for t in PPL_TICKS if lo <= t <= hi]))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())


def new_fig(height, **kw):
    return plt.subplots(figsize=(FIG_W, height), layout="constrained", **kw)


def wrap(text, size, width=FIG_W):
    """Wrap to the figure width: constrained layout does not wrap text (DejaVu Sans, ~0.57 em per char)."""
    return textwrap.fill(text, int(width * 72 / (size * 0.57)), break_on_hyphens=False)


def finish(fig, headline, footnote, out_dir, name, rows):
    """Headline, footnote, STUB watermark if any plotted row is a stub row; writes PDF and 200 dpi PNG."""
    w = 0.9 * fig.get_figwidth()  # margin for the wrap estimate
    if headline:  # the poster can title a figure itself
        title = wrap(headline, TITLE, w)
        fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=TITLE, fontweight="bold")
    if footnote:
        foot = wrap(footnote, SMALL, w)
        fig.supxlabel(foot, x=0.01, ha="left", color=MUTED, fontsize=SMALL, linespacing=1.3)
    stub = any(r.get("evaluator") == "stub" for r in rows)
    if stub:
        fig.text(
            0.5,
            0.5,
            "STUB DATA",
            fontsize=40,
            color=ACCENT,
            alpha=0.18,
            ha="center",
            va="center",
            rotation=20,
        )
    stem = Path(out_dir) / (name + ("_STUB" if stub else ""))
    for ext, kw in (("pdf", {"transparent": True}), ("png", {"dpi": 200})):  # PDF sits on poster panels
        fig.savefig(f"{stem}.{ext}", **kw)
        print("wrote", f"{stem}.{ext}")
    plt.close(fig)


def value_label(ax, x, y, text):
    """Value next to a dot: right of it, or left of it when the dot is in the right half of the x axis."""
    f = np.log if ax.get_xscale() == "log" else (lambda v: v)
    lo, hi = f(np.array(ax.get_xlim()))
    left = f(x) > (lo + hi) / 2
    ax.annotate(
        text,
        (x, y),
        xytext=(-9 if left else 9, 0),
        textcoords="offset points",
        ha="right" if left else "left",
        va="center",
        color=INK,
        fontsize=MAIN,
    )


def dot_plot(ax, items, top_pad, refs=(), linear=None):
    """Horizontal dot plot on a log perplexity axis, or a linear one from `linear` = (lo, hi). `items` top
    to bottom: (tick label, ppl, value text, highlighted). `refs` are other values drawn on the axis
    (reference lines or seed dots), checked against its limits."""
    style(ax, "x")
    values = [i[1] for i in items] + list(refs)
    if linear is None:
        log_ppl_axis(ax, 8, 300, values)
    else:
        outside = [v for v in values if not linear[0] < v < linear[1]]
        if outside:
            raise ValueError(f"perplexities {outside} fall outside the axis {linear}: widen it")
        ax.set_xlim(*linear)
    ys = range(len(items) - 1, -1, -1)
    for y, (_, x, text, hl) in zip(ys, items, strict=True):
        colour = hl if isinstance(hl, str) else (ACCENT if hl else MUTED)  # a colour, or highlight on/off
        ax.scatter(x, y, s=90, color=colour, zorder=3, edgecolors="white", linewidths=1.5)
        value_label(ax, x, y, text)
    ax.set_yticks(list(ys), [i[0] for i in items], color=INK, fontsize=MAIN)
    ax.set_ylim(-0.6, len(items) - 1 + top_pad)
    ax.set_xlabel("val perplexity" + (" (log)" if linear is None else ""), color=BODY, fontsize=MAIN)


def latest(rows, **match):
    """results.latest_row, or exit: the figures need the row."""
    r = latest_row(rows, **match)
    if r is None:
        raise SystemExit(f"no row with {match}: the figures need it")
    return r


def load_final(results_dir, names, allow_stub, required=True):
    """Rows of results/final_<name>.jsonl for each name, and the paths read. A stub row there is refused, not
    dropped. A missing file is an error when `required`."""
    rows, paths = [], []
    for name in names:
        path = Path(results_dir) / f"final_{name}.jsonl"
        if not path.exists():
            if required:
                raise SystemExit(f"{path} not found: run from the repository root")
            continue
        rs = load_results(path, allow_stub=True)
        stubs = [r["run_id"] for r in rs if r["evaluator"] == "stub"]
        if stubs and not allow_stub:
            raise SystemExit(
                f"{path} holds stub rows ({', '.join(stubs[:3])}); stub numbers never leave the repo"
            )
        rows += rs
        paths.append(path)
    return rows, paths


def pick_grid(grid_rows, env=None):
    """(block key, SELECT grid, SHOW grid) of the one block with all CELLS on both splits. `env` narrows the
    choice by a substring of the key as printed."""
    full = {}
    for key in blocks([r for r in grid_rows if r["method"] == METHOD]):
        sel, show = grid_cells(grid_rows, SELECT, key), grid_cells(grid_rows, SHOW, key)
        if all(c in sel and c in show for c in CELLS):
            full[key] = (sel, show)
    names = {key: "gpu {}, batch {}, torch {}, calibration {}".format(*key) for key in full}
    if env:
        full = {k: v for k, v in full.items() if env in names[k]}
    if len(full) != 1:
        found = "; ".join(names[k] for k in full) or "none"
        raise SystemExit(
            f"need one complete {METHOD} grid on {SELECT} and {SHOW}, found: {found}. Use --env."
        )
    [(key, (sel, show))] = full.items()
    return key, sel, show


def check_grid(grid):
    """Logged bytes must be memory.py's for the cell (frontiers are drawn with them); exactly one draw."""
    for (w, a), r in grid.items():
        bytes_ = exception_bytes(QuantConfig.uniform(0.0, weight_frac=w, act_frac=a))
        if abs(bytes_ - r["exception_bytes"]) > 1e-6:
            raise SystemExit(f"row {r['run_id']} logs {r['exception_bytes']} B, memory.py gives {bytes_}")
    draws = {d for r in grid.values() if (d := r["config"]["meta"].get("calibration_ids_sha256"))}
    if len(draws) != 1:
        raise SystemExit(f"the grid has {len(draws)} calibration draws; the figures need exactly one")


def noise_spread(grid_rows, key):
    """(max - min) / min SELECT perplexity of the noise-floor configs (weight fractions one or two channels
    apart at one act_frac, logged by run_joint_grid.py) and their rows; (0, []) if there are none."""
    cells = grid_cells(grid_rows, SELECT, key, noise=True)
    acts = {k[1] for k, r in cells.items() if r["config"]["meta"].get("noise_point")}
    if len(acts) != 1:
        return 0.0, []
    (act,) = acts
    rs = [
        r
        for k, r in cells.items()
        if k[1] == act and (r["config"]["meta"].get("noise_point") or k[0] == 0.01)
    ]
    ppl = [r["ppl"] for r in rs]
    return (max(ppl) - min(ppl)) / min(ppl), rs


def _cfg_key(row):
    return (row["config"].get("meta") or {}).get("cfg_key") or QuantConfig.from_dict(row["config"]).key()


def search_rows(rows, budget):
    """Latest final SHOW row per (method, seed) at `budget`, grouped in RUN_METHODS order.

    If a (method, seed) has `is_final=True` on test without one on SHOW, fall back to its latest
    SHOW row matching the test row's config key.
    """
    out = []
    for m in RUN_METHODS:
        m_rows = [r for r in rows if r["method"] == m and r["budget_frac"] == budget]
        seeds = sorted({r["seed"] for r in m_rows if r["is_final"] and r["split"] in (SHOW, "test")})
        seed_rows = []
        for s in seeds:
            s_rows = [r for r in m_rows if r["seed"] == s]
            val_final = latest_row(s_rows, split=SHOW, is_final=True)
            test_final = latest_row(s_rows, split="test", is_final=True)
            val_from_test = None
            if test_final is not None:
                key = _cfg_key(test_final)
                matches = [r for r in s_rows if r["split"] == SHOW and _cfg_key(r) == key]
                val_from_test = latest_row(matches)
            if val_final is not None and val_from_test is not None:
                chosen = val_from_test if test_final["timestamp"] > val_final["timestamp"] else val_final
                seed_rows.append(chosen)
            elif val_final is not None:
                seed_rows.append(val_final)
            elif val_from_test is not None:
                seed_rows.append(val_from_test)
        if seed_rows:
            out.append((m, seed_rows))
    return out


def random_rows(grid_rows, env, cell):
    """Latest SHOW row per seed of the random-channel control at `cell` in environment `env`."""
    rs = [
        r
        for r in grid_rows
        if r["method"] == RANDOM_CONTROL
        and r["split"] == SHOW
        and row_env(r) == env
        and (r["config"]["meta"]["weight_frac"], r["config"]["meta"]["act_frac"]) == cell
    ]
    return [latest_row(rs, seed=s) for s in sorted({r["seed"] for r in rs})]  # RunRecord.seed: the control's


def f1_precision(refs, env, out_dir, log):
    fp16 = refs["fp16"]
    items = []
    for method, name, tick, hl in F1_ROWS:
        r = refs[method]
        note = "" if method == "fp16" else f" ({r['ppl'] / fp16['ppl']:.1f}x)"
        items.append((tick, r["ppl"], f"{r['ppl']:.1f}{note}", hl))
        log.append(("F1", name, SHOW, r["ppl"], r["run_id"]))
    # Smaller canvas than the other figures: the poster places F1 narrow, so this keeps its text legible.
    fig, ax = plt.subplots(figsize=(0.7 * FIG_W, 0.7 * 3.9), layout="constrained")
    dot_plot(ax, items, top_pad=0.6)
    key = ((ACCENT, "4-bit activations"), (MUTED, "16-bit activations"))
    ax.legend(
        handles=[Line2D([], [], ls="", marker="o", ms=10, color=c, label=t) for c, t in key],
        loc="upper right",
        frameon=False,
        fontsize=SMALL,
        handletextpad=0.2,
    )
    foot = f"WikiText-2 val. {env[0]}, batch {env[1]}; 1 run each. (x) = multiple of FP16."
    finish(
        fig,
        "Perplexity by precision",
        foot,
        out_dir,
        "f1_precision_2x2",
        list(refs.values()),
    )


def frontier(ax, feasible, ls, text):
    """Staircase between feasible and infeasible cells (rows weight_frac, columns act_frac), named on its
    longest horizontal run."""
    n_w, n_a = feasible.shape
    runs = []  # (length, y, x0, x1)
    for i in range(n_w):
        for j in range(n_a):
            if feasible[i, j] and j + 1 < n_a and not feasible[i, j + 1]:
                ax.plot([j + 0.5] * 2, [i - 0.5, i + 0.5], color=BODY, lw=1.6, ls=ls, solid_capstyle="butt")
        if i + 1 < n_w:
            cols = [j for j in range(n_a) if feasible[i, j] and not feasible[i + 1, j]]
            for j in cols:
                ax.plot([j - 0.5, j + 0.5], [i + 0.5] * 2, color=BODY, lw=1.6, ls=ls, solid_capstyle="butt")
            if cols:
                runs.append((len(cols), i + 0.5, cols[0] - 0.5, cols[-1] + 0.5))
    if runs:
        _, y, x0, x1 = max(runs, key=lambda r: (r[0], r[1]))
        ax.text(
            (x0 + x1) / 2,
            y,
            text,
            ha="center",
            va="center",
            color=INK,
            fontsize=SMALL,
            zorder=5,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
        )  # knock-out behind the label


def best_tags(grid_select, spread):
    """{cell: tag} for the best feasible cell at each budget; budgets that pick one cell share its tag. A cell
    whose next-best feasible rival is within `spread` (the channel-perturbation noise) is marked a tie (*)."""
    tags = {}
    for b in BUDGETS:
        ppl = {k: r["ppl"] for k, r in grid_select.items()}
        cap = budget_bytes(TINYLLAMA, b)
        k = best_feasible(ppl, cap, REF_TOKENS, False)
        rival = best_feasible({c: p for c, p in ppl.items() if c != k}, cap, REF_TOKENS, False)
        tie = rival is not None and (ppl[rival] - ppl[k]) / ppl[k] < spread
        tags.setdefault(k, []).append(pct(b) + ("*" if tie else ""))
    return {k: "best " + ", ".join(v) for k, v in tags.items()}


def f2_joint_grid(grid_select, grid_show, spread, note, out_dir, log, paper=False):
    wfs, afs = WEIGHT_FRAC_GRID, ACT_FRAC_GRID
    ppl = np.array([[grid_show[(w, a)]["ppl"] for a in afs] for w in wfs])
    mib = np.array([[grid_show[(w, a)]["exception_bytes"] / MIB for a in afs] for w in wfs])
    caps = {b: budget_bytes(TINYLLAMA, b) / MIB for b in BUDGETS}
    on = np.array([[a > 0 for a in afs] for _ in wfs])  # the colour scale spans these cells only
    norm = LogNorm(ppl[on].min(), ppl[on].max())
    fig, ax = new_fig(5.6)
    style(ax, None)
    over = mib > max(caps.values())
    ax.imshow(np.where(over, np.nan, ppl), cmap=SEQ, norm=norm, aspect="equal")
    ax.annotate(
        "off scale",
        (afs.index(0.0), -0.5),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        color=MUTED,
        fontsize=SMALL,
    )
    for b in BUDGETS:
        k = best_cells(grid_select, b)["any"]
        r = grid_select[k]
        log.append(("F2", f"best at {pct(b)}: w {pct(k[0])} a {pct(k[1])}", SELECT, r["ppl"], r["run_id"]))
    tags = {(wfs.index(k[0]), afs.index(k[1])): t for k, t in best_tags(grid_select, spread).items()}
    for i, w in enumerate(wfs):
        for j, a in enumerate(afs):
            if over[i, j]:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, color=OFF, lw=0))
            elif not on[i, j]:  # off scale: a neutral fill, not the darkest blue
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, color=BODY, lw=0))
            dark = not over[i, j] and (not on[i, j] or norm(ppl[i, j]) > 0.5)
            color = "white" if dark else (MUTED if over[i, j] else INK)
            fmt = f"{ppl[i, j]:.0f}" if ppl[i, j] >= 100 else f"{ppl[i, j]:.1f}"
            ax.text(j, i - 0.02, fmt, ha="center", va="center", color=color, fontsize=MAIN)
            ax.text(
                j, i + 0.25, f"{mib[i, j]:.0f} MiB", ha="center", va="center", color=color, fontsize=SMALL
            )
            if (i, j) in tags:
                ax.add_patch(
                    Rectangle((j - 0.46, i - 0.46), 0.92, 0.92, fill=False, ec=ACCENT, lw=2.5, zorder=4)
                )
                ax.text(j, i - 0.31, tags[(i, j)], ha="center", va="center", color=color, fontsize=SMALL)
            log.append(("F2", f"cell w {pct(w)} a {pct(a)}", SHOW, ppl[i, j], grid_show[(w, a)]["run_id"]))
    for b, ls in zip(BUDGETS, ("--", "-")[-len(BUDGETS) :], strict=True):
        frontier(ax, mib <= caps[b], ls, f"{pct(b)} budget, {caps[b]:.1f} MiB")
    ax.set_xticks(range(len(afs)), [pct(f) for f in afs], color=BODY)
    ax.set_yticks(range(len(wfs)), [pct(f) for f in wfs], color=BODY)
    ax.set_xlabel("activation outliers in FP16", color=BODY, fontsize=MAIN)
    ax.set_ylabel("weight channels in FP16", color=BODY, fontsize=MAIN)
    col0 = [p for w, p in zip(wfs, ppl[:, afs.index(0.0)], strict=True) if w > 0]
    tie = (
        f"*tie: next-best cell within the {spread:.2%} channel-perturbation spread. "
        if any("*" in t for t in tags.values())
        else ""
    )
    foot = (
        f"Validation perplexity; MiB per memory.py ({REF_TOKENS} tok, per linear). "
        f"Grey: over {pct(max(BUDGETS))}. Best cells picked on the 64-window validation subset. "
        f"{tie}a = 0: activations unprotected; w > 0 cells span "
        f"{(max(col0) - min(col0)) / min(col0):.0%}, no trend. {note}"
    )
    finish(
        fig,
        "" if paper else "Validation perplexity over the weight and activation grid",
        foot,
        out_dir,
        "f2_joint_grid",
        [*grid_select.values(), *grid_show.values()],
    )


def f3_methods(refs, grid_select, grid_show, randoms, methods, note, out_dir, log, paper=False, later=()):
    best = best_cells(grid_select, F3_BUDGET)
    base_entries = []  # (tick label, printed name, row), bottom to top
    for kind, name, short in (
        ("weight-only", "Best weight-only cell", "Weight-only"),
        ("activation-only", "Best activation-only cell", "Activation-only"),
        ("joint", "Best uniform joint cell", "Uniform joint"),
    ):
        k = best[kind]
        if k is None:
            raise SystemExit(f"no feasible {kind} cell at the {pct(F3_BUDGET)} budget")
        cell = f"w {pct(k[0])}, a {pct(k[1])}"
        base_entries.append((f"{short}\n{cell}", f"{name} ({cell})", grid_show[k]))
    log += [("F3", name, SHOW, r["ppl"], r["run_id"]) for _, name, r in base_entries]

    method_entries = []  # (tick, ppl, text, seed_ppls_or_None)
    for m, seed_rows in methods:
        if len(seed_rows) == 1:
            r = seed_rows[0]
            seeds = ("1 seed, untuned" if paper else "1 seed, preliminary") if m in PRELIMINARY else "1 seed"
            name = {**LABEL, **PAPER_LABEL}[m]
            tick = f"{name}\n(1 run)" if m == "static" else f"{name}\n({seeds})"
            ppl = r["ppl"]
            text = f"{ppl:.2f} ({r['exception_bytes'] / MIB:.1f} MiB)"
            method_entries.append((tick, ppl, text, None))
            n_eval = r.get("n_configs_evaluated")
            suffix = f" (n={n_eval})" if n_eval is not None else ""
            log.append(("F3", f"{name}{suffix}", SHOW, ppl, r["run_id"]))
        else:
            ppls = [r["ppl"] for r in seed_rows]
            mean, sd = statistics.mean(ppls), statistics.stdev(ppls)
            mean_mib = statistics.mean(r["exception_bytes"] / MIB for r in seed_rows)
            name = {**LABEL, **PAPER_LABEL}[m]
            tick = f"{name}\n({len(seed_rows)} seeds)"
            text = f"{mean:.2f} ± {sd:.2f} ({mean_mib:.1f} MiB)"
            method_entries.append((tick, mean, text, ppls))
            for r in seed_rows:
                n_eval = r.get("n_configs_evaluated")
                suffix = f", n={n_eval}" if n_eval is not None else ""
                log.append(("F3", f"{name}, seed {r['seed']}{suffix}", SHOW, r["ppl"], r["run_id"]))
            log.append(("F3", f"{name}: mean of {len(ppls)} seeds (sd {sd:.3f})", SHOW, mean, "-"))

    # Weight-only (far worse) goes in the footnote so the close methods get a linear axis.
    weight_only = base_entries[0][2]
    items = [
        (tick, r["ppl"], f"{r['ppl']:.2f} ({r['exception_bytes'] / MIB:.1f} MiB, 1 run)", BLUE)
        for tick, _, r in base_entries[1:]  # uniform cells: fixed allocations
    ]
    jcell = best["joint"]
    none = grid_show[(0.0, jcell[1])]  # the joint cell's activations alone: what random weights must beat
    seed_dots = []
    if len(randoms) >= 2:
        rp = [r["ppl"] for r in randoms]
        rmean, rsd = statistics.mean(rp), statistics.stdev(rp)
        text = f"{rmean:.2f} ± {rsd:.2f} (w 0: {none['ppl']:.2f})"
        ry = 1  # bottom-up row, just under the uniform joint cell it controls for
        items.insert(ry, ("Same cell,\nrandom weights", rmean, text, MUTED))  # control
        seed_dots.append((ry, rp, MUTED))
        log += [
            ("F3", f"random weights at the joint cell, seed {r['seed']}", SHOW, r["ppl"], r["run_id"])
            for r in randoms
        ]
        log.append(("F3", f"random weights: mean of {len(rp)} seeds (sd {rsd:.3f})", SHOW, rmean, "-"))
        log.append(
            (
                "F3",
                f"activations alone at the joint cell (w 0%, a {pct(jcell[1])})",
                SHOW,
                none["ppl"],
                none["run_id"],
            )
        )
    for tick, ppl, text, seed_ppls in method_entries:
        name = tick.split("\n")[0]  # search methods orange (random lighter), static blue
        colour = {
            LABEL["random"]: ACCENT_LIGHT,
            LABEL["static"]: BLUE,
            LABEL["rl_anchored"]: GREEN,
            PAPER_LABEL["random_anchored"]: GREEN_LIGHT,
        }.get(name, ACCENT)
        if seed_ppls is not None:
            seed_dots.append((len(items), seed_ppls, colour))
        items.append((tick, ppl, text, colour))

    for tick, rows_, colour in later:  # --paper: later results (budget-filling split, tuned RL v2)
        ppls = [r["ppl"] for r in rows_]
        mib = statistics.mean(r["exception_bytes"] / MIB for r in rows_)
        if len(ppls) > 1:
            text = f"{statistics.mean(ppls):.2f} ± {statistics.stdev(ppls):.2f} ({mib:.1f} MiB)"
            seed_dots.append((len(items), ppls, colour))
        else:
            text = f"{ppls[0]:.2f} ({mib:.1f} MiB, 1 run)"
        items.append((tick, statistics.mean(ppls), text, colour))
        name = tick.replace("\n", " ")
        log += [("F3", f"{name}, seed {r['seed']}", SHOW, r["ppl"], r["run_id"]) for r in rows_]

    if paper:  # report: highest perplexity at the top, lowest at the bottom (items run bottom-up)
        order = sorted(range(len(items)), key=lambda i: items[i][1])
        new_y = {old: new for new, old in enumerate(order)}
        items = [items[i] for i in order]
        seed_dots = [(new_y[y], ppls, colour) for y, ppls, colour in seed_dots]

    lines = ((refs["fp16"], "FP16"), (refs["uniform_w4a4"], "Uniform W4A4"))
    fig, ax = new_fig(1.45 + 0.5 * len(items))
    seeds = [p for _, ppls, _ in seed_dots for p in ppls]
    vals = [i[1] for i in items] + seeds
    pad = 0.12 * (max(vals) - min(vals))
    dot_plot(ax, items[::-1], top_pad=0.6, refs=seeds, linear=(min(vals) - pad, max(vals) + 3 * pad))
    rl_colour = {LABEL["rl_joint"]: ACCENT, LABEL["rl_anchored"]: GREEN}
    for label in ax.get_yticklabels():  # RL rows in their marker colour; bold would squeeze the axis
        if colour := rl_colour.get(label.get_text().split("\n")[0].split(",")[0]):
            label.set_color(colour)
    for y, ppls, colour in seed_dots:  # one small dot per seed, just under the mean
        ax.scatter(ppls, [y - 0.25] * len(ppls), s=14, color=colour, zorder=2, linewidths=0)
    key = (
        (ACCENT, "RL v1"),
        (GREEN, "RL v2"),
        (ACCENT_LIGHT, "random search"),
        *(((GREEN_LIGHT, "random, anchored"),) if any(m in PAPER_LABEL for m, _ in methods) else ()),
        (BLUE, "fixed allocation"),
        (MUTED, "control"),
    )
    ax.legend(
        handles=[Line2D([], [], ls="", marker="o", ms=10, color=c, label=t) for c, t in key],
        loc="upper right",  # right-aligned so the row extends left under the tick labels
        bbox_to_anchor=(1.0, -0.16),
        ncol=3 if len(key) > 5 else 5,
        frameon=False,
        fontsize=SMALL,
        handletextpad=0.1,
        columnspacing=0.8,
        markerscale=0.8,
    )
    log += [("F3", f"reference {name}", SHOW, r["ppl"], r["run_id"]) for r, name in lines]
    headline = "" if paper else f"Perplexity by method at a {pct(F3_BUDGET)} budget"
    search_rows_all = [r for _, seed_rows in methods for r in seed_rows]
    wo_cell = base_entries[0][0].split("\n")[1]
    # Caveats (selection split, search floor, environment) are in the poster caption, not repeated here.
    foot = (
        f"Off the axis: weight-only ({wo_cell}) {weight_only['ppl']:.2f}, FP16 {refs['fp16']['ppl']:.2f}, "
        f"uniform W4A4 {refs['uniform_w4a4']['ppl']:.1f}. Small dots: individual seeds."
    )
    later_rows = [r for _, rows_, _ in later for r in rows_]
    rows = [r for *_, r in base_entries] + search_rows_all + randoms + [none] + [r for r, _ in lines]
    rows += later_rows
    finish(fig, headline, foot, out_dir, f"f3_methods_{pct(F3_BUDGET)[:-1]}pct", rows)


def later_results():
    """--paper: the budget-filling uniform split (B9.3), tuned RL v2 and its control at the same cap (B8-B9),
    by the run_ids the report's macros use, so Figure 4 shows what beats what on validation."""
    import paper_numbers as pnum  # scripts/ is on sys.path when this file runs as a script

    rows = pnum.load_rows()
    return [
        ("Uniform, filling\nthe budget", [rows[pnum.UNI_FILL_VAL]], BLUE),
        ("RL v2, tuned\n(3 seeds, c 1.5)", [rows[i] for i in pnum.RL_FZ_VAL], GREEN),
        ("Random v2\n(3 seeds, c 1.5)", [rows[i] for i in pnum.RAND_FZ_VAL], GREEN_LIGHT),
    ]


def f6_heldout(out_dir, log):
    """--paper: each searched pick against the uniform split on the validation windows no search selected on,
    with its 95% paired block-bootstrap interval; TinyLlama at 5% (B10.4, B12.4) and Qwen2.5-7B at 2.5%
    (B14.1).
    Run_ids are the report's (paper_numbers.py), so the figure and the text cite the same rows."""
    import paper_numbers as pnum

    rows = pnum.load_rows()
    panels = (
        (
            "TinyLlama 1.1B, 5% budget",
            pnum.UNI_WIN,
            [
                ("RL v3", pnum.RL3_WIN, GREEN),
                ("Random v3", pnum.RAND3_WIN, BLUE),
                ("Proxy", (pnum.PROXY_WIN,), MUTED),
            ],
        ),
        (
            "Qwen2.5-7B, 2.5% budget",
            pnum.QW_UNI_WIN,
            [("RL", pnum.QW_RL_WIN, GREEN), ("Random", pnum.QW_RAND_WIN, BLUE)],
        ),
    )
    fig, axes = new_fig(3.9, nrows=2, sharex=True, height_ratios=[7, 6])
    for ax, (title, uni, groups) in zip(axes, panels, strict=True):
        style(ax, "x")
        items = []
        for name, ids, colour in groups:
            for i, rid in enumerate(ids):
                g, lo, hi = pnum.held_out_gap(rows[rid], rows[uni])
                items.append((name if len(ids) == 1 else f"{name}, seed {i}", g, lo, hi, colour))
                log.append(("F6", f"{title[:14]} {items[-1][0]} (held-out %)", "val", g, rid))
        for y, (_, g, lo, hi, colour) in zip(range(len(items) - 1, -1, -1), items, strict=True):
            ax.plot([lo, hi], [y, y], color=colour, linewidth=2, solid_capstyle="round")
            ax.scatter(g, y, s=40, color=colour, zorder=3, edgecolors="white", linewidths=1)
        ax.axvline(0, color=INK, linewidth=0.8)
        ax.set_yticks(range(len(items) - 1, -1, -1), [it[0] for it in items], color=INK, fontsize=SMALL)
        ax.set_title(title, color=INK, fontsize=SMALL, loc="left")
    axes[-1].set_xlabel(
        "held-out perplexity vs. the uniform split (%); left of 0 is better", color=BODY, fontsize=SMALL
    )
    finish(fig, None, None, out_dir, "f6_heldout", [])


def f4_accounting(grid_select, grid_show, note, out_dir, log):
    def gap(b, shared, t):
        """(% lower SHOW ppl of best joint than best activation-only cell, their rows, cells), or None."""
        cells = best_cells(grid_select, b, t, shared)
        j, a = cells["joint"], cells["activation-only"]
        if j is None or a is None:
            return None
        pj, pa = grid_show[j]["ppl"], grid_show[a]["ppl"]
        return 100 * (pa - pj) / pa, grid_show[j], grid_show[a], j, a

    gaps = {(b, s, t): gap(b, s, t) for b in BUDGETS for s in (False, True) for t in RECOST_TOKENS}
    vals = [g[0] for g in gaps.values() if g is not None]
    if not vals:
        raise SystemExit(
            "F4: no budget and accounting has both a feasible w>0 cell and an activation-only cell"
        )
    for (b, shared, t), g in gaps.items():
        if g is None:
            continue
        value, rj, ra, j, a = g
        name = f"{pct(b)} {'shared' if shared else 'per linear'} {t} tok"
        log.append(("F4", f"{name}: joint w {pct(j[0])} a {pct(j[1])}", SHOW, rj["ppl"], rj["run_id"]))
        log.append(("F4", f"{name}: act-only a {pct(a[1])}", SHOW, ra["ppl"], ra["run_id"]))
        log.append(("F4", f"{name}: gap (%, plotted)", SHOW, value, f"{rj['run_id']}/{ra['run_id']}"))
    lo, hi = min(min(vals), 0) - 2.5, max(vals) + 2.5
    # Budgets side by side: the poster gives F4 a wide, short slot in the right column.
    fig, axes = plt.subplots(
        figsize=(1.3 * FIG_W / 2 * len(BUDGETS) if len(BUDGETS) > 1 else 0.8 * FIG_W, 3.0),
        layout="constrained",
        ncols=len(BUDGETS),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    axes = list(axes[0])
    for ax, b in zip(axes, BUDGETS, strict=True):
        style(ax, "y")
        ax.axhline(0, color=MUTED, lw=1)
        ax.text(
            RECOST_TOKENS[0] / 1.25, -0.4, "activation-only wins below", color=MUTED, fontsize=SMALL, va="top"
        )
        for shared, color, label in ((False, ACCENT, "per linear"), (True, BODY, "shared inputs")):
            pts = [(t, gaps[(b, shared, t)][0]) for t in RECOST_TOKENS if gaps[(b, shared, t)] is not None]
            if not pts:
                continue
            xs, ys = zip(*pts, strict=True)
            ax.plot(xs, ys, color=color, lw=2.2, marker="o", ms=6, mec="white", mew=1, zorder=3)
            below = not shared  # label at the line's end: per linear under it, shared inputs over it
            ax.annotate(
                label,
                (xs[-1], ys[-1]),
                xytext=(0, -8 if below else 8),
                textcoords="offset points",
                ha="right",
                va="top" if below else "bottom",
                color=INK,
                fontsize=MAIN,
            )
            if b == F3_BUDGET and not shared and REF_TOKENS in xs:  # the accounting F2 and F3 use
                y = ys[xs.index(REF_TOKENS)]
                ax.scatter(
                    [REF_TOKENS], [y], s=150, facecolors="none", edgecolors=ACCENT, linewidths=1.5, zorder=4
                )
                ax.annotate(
                    "our setting",
                    (REF_TOKENS, y),
                    xytext=(9, 4),
                    textcoords="offset points",
                    ha="left",
                    va="bottom",
                    color=INK,
                    fontsize=SMALL,
                )
        for t in sorted({t for (bb, _, t), g in gaps.items() if bb == b and g is None}):
            ax.annotate(
                "no w>0\ncell fits",
                (t, 0),
                xytext=(0, -5),
                textcoords="offset points",
                ha="center",
                va="top",
                color=MUTED,
                fontsize=SMALL,
            )
        ax.set_xscale("log", base=2)
        ax.set_xticks(RECOST_TOKENS, [str(t) for t in RECOST_TOKENS], color=BODY)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(RECOST_TOKENS[0] / 1.3, RECOST_TOKENS[-1] * 1.3)
        ax.set_ylim(lo, hi)
        ax.yaxis.set_major_locator(MultipleLocator(4))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}%"))
        ax.set_title(f"{pct(b)} budget", color=INK, fontsize=MAIN, loc="left")
    for ax in axes:
        ax.set_xlabel("reference context (tokens)", color=BODY, fontsize=MAIN)
    fig.supylabel("best w>0 cell vs best activation-only\n(% lower val ppl)", color=BODY, fontsize=MAIN)
    lo, hi = axes[0].get_ylim()  # shared y: room under the lowest point for its "per linear" label
    axes[0].set_ylim(lo - 0.18 * (hi - lo), hi)
    finish(  # titled by its poster panel; no footnote, to give the plot the room
        fig,
        "",
        "",
        out_dir,
        "f4_accounting",
        [*grid_select.values(), *grid_show.values()],
    )


def f5_allocations(methods, grid_show, out_dir, log):
    """Per-block weight and activation fractions of every committed search result and the uniform joint
    cell, one row each (--paper). Rows are the configs the val numbers in F3 were measured on."""
    rows = []  # (label, row)
    order = ("rl_joint", "random", "rl_anchored", "random_anchored", "static")
    names = {**LABEL, **PAPER_LABEL}
    by_m = dict(methods)
    for m in order:
        for r in sorted(by_m.get(m, []), key=lambda r: r["seed"]):
            seeds = len(by_m[m])
            rows.append((names[m] + (f", seed {r['seed']}" if seeds > 1 else ""), r))
    best = best_cells(grid_show, F3_BUDGET)["joint"]
    uni = grid_show[best]
    n = TINYLLAMA.n_layers
    fig, axes = plt.subplots(  # printed near full width in the report, so text at MAIN/SMALL stays legible
        figsize=(FIG_W, 0.2 * (len(rows) + 1) + 1.0), layout="constrained", ncols=2, sharey=True
    )
    labels = [lab for lab, _ in rows] + [f"Uniform w {pct(best[0])}, a {pct(best[1])}"]
    cmap = LinearSegmentedColormap.from_list(
        "lvl", ["#FFFFFF", "#2a78d6", "#0E3A70"], N=len(WEIGHT_FRAC_GRID)
    )
    for ax, field, grid, title in (
        (axes[0], "weight_frac", WEIGHT_FRAC_GRID, "weight channels in FP16"),
        (axes[1], "act_frac", ACT_FRAC_GRID, "activation outliers in FP16"),
    ):
        mat = [[a[field] for a in r["config"]["allocs"]] for _, r in rows]
        mat.append([dict(zip(("weight_frac", "act_frac"), best, strict=True))[field]] * n)
        idx = np.array([[grid.index(v) for v in row] for row in mat])
        ax.imshow(idx, cmap=cmap, vmin=0, vmax=len(grid) - 1, aspect="auto", interpolation="nearest")
        for i in range(idx.shape[0] + 1):
            ax.axhline(i - 0.5, color="white", lw=1.2)
        for j in range(n + 1):
            ax.axvline(j - 0.5, color="white", lw=0.4)
        ax.axhline(idx.shape[0] - 1.5, color=INK, lw=1.2)
        style(ax, None)
        ax.set_xticks([0, 5, 10, 15, 21], ["1", "6", "11", "16", "22"], color=BODY)
        ax.set_xlabel("decoder block", color=BODY, fontsize=SMALL)
        ax.set_title(title, color=INK, fontsize=SMALL, loc="left")
    assert WEIGHT_FRAC_GRID == ACT_FRAC_GRID  # one colour key serves both panels
    handles = [
        Rectangle((0, 0), 1, 1, fc=cmap(i / (len(WEIGHT_FRAC_GRID) - 1)), ec=MUTED, lw=0.5)
        for i in range(len(WEIGHT_FRAC_GRID))
    ]
    fig.legend(
        handles,
        [pct(g) for g in WEIGHT_FRAC_GRID],
        loc="outside lower center",
        ncol=len(WEIGHT_FRAC_GRID),
        frameon=False,
        fontsize=SMALL,
        handlelength=1.2,
        columnspacing=1.0,
        handletextpad=0.4,
    )
    axes[0].set_yticks(range(len(labels)), labels, color=INK, fontsize=SMALL)
    for lab, r in rows:
        log.append(("F5", lab, SHOW, r["ppl"], r["run_id"]))
    log.append(("F5", labels[-1], SHOW, uni["ppl"], uni["run_id"]))
    finish(fig, "", "", out_dir, "f5_allocations", [r for _, r in rows] + [uni])


def warn_uncommitted(paths):
    try:
        dirty = git_dirty(*map(str, paths))
    except Exception:
        return
    if dirty:
        print(
            f"WARNING: result files differ from the last commit; do not share these figures:\n{dirty}",
            file=sys.stderr,
        )


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default="results", help="folder holding the final_*.jsonl files")
    p.add_argument("--out", default=None, help="default poster/figures, or paper/figures with --paper")
    p.add_argument("--env", help="substring of the grid block to plot, if several are complete")
    p.add_argument("--allow-stub", action="store_true")
    p.add_argument(
        "--paper",
        action="store_true",
        help="report variants (5%% budget, Random v2 in F3, F5 allocations); default --out paper/figures",
    )
    p.add_argument(
        "--allow-mixed-env",
        action="store_true",
        help="plot quantized rows scored on different GPU types or batch sizes (their perplexities differ)",
    )
    p.add_argument(
        "--allow-mixed-calib",
        action="store_true",
        help="plot search rows calibrated on a different C4 draw than the joint grid",
    )
    a = p.parse_args(argv)
    global BUDGETS, RUN_METHODS
    BUDGETS, RUN_METHODS = (
        (ALL_BUDGETS[:1], (*LABEL, *PAPER_LABEL)) if a.paper else (ALL_BUDGETS, tuple(LABEL))
    )
    if a.out is None:
        a.out = "paper/figures" if a.paper else "poster/figures"
    # Grid rows only from final_joint_grid.jsonl, the table's source, so figures and table cite the same rows:
    # other files reuse the method name joint_grid for other experiments (final_env_sensitivity: batch sizes).
    grid_rows, grid_paths = load_final(a.results_dir, [METHOD], a.allow_stub)
    ref_rows, ref_paths = load_final(a.results_dir, [m for m, *_ in F1_ROWS], a.allow_stub)
    run_rows, run_paths = load_final(a.results_dir, RUN_METHODS, a.allow_stub, required=False)
    if a.paper:  # Random v2 seeds 1 and 2 (default cap) are registered step rows, not in final_*.jsonl
        step = Path(a.results_dir) / RAND_V2_STEP
        run_rows += [r for r in load_results(step) if r["method"] == "random_anchored"]
        run_paths.append(step)
    methods = search_rows(run_rows, F3_BUDGET)
    key, grid_select, grid_show = pick_grid(grid_rows, a.env)
    check_grid(grid_select)
    check_grid(grid_show)
    grid_calib = next(
        d for r in grid_show.values() if (d := r["config"]["meta"].get("calibration_ids_sha256"))
    )
    if not a.allow_mixed_calib:
        for _, seed_rows in methods:
            for r in seed_rows:
                if r.get("evaluator") == "stub":
                    continue
                row_calib = (r["config"].get("meta") or {}).get("calibration_ids_sha256")
                if row_calib and row_calib != grid_calib:
                    raise SystemExit(
                        f"row {r['run_id']} ({r['method']}) uses calibration {row_calib[:12]}, "
                        f"grid uses {grid_calib[:12]}; re-run on the same draw or pass --allow-mixed-calib"
                    )
    method_map = dict(methods)
    if "rl_joint" in method_map and "random" in method_map:
        rl_n = {r["seed"]: r.get("n_configs_evaluated") for r in method_map["rl_joint"]}
        rand_n = {r["seed"]: r.get("n_configs_evaluated") for r in method_map["random"]}
        mismatched = [
            f"seed {s}: rl_joint={rl_n[s]} vs random={rand_n[s]}"
            for s in sorted(set(rl_n) & set(rand_n))
            if rl_n[s] is not None and rand_n[s] is not None and rl_n[s] != rand_n[s]
        ]
        if mismatched:
            print(
                f"WARNING: unmatched evaluation counts between rl_joint and random ({', '.join(mismatched)})",
                file=sys.stderr,
            )
    env = key[:3]
    tiny_refs = [r for r in ref_rows if r.get("config", {}).get("model") in (None, TINYLLAMA.hf_id)]
    same_env = [r for r in tiny_refs if row_env(r) == env]
    refs = {
        m: latest_row(same_env, method=m, split=SHOW) or latest(tiny_refs, method=m, split=SHOW)
        for m, *_ in F1_ROWS
    }
    randoms = random_rows(grid_rows, env, best_cells(grid_select, F3_BUDGET)["joint"])
    plotted = [
        *refs.values(),
        *grid_select.values(),
        *grid_show.values(),
        *randoms,
        *(r for _, seed_rows in methods for r in seed_rows),
    ]
    if not a.allow_mixed_env:
        try:
            assert_one_environment(plotted)
        except ValueError as e:
            raise SystemExit(f"{e}. Re-run them in one session, or pass --allow-mixed-env and say so.") from e
    warn_uncommitted([*grid_paths, *ref_paths, *run_paths])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    note = f"1 C4 calibration draw, {env[0]}."  # check_grid: exactly one draw
    spread, noise = noise_spread(grid_rows, key)
    log = []
    if not a.paper:  # the report gives the 2x2 as a table
        f1_precision(refs, env, a.out, log)
    f2_joint_grid(grid_select, grid_show, spread, note, a.out, log, a.paper)
    for r in noise:
        log.append(
            ("F2", f"noise-floor w {pct(r['config']['meta']['weight_frac'])}", SELECT, r["ppl"], r["run_id"])
        )
    later = later_results() if a.paper else ()
    f3_methods(refs, grid_select, grid_show, randoms, methods, note, a.out, log, a.paper, later)
    f4_accounting(grid_select, grid_show, note, a.out, log)
    if a.paper:
        f5_allocations(methods, grid_show, a.out, log)
        f6_heldout(a.out, log)
    k = POSTER_W / FIG_W
    print(
        f"placed {POSTER_W:.1f} in wide: x{k:.2f}; title {TITLE * k:.1f} pt, main {MAIN * k:.1f}, "
        f"small {SMALL * k:.1f}"
    )
    print(f"\n{'fig':4} {'what':48} {'split':10} {'ppl':>9}  run_id")
    for fig, what, split, ppl, run_id in log:
        print(f"{fig:4} {what:48} {split:10} {ppl:>9.3f}  {run_id}")
    return log


if __name__ == "__main__":
    main()
