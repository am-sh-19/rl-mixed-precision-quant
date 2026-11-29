"""A3 joint grid: the same (weight_frac, act_frac) in every block, scored through TorchEvaluator.

Colab:  python scripts/run_joint_grid.py              # 25 grid cells + 4 noise-floor points, both val splits
        python scripts/run_joint_grid.py --controls   # channel-selection controls with activations protected
        python scripts/run_joint_grid.py --table      # print the tables from the logged rows (no torch)

Why: the A3 done-when ("ppl drops as weight_frac rises") was only tested with activations unprotected, where
the noise floor is about 4% and no trend is resolvable, or at one weight fraction (0.5%) with activations
protected. This sweeps WEIGHT_FRAC_GRID x ACT_FRAC_GRID so the weight path is read at fixed activation
protection, plus weight fractions 0.0102..0.0108 at act_frac 0.01 (configs that differ by one or two channels
per linear) as a noise floor. Weight channels are chosen by the A6 AWQ-style scores, activation outliers by
per-token top-k: exactly what TorchEvaluator builds for the search (apply_config), so these rows are also the
"best uniform allocation" baselines for B. --controls scores the same weight fraction with weight-norm scores
and with seeded random channels (independent per linear) at two cells with activations protected: what the
calibrated selection is worth there.

Rows go to results/final_joint_grid.jsonl (append-only) and are DIAGNOSTICS (budget_frac 0, never final):
several cells exceed the 5% and 10% budgets; the table marks them. Never touches the test split. A quantized
model's perplexity depends on the GPU type and the batch size, so every row carries the environment the
evaluator reports, the resume key includes it, and the table prints one block per environment and never
mixes them. Resumable: cells already logged for this environment and calibration draw are skipped unless
--force.
"""

import argparse
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path

from rlmpq.calib.salience import INDEX_PATH, SCORES_PATH
from rlmpq.config import ACT_FRAC_GRID, BUDGETS, TINYLLAMA, WEIGHT_FRAC_GRID, QuantConfig
from rlmpq.eval.provenance import fp16_reference
from rlmpq.evaluator import SPLITS, get_evaluator
from rlmpq.memory import FP16_BYTES, INDEX_BYTES, REF_TOKENS, budget_bytes
from rlmpq.results import RunRecord, load_results, log_result

NON_TEST_SPLITS = [s for s in SPLITS if s != "test"]
DEFAULT_OUT = "results/final_joint_grid.jsonl"
METHOD = "joint_grid"  # AWQ-style scores; controls are METHOD_wnorm and METHOD_random_layer
NOISE_ACT = 0.01  # the noise-floor points sit in this activation column
NOISE_WEIGHT_FRACS = (0.0102, 0.0104, 0.0106, 0.0108)  # next to weight_frac 0.01: one or two channels apart
CONTROL_CELLS = ((0.005, 0.01), (0.005, 0.02))  # the best cells under the 5% and 10% budgets
CONTROL_SCORES = ("wnorm", "random_layer")
RECOST_TOKENS = (256, 512, 1024, 2048)
SHARED_INPUTS = ({"q_proj", "k_proj", "v_proj"}, {"gate_proj", "up_proj"})  # linears reading one tensor
MIB = 2**20


def key(method, weight_frac, act_frac, seed, split, calib, env) -> tuple:
    return (method, weight_frac, act_frac, seed, split, calib, *env)


def row_env(r: dict) -> tuple:
    """(GPU, batch size, torch version) a row was scored with: rows are comparable only within one."""
    m = r["config"]["meta"]
    return (m.get("gpu"), m.get("batch_size"), m.get("torch"))


def row_key(r: dict) -> tuple:
    """Resume key of a logged row: a cell is done only for the same environment and calibration draw."""
    m = r["config"]["meta"]
    calib = m.get("calibration_ids_sha256")
    return key(r["method"], m["weight_frac"], m["act_frac"], m.get("seed"), r["split"], calib, row_env(r))


def cost_bytes(weight_frac: float, act_frac: float, ref_tokens: int, shared: bool) -> float:
    """memory.exception_bytes for a uniform config at another reference context, optionally storing the
    outliers of a tensor that several linears read (q/k/v, gate/up) once instead of once per linear."""
    total, seen = 0, set()
    for lin in TINYLLAMA.linears:
        total += round(weight_frac * lin.in_features) * (lin.out_features * FP16_BYTES + INDEX_BYTES)
        group = next((i for i, names in enumerate(SHARED_INPUTS) if lin.name in names), None)
        if shared and group is not None:
            if group in seen:
                continue
            seen.add(group)
        total += round(act_frac * lin.in_features) * ref_tokens * (FP16_BYTES + INDEX_BYTES)
    return float(TINYLLAMA.n_layers * total)


def committed_counterparts(split: str, root: str = "results") -> dict[tuple[float, float], dict]:
    """Rows of the earlier A2/A3/A4 sweeps (apply_uniform_quant path) that score a grid cell's model."""
    out: dict[tuple[float, float], dict] = {}
    for r in load_results(Path(root) / "final_weight_path.jsonl"):
        m = r["config"]["meta"]
        if r["split"] == split and r["method"] == "weight_path_awq" and r["config"]["a_bits"] == 4:
            out[(m["weight_frac"], 0.0)] = r
    for r in load_results(Path(root) / "final_act_path.jsonl"):
        m = r["config"]["meta"]
        if r["split"] == split and r["method"] in ("act_path_topk", "act_path_none"):
            if m["setting"] in ("w4a4", "w4a4_awq"):
                out[(m["weight_frac"], m["act_frac"])] = r
    for r in load_results(Path(root) / "final_uniform_w4a4.jsonl"):
        if r["split"] == split:
            out[(0.0, 0.0)] = r
    return out


def _blocks(rows: list[dict]) -> dict[tuple, list[dict]]:
    """Rows grouped so that nothing incomparable shares a block: one per environment, and one per
    calibration draw when several are present (rows without weight protection use no draw: in each)."""
    by_env: dict[tuple, list[dict]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["timestamp"]):  # the latest row wins if a cell was re-run
        by_env[row_env(r)].append(r)
    out = {}
    for env, rs in by_env.items():
        draws = sorted({d for r in rs if (d := r["config"]["meta"].get("calibration_ids_sha256"))})
        if len(draws) <= 1:
            out[(*env, draws[0][:12] if draws else None)] = rs
            continue
        for d in draws:
            out[(*env, d[:12])] = [
                r for r in rs if r["config"]["meta"].get("calibration_ids_sha256") in (None, d)
            ]
    return out


def _recost_lines(grid: dict) -> list[str]:
    lines = [
        "budget fit under other accounting (perplexities as measured; only the bytes are re-costed): "
        "best feasible cell vs best feasible activation-only cell, (weight_frac, act_frac) ppl"
    ]
    for shared in (False, True):
        for tokens in RECOST_TOKENS:
            parts = []
            for b in BUDGETS:
                cap = budget_bytes(TINYLLAMA, b)
                ok = {k: r["ppl"] for k, r in grid.items() if cost_bytes(*k, tokens, shared) <= cap}
                act = {k: p for k, p in ok.items() if k[0] == 0 and k[1] > 0}
                if not ok or not act:
                    parts.append(f"{b:.0%}: no activation-only cell fits")
                    continue
                best, best_act = min(ok, key=ok.get), min(act, key=act.get)
                gap = (act[best_act] - ok[best]) / act[best_act]
                winner = "activation-only is best" if best == best_act else f"joint {gap:.2%} lower"
                parts.append(f"{b:.0%}: {best} {ok[best]:.3f} vs {best_act} {act[best_act]:.3f}, {winner}")
            mark = " (the accounting in memory.py)" if not shared and tokens == REF_TOKENS else ""
            name = "shared inputs once" if shared else "per linear"
            lines.append(f"  {name:18} {tokens:>5} tokens{mark}: " + "; ".join(parts))
    return lines


def table_lines(rows: list[dict], split: str, root: str = "results") -> list[str]:
    """The sweep as text, one block per environment (and calibration draw): perplexity, bytes and budget
    fit, the weight trend in every activation column, the noise floor, the budget fit under other
    accounting, the channel-selection controls, and a cross-check against the earlier sweeps' rows."""
    rows = [r for r in rows if r["split"] == split and r["method"].startswith(METHOD)]
    if not any(r["method"] == METHOD for r in rows):
        return [f"no {METHOD} rows for split {split}"]
    blocks = _blocks(rows)
    budgets = [budget_bytes(TINYLLAMA, f) / MIB for f in BUDGETS]
    lines = []
    if len(blocks) > 1:
        lines.append(
            f"WARNING: {len(blocks)} environments or calibration draws. Never compare across blocks."
        )
    grids = {}
    for (gpu, batch, torch_v, draw), rs in blocks.items():
        cells = {}
        for r in rs:
            if r["method"] == METHOD:
                cells[(r["config"]["meta"]["weight_frac"], r["config"]["meta"]["act_frac"])] = r
        grid = {k: r for k, r in cells.items() if not r["config"]["meta"].get("noise_point")}
        grids[(gpu, batch, torch_v, draw)] = grid
        wfs, afs = sorted({w for w, _ in grid}), sorted({a for _, a in grid})
        lines.append(
            f"== {METHOD}, split={split}, gpu={gpu}, batch={batch}, torch={torch_v}, calibration={draw}, "
            f"{len(grid)} grid cells"
        )
        lines.append(
            f"perplexity; rows weight_frac, columns act_frac; ' ' fits the 5% budget ({budgets[0]:.1f} MiB), "
            f"'+' only the 10% budget ({budgets[1]:.1f} MiB), 'x' neither"
        )
        lines.append(f"{'w / a':>8}" + "".join(f"{a:>12}" for a in afs))
        for w in wfs:
            out = f"{w:>8}"
            for a in afs:
                r = grid.get((w, a))
                if r is None:
                    out += f"{'-':>12}"
                    continue
                mib = r["exception_bytes"] / MIB
                mark = " " if mib <= budgets[0] else "+" if mib <= budgets[1] else "x"
                out += f"{r['ppl']:>11.3f}{mark}"
            lines.append(out)
        lines.append(f"exception MiB (memory.py, {REF_TOKENS} tokens, per linear)")
        for w in wfs:
            row = [grid.get((w, a)) for a in afs]
            mibs = "".join(f"{'-':>12}" if r is None else f"{r['exception_bytes'] / MIB:>12.1f}" for r in row)
            lines.append(f"{w:>8}" + mibs)
        noise = [
            r["ppl"] for (w, a), r in cells.items() if a == NOISE_ACT and w in (0.01, *NOISE_WEIGHT_FRACS)
        ]
        if len(noise) >= 3:
            lines.append(
                f"channel-perturbation spread: {len(noise)} near-identical configs at act_frac {NOISE_ACT} "
                f"(weight_frac 0.0100..0.0108) span {min(noise):.3f}..{max(noise):.3f}, "
                f"{(max(noise) - min(noise)) / min(noise):.2%} (one column; not the GPU or batch-size effect)"
            )
        lines.append("weight trend in each activation column (weight_frac 0 -> largest):")
        for a in afs:
            series = [(w, grid[(w, a)]["ppl"]) for w in wfs if (w, a) in grid]
            if len(series) < 2:
                continue
            ppls = [p for _, p in series]
            falls = all(b < x for x, b in zip(ppls, ppls[1:], strict=False))
            best_w, best = min(series, key=lambda s: s[1])
            lines.append(
                f"  act_frac {a}: {' -> '.join(f'{p:.3f}' for p in ppls)}; falls at every step: {falls}; "
                f"best at {best_w}, {(ppls[0] - best) / ppls[0]:.2%} below weight_frac {series[0][0]}"
            )
        lines += _recost_lines(grid)
        controls = defaultdict(list)
        for r in rs:
            m = r["config"]["meta"]
            if r["method"] != METHOD:
                controls[(m["weight_frac"], m["act_frac"], m["weight_score"])].append(r)
        if controls:
            lines.append("channel-selection controls (same weight_frac, other ways to choose the channels):")
            for w, a in sorted({(k[0], k[1]) for k in controls}):
                parts = [f"none {grid[(0.0, a)]['ppl']:.3f}" if (0.0, a) in grid else "none -"]
                parts.append(f"awq {grid[(w, a)]['ppl']:.3f}" if (w, a) in grid else "awq -")
                for score in CONTROL_SCORES:
                    ppls = [r["ppl"] for r in controls.get((w, a, score), [])]
                    if len(ppls) > 1:
                        sd = statistics.stdev(ppls)
                        parts.append(f"{score} {statistics.mean(ppls):.3f} +-{sd:.3f} (n={len(ppls)})")
                    elif ppls:
                        parts.append(f"{score} {ppls[0]:.3f}")
                ids = ",".join(r["run_id"] for s in CONTROL_SCORES for r in controls.get((w, a, s), []))
                lines.append(f"  (w {w}, a {a}): " + "; ".join(parts) + f"  [{ids}]")
        ref = committed_counterparts(split, root)
        both = [(k, cells[k]["ppl"], ref[k]) for k in sorted(cells) if k in ref]
        same = [x for x in both if row_env(x[2])[:2] == (gpu, batch)]
        if both and not same:
            lines.append(
                "cross-check with the earlier sweeps' rows: skipped, they are from another environment"
            )
        if same:
            rels = [abs(p - r["ppl"]) / r["ppl"] for _, p, r in same]
            lines.append(
                f"cross-check with the earlier sweeps' rows (other build path, same GPU and batch size): "
                f"{len(same)} cells, {sum(x <= 1e-4 for x in rels)} within 1e-4, "
                f"largest relative difference {max(rels):.1e}"
            )
            for (k, p, r), x in zip(same, rels, strict=True):
                lines.append(f"  (w {k[0]}, a {k[1]}): {p:.4f} vs {r['ppl']:.4f} ({r['run_id']}), {x:.1e}")
    names = list(grids)
    for other in names[1:]:
        first, second = grids[names[0]], grids[other]
        shared = sorted(set(first) & set(second))
        if shared:
            rels = [abs(second[k]["ppl"] - first[k]["ppl"]) / first[k]["ppl"] for k in shared]
            ids = ", ".join(
                f"{k}: {first[k]['run_id']}/{second[k]['run_id']} {x:.2%}"
                for k, x in zip(shared, rels, strict=True)
            )
            lines.append(
                f"same cells, {names[0][:3]} vs {other[:3]}: {len(shared)} cells, relative difference "
                f"{min(rels):.2%} to {max(rels):.2%}  [{ids}]"
            )
    return lines


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        import torch

        torch.cuda.synchronize()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--weight-fracs", type=float, nargs="+", default=list(WEIGHT_FRAC_GRID))
    p.add_argument("--act-fracs", type=float, nargs="+", default=list(ACT_FRAC_GRID))
    p.add_argument("--no-noise", action="store_true", help="skip the noise-floor points")
    p.add_argument(
        "--controls", action="store_true", help="score the channel-selection controls, not the grid"
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="seeds of the random control")
    p.add_argument(
        "--channel-scores", default=SCORES_PATH, help="A6 npz (its calib_c4_index.json sits next to it)"
    )
    p.add_argument("--splits", nargs="+", default=["val_subset", "val"], choices=NON_TEST_SPLITS)
    p.add_argument("--force", action="store_true", help="re-run cells already present in --out")
    p.add_argument(
        "--table", action="store_true", help="only print the tables from --out (no model, no torch)"
    )
    a = p.parse_args()
    if a.table:
        for split in a.splits:
            print("\n".join(table_lines(load_results(a.out), split)))
        return
    if any(fp16_reference(s) is None for s in a.splits):  # TorchEvaluator would silently skip its token check
        p.error("no fp16 rows in results/final_fp16.jsonl for these splits: run from the repository root.")
    index = Path(a.channel_scores).with_name(Path(INDEX_PATH).name)
    if not index.exists():
        p.error(f"{index} not found: rows could not record which calibration draw made the scores")
    recipe = json.loads(index.read_text())
    calib_hash, calib_seed = recipe["ids_sha256"], recipe["seed"]

    ev = get_evaluator("torch", device=a.device, scores_path=a.channel_scores, batch_size=a.batch_size)
    if ev.calibration_sha != calib_hash:
        raise SystemExit(
            "the evaluator loaded a different calibration draw than the index next to the scores"
        )
    env = (ev.env["gpu"], ev.batch_size, ev.env.get("torch"))  # what the evaluator reports, not a re-query
    done = set() if a.force else {row_key(r) for r in load_results(a.out) if r["method"].startswith(METHOD)}

    # (score, seed, weight_frac, act_frac, noise_point)
    if a.controls:
        from rlmpq.quant.channels import random_layer_scores, weight_norm_scores

        cells = [("wnorm", None, w, x, False) for w, x in CONTROL_CELLS]
        cells += [("random_layer", s, w, x, False) for w, x in CONTROL_CELLS for s in a.seeds]
    else:
        cells = [("awq", None, w, x, False) for x in a.act_fracs for w in a.weight_fracs]
        if not a.no_noise:
            have = {(w, x) for _, _, w, x, _ in cells}
            cells += [
                ("awq", None, w, NOISE_ACT, True) for w in NOISE_WEIGHT_FRACS if (w, NOISE_ACT) not in have
            ]
    awq_scores = ev.scores_fn
    for score, seed, weight_frac, act_frac, noise_point in cells:
        method = METHOD if score == "awq" else f"{METHOD}_{score}"
        calib = calib_hash if score == "awq" and weight_frac else None  # only AWQ scores use calibration data
        todo = [s for s in a.splits if key(method, weight_frac, act_frac, seed, s, calib, env) not in done]
        if not todo:
            continue
        if score == "wnorm":
            ev.use_scores(weight_norm_scores)
        elif score == "random_layer":
            ev.use_scores(lambda w, k, seed=seed: random_layer_scores(w, seed, k))
        else:
            ev.use_scores(awq_scores)
        for i, split in enumerate(todo):
            cfg = QuantConfig.uniform(0.0, weight_frac=weight_frac, act_frac=act_frac)
            _sync(a.device)
            t0 = time.time()
            res = ev.evaluate(cfg, split)
            _sync(a.device)
            dt = time.time() - t0
            print(
                f"{score:12} seed={seed!s:4} weight_frac={weight_frac:<7} act_frac={act_frac:<6} {split:10} "
                f"ppl={res.ppl:10.4f} exceptions={res.exception_bytes / MIB:6.1f} MiB ({dt:.1f}s)",
                flush=True,
            )
            cfg.meta = {
                **res.extra,  # the evaluator's own record: tokens, GPU, versions, batch size, model revision
                "method": method,
                "weight_frac": weight_frac,
                "act_frac": act_frac,
                "weight_score": score if weight_frac else None,
                "seed": seed,
                "act_select": "topk",
                "noise_point": noise_point,
                "control": score != "awq",
                "calibration_ids_sha256": calib,
                "eval_s": round(dt, 2),
                "build_included": i == 0,  # the model is built once per cell, on its first split
            }
            build = "incl. model build" if i == 0 else "model reused"
            log_result(
                RunRecord(
                    method=method,
                    evaluator=ev.name,
                    budget_frac=0.0,
                    seed=calib_seed if calib else (seed or 0),  # calibration draw's seed, or the control's
                    split=split,
                    ppl=res.ppl,
                    exception_bytes=res.exception_bytes,
                    config=cfg.to_dict(),
                    notes=f"{dt:.1f}s evaluate ({build}), {env[0]}; A3 joint grid; deterministic, 1 run",
                ),
                a.out,
            )
    ev.use_scores(awq_scores)
    for split in a.splits:
        print("\n".join(table_lines(load_results(a.out), split)))


if __name__ == "__main__":
    main()
