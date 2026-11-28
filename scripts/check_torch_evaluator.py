"""A5 parity check (Colab GPU): TorchEvaluator against the sweeps' build path and their committed rows.

    python scripts/check_torch_evaluator.py [--splits val_subset val]

Three configs: uniform W4A4, W4A4 with top-k activations at 0.5%, and the joint setting (0.5% AWQ weight
protection + 0.5% top-k activations). Two comparisons for each:

1. Build path, in this session (must be EXACT on any GPU). The config is also built the way the A2-A4 sweeps
   build it (`apply_uniform_quant` on a copy that shares the block linears) and scored on val_subset with the
   same harness and batch size. `TorchEvaluator` (`apply_config`) must give the identical perplexity.
2. Committed rows. A quantized model's perplexity depends on the GPU type and the batch size, so a row is
   judged at TOL (1e-4 relative) only when both are the row's. In any other environment the row is still
   judged, at LOOSE (2%): enough to catch a wrong checkpoint, scores file or kernel, which the build-path
   comparison cannot (both paths share the loaded model and scores).

Prints seconds per evaluation and how many rows were judged at which tolerance. Exits 1 on any failure.
"""

import argparse
import time

from rlmpq.config import QuantConfig
from rlmpq.results import load_results

TOL = 1e-4  # relative; the row's own GPU type and batch size
LOOSE = 2e-2  # relative; any other environment


def row_env(r: dict) -> tuple:
    meta = r["config"]["meta"]
    return (meta.get("gpu"), meta.get("batch_size"))


def committed_row(path: str, split: str, here: tuple, **meta) -> dict:
    """The committed row for a config and split: one scored in this environment if there is one."""
    rows = [
        r
        for r in load_results(path)
        if r["split"] == split and all(r["config"]["meta"].get(k) == v for k, v in meta.items())
    ]
    rows = [r for r in rows if row_env(r) == here] or rows
    envs = {row_env(r) for r in rows}
    if len(envs) > 1:  # no row from this environment: compare with the earliest environment logged
        first = row_env(min(rows, key=lambda r: r["timestamp"]))
        rows = [r for r in rows if row_env(r) == first]
    if len({r["ppl"] for r in rows}) != 1:  # a deterministic config may have been logged twice
        raise SystemExit(
            f"{path}: {len(rows)} rows with differing ppl for {split} {meta}, expected one value"
        )
    return rows[0]


def sweep_path_ppl(ev, weight_frac: float, act_frac: float, split: str) -> float:
    """The config built the way the A2-A4 sweeps build it, scored like TorchEvaluator scores it."""
    from rlmpq.eval.perplexity import SEQ_LEN, wikitext2_eval
    from rlmpq.quant.apply import apply_uniform_quant, copy_sharing_block_linears

    model = copy_sharing_block_linears(ev.base)
    apply_uniform_quant(model, 4, 4, weight_frac=weight_frac, act_frac=act_frac, scores_fn=ev.scores_fn)
    return wikitext2_eval(model, ev.tok, split, SEQ_LEN, ev.batch_size).ppl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--splits", nargs="+", default=["val_subset", "val"], choices=["val_subset", "val"])
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    from rlmpq.evaluator import get_evaluator

    ev = get_evaluator("torch", device=a.device)
    here = (ev.env["gpu"], ev.batch_size)
    act = "results/final_act_path.jsonl"
    w4a4 = "results/final_uniform_w4a4.jsonl"
    checks = [
        ("uniform W4A4", 0.0, 0.0, lambda s: committed_row(w4a4, s, here)),
        (
            "W4A4 + act 0.5%",
            0.0,
            0.005,
            lambda s: committed_row(act, s, here, method="act_path_topk", setting="w4a4", act_frac=0.005),
        ),
        (
            "AWQ 0.5% + act 0.5%",
            0.005,
            0.005,
            lambda s: committed_row(act, s, here, method="act_path_topk", setting="w4a4_awq", act_frac=0.005),
        ),
    ]
    bad = strict = loose = 0
    print(f"this session: {here[0]}, batch size {here[1]}")
    for name, weight_frac, act_frac, expected in checks:
        cfg = QuantConfig.uniform(0.0, weight_frac=weight_frac, act_frac=act_frac)
        for split in a.splits:
            t0 = time.time()
            ppl = ev.evaluate(cfg, split).ppl
            dt = time.time() - t0
            row = expected(split)
            there = row_env(row)
            rel = abs(ppl - row["ppl"]) / row["ppl"]
            same = there == here
            tol = TOL if same else LOOSE
            strict, loose = strict + same, loose + (not same)
            ok = rel <= tol
            bad += not ok
            where = "same environment" if same else f"row from {there[0]}, batch size {there[1]}"
            print(
                f"{name:22} {split:10} ppl={ppl:.4f} committed={row['ppl']:.4f} rel={rel:.1e} "
                f"{'OK' if ok else 'MISMATCH'} at {tol:.0e} ({where}) ({dt:.1f}s)"
            )
        same_path = sweep_path_ppl(ev, weight_frac, act_frac, "val_subset")
        ppl = ev.evaluate(cfg, "val_subset").ppl
        ok = ppl == same_path
        bad += not ok
        print(
            f"{name:22} build path  apply_config {ppl!r} vs sweep path {same_path!r} "
            f"{'IDENTICAL' if ok else 'DIFFERENT'}"
        )
    print(
        f"committed rows judged: {strict} at {TOL:.0e} (same environment), {loose} at {LOOSE:.0e} (another)"
    )
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
