"""A5 parity check (Colab GPU): TorchEvaluator reproduces committed rows built by the A2/A4 sweeps.

    python scripts/check_torch_evaluator.py [--split val_subset val]

Scores three configs through `TorchEvaluator` (apply_config path) and compares each with the committed row
of the same model: uniform W4A4, W4A4 with top-k activations at 0.5%, and the joint setting (0.5% AWQ
weight protection + 0.5% top-k activations). They must agree to 1e-4 relative (the evaluation is
deterministic and the sweeps ran the same kernels). Prints seconds per evaluation. Exits 1 on any mismatch.
"""

import argparse
import time

from rlmpq.config import QuantConfig
from rlmpq.results import load_results


def committed_ppl(path: str, split: str, **meta) -> float:
    rows = [
        r
        for r in load_results(path)
        if r["split"] == split and all(r["config"]["meta"].get(k) == v for k, v in meta.items())
    ]
    if len({r["ppl"] for r in rows}) != 1:  # a deterministic config may have been logged twice
        raise SystemExit(
            f"{path}: {len(rows)} rows with differing ppl for {split} {meta}, expected one value"
        )
    return rows[0]["ppl"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--splits", nargs="+", default=["val_subset", "val"], choices=["val_subset", "val"])
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    from rlmpq.evaluator import get_evaluator

    ev = get_evaluator("torch", device=a.device)
    act = "results/final_act_path.jsonl"
    checks = [
        (
            "uniform W4A4",
            QuantConfig.uniform(0.0),
            lambda s: committed_ppl("results/final_uniform_w4a4.jsonl", s),
        ),
        (
            "W4A4 + act 0.5%",
            QuantConfig.uniform(0.0, act_frac=0.005),
            lambda s: committed_ppl(act, s, method="act_path_topk", setting="w4a4", act_frac=0.005),
        ),
        (
            "AWQ 0.5% + act 0.5%",
            QuantConfig.uniform(0.0, weight_frac=0.005, act_frac=0.005),
            lambda s: committed_ppl(act, s, method="act_path_topk", setting="w4a4_awq", act_frac=0.005),
        ),
    ]
    bad = 0
    for name, cfg, expected in checks:
        for split in a.splits:
            t0 = time.time()
            ppl = ev.evaluate(cfg, split).ppl
            ref = expected(split)
            ok = abs(ppl - ref) <= 1e-4 * ref
            bad += not ok
            verdict = "OK" if ok else "MISMATCH"
            dt = time.time() - t0
            print(f"{name:22} {split:10} ppl={ppl:.4f} committed={ref:.4f} {verdict} ({dt:.1f}s)")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
