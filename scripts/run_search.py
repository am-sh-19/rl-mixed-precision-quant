"""Run one search method at one budget and log every evaluated config.

python scripts/run_search.py --method static --budget 0.05 --evaluator stub
python scripts/run_search.py --method random --budget 0.10 --n 64 --seed 1 --evaluator torch
"""

import argparse
import time

from rlmpq.baselines.search import random_search, static_saliency
from rlmpq.config import QuantConfig
from rlmpq.evaluator import get_evaluator
from rlmpq.results import RunRecord, log_result


def rec(method, ev, budget, seed, cfg, res, split, **kw):
    config = cfg.to_dict()
    config["meta"] = {**config["meta"], **res.extra}  # evaluator provenance: token and calibration hashes
    return RunRecord(
        method=method,
        evaluator=ev.name,
        budget_frac=budget,
        seed=seed,
        split=split,
        ppl=res.ppl,
        exception_bytes=res.exception_bytes,
        latency_ms=res.latency_ms,
        peak_mem_bytes=res.peak_mem_bytes,
        config=config,
        **kw,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=["uniform_w4a4", "static", "random", "rl_joint"], required=True)
    p.add_argument("--budget", type=float, default=0.05)
    p.add_argument("--evaluator", default="stub", choices=["stub", "torch"])
    p.add_argument("--device", default="cuda", help="torch evaluator only")
    p.add_argument("--n", type=int, default=64, help="configs to evaluate (random)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/runs.jsonl")
    p.add_argument(
        "--final-split",
        default="val",
        choices=["val", "test"],
        help="split for the selected config. Use test only for final numbers.",
    )
    a = p.parse_args()

    ev = get_evaluator(a.evaluator, **({"device": a.device} if a.evaluator == "torch" else {}))
    t0 = time.time()
    if a.method == "uniform_w4a4":
        cfg, trials = QuantConfig.uniform(a.budget), []
    elif a.method == "static":
        cfg, trials = static_saliency(ev.salience(), a.budget), []
    elif a.method == "random":
        cfg, _, trials = random_search(ev, a.budget, a.n, a.seed)
    else:
        raise SystemExit("rl_joint: implement rlmpq.rl.train_ppo (task B4)")
    wall = time.time() - t0

    for c, r in trials:
        log_result(rec(a.method, ev, a.budget, a.seed, c, r, "val_subset"), a.out)
    final = ev.evaluate(cfg, split=a.final_split)
    log_result(
        rec(
            a.method,
            ev,
            a.budget,
            a.seed,
            cfg,
            final,
            a.final_split,
            is_final=True,
            n_configs_evaluated=max(len(trials), 1),
            search_wall_s=wall,
        ),
        a.out,
    )
    print(
        f"{a.method} budget={a.budget} {a.final_split} ppl={final.ppl:.2f} "
        f"exceptions={final.exception_bytes / 2**20:.1f} MiB evaluator={ev.name}"
    )


if __name__ == "__main__":
    main()
