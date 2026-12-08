"""B12.4-01: the exact allocation under the separable block-error proxy, scored on validation.

python scripts/b12_knapsack.py --exp-id B12.4-01 --match-env results/B9.2.jsonl

For each of RL v3's nine per-block choices (FINE_ACTIONS), the configuration with that choice in every block
gives every block's separable error for that choice: a 22 x 9 table from nine proxy passes, saved to
results/<step>_table.json. The table is solved exactly under the 5% budget (baselines/proxy_knapsack.py),
and the one resulting configuration is evaluated once on full validation and recorded as the method's
final validation row (method proxy_knapsack). Test is scored later, once, with score_test.py.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from block_error import N_PROXY_SEQS
from rlmpq.baselines.proxy_knapsack import solve_knapsack
from rlmpq.calib.salience import c4_calibration_batches
from rlmpq.config import LayerAlloc, QuantConfig
from rlmpq.eval.block_error import block_errors
from rlmpq.eval.perplexity import ids_sha256
from rlmpq.eval.provenance import assert_env_matches
from rlmpq.evaluator import get_evaluator
from rlmpq.memory import budget_bytes, is_feasible, layer_exception_bytes
from rlmpq.results import load_results
from rlmpq.rl.controller import SearchController
from rlmpq.rl.env import FINE_ACTIONS
from run_search import EXP_ID

BUDGET = 0.05


def knapsack_config(err: np.ndarray, budget_frac: float = BUDGET) -> tuple[QuantConfig, list[int]]:
    """The exact allocation under `err` [blocks, FINE_ACTIONS] and the choice index of each block."""
    spec = QuantConfig.uniform(budget_frac).model
    costs = np.array([layer_exception_bytes(spec, LayerAlloc(w, a)) for w, a in FINE_ACTIONS])
    pick = solve_knapsack(err, costs, budget_bytes(spec, budget_frac))
    cfg = QuantConfig(budget_frac, [LayerAlloc(*FINE_ACTIONS[i]) for i in pick])
    if not is_feasible(cfg):
        raise AssertionError("knapsack allocation exceeds the budget")
    return cfg, pick


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp-id", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--match-env", default=None)
    a = p.parse_args(argv)
    if not EXP_ID.fullmatch(a.exp_id):
        raise SystemExit(f"experiment ID must look like B12.4-01, got {a.exp_id!r}")
    step = a.exp_id.split("-")[0]
    out, table_path = Path(f"results/{step}.jsonl"), Path(f"results/{step}_table.json")
    ev = get_evaluator("torch", device=a.device, batch_size=a.batch_size)
    if a.match_env:
        assert_env_matches(ev, load_results(a.match_env, allow_stub=True), a.match_env)
    t0 = time.time()
    ids, meta = c4_calibration_batches(ev.tok)
    if meta["ids_sha256"] != ev.calibration_sha:
        raise SystemExit("rebuilt calibration windows do not match the committed draw")
    ids = ids[:N_PROXY_SEQS]
    cols = []
    for w, act in FINE_ACTIONS:
        errs = block_errors(ev.base, ev.build(QuantConfig.uniform(BUDGET, w, act)), ids, ev.batch_size)
        cols.append(errs["separable"])
        print(f"choice {w:.3%} weights + {act:.2%} activations: separable sum {errs['separable'].sum():.5f}")
    err = np.stack(cols, axis=1)  # [blocks, choices]
    table_path.write_text(
        json.dumps(
            {
                "exp_id": a.exp_id,
                "actions": FINE_ACTIONS,
                "separable": err.tolist(),
                "n_seqs": int(len(ids)),
                "calib_ids_sha256": ids_sha256(ids),
            },
            indent=1,
        )
    )
    cfg, pick = knapsack_config(err)
    cfg.meta.update(
        {
            "exp_id": a.exp_id,
            "proxy_separable_sum": float(sum(err[l, k] for l, k in enumerate(pick))),
            "proxy_table": str(table_path),
            "proxy_passes": len(FINE_ACTIONS),
        }
    )
    controller = SearchController(ev, "proxy_knapsack", BUDGET, seed=0, runs_path=out, final_out=None)
    res = controller.ev.evaluate(cfg, split="val")
    rec = controller.record_final(
        cfg,
        res,
        split="val",
        n_configs_evaluated=1,
        search_wall_s=time.time() - t0,
        notes=f"{a.exp_id}: exact allocation under the separable block-error proxy "
        f"({len(FINE_ACTIONS)} proxy passes, 1 perplexity evaluation)",
    )
    print(f"{a.exp_id} proxy_knapsack val ppl={rec.ppl:.3f} run_id={rec.run_id} -> {out}")
    print("allocation:", [(x.weight_frac, x.act_frac) for x in cfg.allocs])


if __name__ == "__main__":
    main()
