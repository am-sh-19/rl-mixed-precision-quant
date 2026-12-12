"""B12 proxy: per-block output error of committed configurations on calibration text (no WikiText-2).

python scripts/block_error.py --exp-id B12.1-26 --run-ids a2e85e4a f706bcef ... --match-env results/B9.2.jsonl

The calibration windows are the committed C4 draw (results/calib_c4_index.json), rebuilt from the stream and
checked against its hash; the first N_PROXY_SEQS of them are used. One row per configuration goes to
results/<step>_proxy.jsonl with both variants' per-block errors and their sums (the registered scalar).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rlmpq.calib.salience import c4_calibration_batches
from rlmpq.config import QuantConfig
from rlmpq.eval.block_error import block_errors
from rlmpq.eval.perplexity import ids_sha256
from rlmpq.eval.provenance import assert_env_matches, evaluator_env
from rlmpq.evaluator import get_evaluator
from rlmpq.results import load_results
from run_search import EXP_ID
from window_rescore import find_row

N_PROXY_SEQS = 16  # 16 x 512 = 8192 calibration tokens per configuration


def proxy_row(ev, row: dict, ids, exp_id: str) -> dict:
    cfg = QuantConfig.from_dict(row["config"])
    errs = block_errors(ev.base, ev.build(cfg), ids, ev.batch_size)
    return {
        "exp_id": exp_id,
        "selected_from": row["run_id"],
        "selected_from_exp_id": row["config"]["meta"].get("exp_id"),
        "method": row["method"],
        "cfg_key": cfg.key(),
        "n_seqs": int(len(ids)),
        "calib_ids_sha256": ids_sha256(ids),
        "per_block": {k: [float(x) for x in v] for k, v in errs.items()},
        "proxy": {k: float(sum(v)) for k, v in errs.items()},
        **evaluator_env(ev),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp-id", required=True)
    p.add_argument("--run-ids", nargs="+", required=True, help="committed rows whose configurations to score")
    p.add_argument("--out", default=None, help="default results/<step>_proxy.jsonl")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--match-env", default=None)
    a = p.parse_args(argv)
    if not EXP_ID.fullmatch(a.exp_id):
        raise SystemExit(f"experiment ID must look like B12.1-26, got {a.exp_id!r}")
    out = Path(a.out or f"results/{a.exp_id.split('-')[0]}_proxy.jsonl")
    rows = [find_row(r) for r in a.run_ids]  # every source exists before any GPU work
    ev = get_evaluator("torch", device=a.device, batch_size=a.batch_size)
    if a.match_env:
        assert_env_matches(ev, load_results(a.match_env, allow_stub=True), a.match_env)
    ids, meta = c4_calibration_batches(ev.tok)
    if meta["ids_sha256"] != ev.calibration_sha:
        raise SystemExit("rebuilt calibration windows do not match the committed draw")
    ids = ids[:N_PROXY_SEQS]
    done = {r["selected_from"] for r in load_results(out, allow_stub=True)} if out.exists() else set()
    for row in rows:
        if row["run_id"] in done:
            continue
        r = proxy_row(ev, row, ids, a.exp_id)
        with out.open("a") as f:
            f.write(json.dumps(r) + "\n")
        print(
            f"{row['run_id']} propagated={r['proxy']['propagated']:.5f} "
            f"separable={r['proxy']['separable']:.5f}"
        )


if __name__ == "__main__":
    main()
