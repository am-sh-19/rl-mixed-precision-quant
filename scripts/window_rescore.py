"""Rescore a committed configuration on full validation and keep the loss of every window.

python scripts/window_rescore.py --run-id a2e85e4a --exp-id B10.4-01 --match-env results/B9.2.jsonl

The source is any committed row with this run_id: a final validation row (a method's pick) or a trial row
of a search (`*.trials.jsonl`, e.g. a uniform split that was not picked). The configuration is taken from
the row as is. Validation only: test is never evaluated here. When the source is itself a validation row,
the rescored perplexity must reproduce it (relative difference recorded; above 1e-6 the run stops) when the
source was scored in the same environment; otherwise the difference is only recorded.
The row, with `window_nll`, goes to results/<step>.jsonl; window_intervals.py compares such rows.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

from rlmpq.config import QuantConfig, get_model_spec
from rlmpq.eval.provenance import (
    assert_env_matches,
    assert_same_tokens,
    eval_meta,
    evaluator_env,
    fp16_reference,
)
from rlmpq.evaluator import get_evaluator
from rlmpq.memory import exception_bytes
from rlmpq.results import RunRecord, load_results
from run_search import EXP_ID
from score_test import _committed


def find_row(run_id: str, results_dir: str | Path = "results", committed_only: bool = True) -> dict:
    """The single committed row with this run_id (runs.jsonl is not a record). Step and final files come
    first; trial logs (`*.trials.jsonl`, which repeat a search's picked row) are searched only if those
    have none."""
    tracked = _committed(results_dir) if committed_only else None
    files = [
        p
        for p in sorted(Path(results_dir).glob("*.jsonl"))
        if (tracked is None or p.name in tracked) and p.name != "runs.jsonl"
    ]
    hits: list[dict] = []
    for trials in (False, True):
        hits = [
            r
            for p in files
            if p.name.endswith(".trials.jsonl") == trials
            for r in load_results(p)
            if r.get("run_id") == run_id
        ]
        if hits:
            break
    if len(hits) != 1:
        raise ValueError(f"expected one row with run_id {run_id} in {results_dir}/, found {len(hits)}")
    if hits[0].get("evaluator") != "torch":
        raise ValueError(f"run {run_id} is not from the torch evaluator")
    return hits[0]


def rescore(ev, row: dict, exp_id: str, out: str | Path, match_env: str | Path | None = None) -> dict:
    """Evaluate `row`'s configuration on full validation with per-window losses; append and return the row."""
    from rlmpq.eval.perplexity import SEQ_LEN, VAL_SUBSET_WINDOWS, wikitext2_eval

    if not EXP_ID.fullmatch(exp_id):
        raise ValueError(f"experiment ID must look like B10.4-01 (task.step-run), got {exp_id!r}")
    src = row["config"]["meta"]
    assert_env_matches(ev, load_results(out, allow_stub=True), str(out))
    if match_env is not None:
        assert_env_matches(ev, load_results(match_env, allow_stub=True), str(match_env))
    source = src.get("exp_id") or row["method"]
    meta = {"exp_id": exp_id, "selected_from": row["run_id"], "selected_from_exp_id": src.get("exp_id")}
    cfg = QuantConfig.from_dict({**row["config"], "meta": meta})
    if cfg.key() != QuantConfig.from_dict(row["config"]).key():
        raise AssertionError(f"{row['run_id']}: configuration changed on reload")

    if src.get("calibration_ids_sha256") != ev.calibration_sha:
        raise SystemExit(f"{row['run_id']}: calibration data differs from the run that scored it")
    res = wikitext2_eval(ev.build(cfg), ev.tok, "val", SEQ_LEN, ev.batch_size, keep_windows=True)
    ref = fp16_reference("val", model_id=cfg.model.hf_id)
    if ref is not None:
        assert_same_tokens(ref, res, "val")
    if len(res.window_nll) != res.n_windows:
        raise AssertionError(f"{len(res.window_nll)} window losses for {res.n_windows} windows")
    if not math.isclose(math.exp(sum(res.window_nll) / res.n_tokens), res.ppl, rel_tol=1e-5):
        raise AssertionError("window losses do not add up to the perplexity")
    # The source's own score must come back: full validation, or the quick subset (its first windows,
    # scored in the same batches) for a trial row.
    if row.get("split") == "val":
        again = res.ppl
    elif row.get("split") == "val_subset":
        k = VAL_SUBSET_WINDOWS
        again = math.exp(sum(res.window_nll[:k]) / (k * (res.n_tokens // res.n_windows)))
    else:
        raise ValueError(f"{row['run_id']}: source split {row.get('split')!r} is not val or val_subset")
    meta["source_ppl_rel_diff"] = abs(again / row["ppl"] - 1.0)
    # A source scored with other library versions cannot reproduce exactly: record how far it moved instead.
    same_env = all(src.get(k) == v for k, v in evaluator_env(ev).items())
    meta["source_env_matches"] = same_env
    if same_env and not math.isclose(again, row["ppl"], rel_tol=1e-6):
        raise SystemExit(f"{row['run_id']}: {row['split']} ppl {again!r} does not reproduce {row['ppl']!r}")

    spec = getattr(ev, "spec", None)
    extra = {} if spec is None else {"dtype": spec.dtype, "bos_policy": ev.bos_policy}
    cfg.meta |= {
        "calibration_ids_sha256": ev.calibration_sha,
        **eval_meta(res, ev.batch_size, ev.env, **extra),
    }
    rec = RunRecord(
        method=row["method"],
        evaluator=ev.name,
        budget_frac=row["budget_frac"],
        seed=row["seed"],
        split="val",
        ppl=res.ppl,
        exception_bytes=exception_bytes(cfg),
        config=cfg.to_dict(),
        notes=f"{exp_id}: per-window validation losses of {row['run_id']} ({source})",
    )
    out_row = asdict(rec) | {"window_nll": list(res.window_nll)}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with Path(out).open("a") as f:
        f.write(json.dumps(out_row) + "\n")
    return out_row


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True, help="run_id of a committed validation or trial row")
    p.add_argument("--exp-id", required=True, help="run ID in docs/EXPERIMENTS.md, e.g. B10.4-01")
    p.add_argument("--out", default=None, help="output JSONL (default results/<step>.jsonl)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--match-env", default=None, help="step file whose environment this run must match")
    p.add_argument("--offload-base", action="store_true", help="keep the base model in CPU RAM (7B on an L4)")
    a = p.parse_args(argv)

    row = find_row(a.run_id)
    out = a.out or f"results/{a.exp_id.split('-')[0]}.jsonl"
    spec = get_model_spec(row["config"]["model"])  # the model the source row was scored on
    ev = get_evaluator(
        "torch", device=a.device, batch_size=a.batch_size, model=spec, offload_base=a.offload_base
    )
    r = rescore(ev, row, a.exp_id, out, match_env=a.match_env)
    print(f"{a.exp_id} {r['method']} seed={r['seed']} val ppl={r['ppl']:.3f} from {a.run_id} -> {out}")


if __name__ == "__main__":
    main()
