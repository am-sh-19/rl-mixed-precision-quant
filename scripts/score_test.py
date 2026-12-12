"""Score a configuration already picked on validation on the WikiText-2 test split, once.

python scripts/score_test.py --run-id 3afcf537 --exp-id B9.2-02 --evaluator torch

The source row is a committed `is_final` validation row; test then measures exactly the configuration the
validation table reports, with no further selection. The row goes to results/<step>.jsonl, and the
SearchController guard refuses a second test score for the same (method, budget, seed) anywhere in results/.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from rlmpq.config import QuantConfig, get_model_spec
from rlmpq.eval.provenance import assert_env_matches, fp16_reference, row_env
from rlmpq.evaluator import Evaluator, get_evaluator
from rlmpq.results import RunRecord, load_results
from rlmpq.rl.controller import _RUN_META_KEYS, SearchController
from run_search import EXP_ID


def _committed(results_dir: str | Path) -> set[str]:
    """Names of files in results_dir that git tracks and that match HEAD (no uncommitted rows)."""
    git = ["git", "-C", str(results_dir)]
    tracked = subprocess.check_output([*git, "ls-files", "."], text=True).split()
    diff = [*git, "diff", "--name-only", "--relative", "HEAD", "--", "."]
    changed = subprocess.check_output(diff, text=True)
    return {Path(n).name for n in tracked} - {Path(n).name for n in changed.split()}


def find_val_row(run_id: str, results_dir: str | Path = "results", committed_only: bool = True) -> dict:
    """The single final validation row with this run_id across results/*.jsonl. Only committed files count:
    untracked files and tracked files with uncommitted rows are skipped, as are trial logs and runs.jsonl."""
    tracked = _committed(results_dir) if committed_only else None
    hits = [
        r
        for p in sorted(Path(results_dir).glob("*.jsonl"))
        if not p.name.endswith(".trials.jsonl") and p.name != "runs.jsonl"
        if tracked is None or p.name in tracked
        for r in load_results(p)
        if r.get("run_id") == run_id
    ]
    if len(hits) != 1:
        raise ValueError(f"expected one row with run_id {run_id} in {results_dir}/, found {len(hits)}")
    row = hits[0]
    if not (row.get("is_final") is True and row.get("split") == "val" and row.get("evaluator") == "torch"):
        raise ValueError(f"run {run_id} is not a final validation row from the torch evaluator")
    return row


def score_test(
    evaluator: Evaluator,
    row: dict,
    exp_id: str,
    out: str | Path,
    force_test: bool = False,
    match_env: str | Path | None = None,
) -> RunRecord:
    """Evaluate `row`'s configuration on test and record it as the final test row for its method and seed."""
    if not EXP_ID.fullmatch(exp_id):
        raise ValueError(f"experiment ID must look like B9.2-01 (task.step-run), got {exp_id!r}")
    src = row["config"]["meta"]
    # Keep the search's own settings; evaluation provenance is rewritten by the test evaluation.
    meta = {k: v for k, v in src.items() if k in _RUN_META_KEYS and k != "exp_id"}
    meta |= {"exp_id": exp_id, "selected_from": row["run_id"], "selected_from_exp_id": src.get("exp_id")}
    cfg = QuantConfig.from_dict({**row["config"], "meta": meta})

    controller = SearchController(
        evaluator=evaluator,
        method=row["method"],
        budget_frac=row["budget_frac"],
        seed=row["seed"],
        runs_path=out,
        final_out=out,
    )
    controller.assert_can_record_test(force_test=force_test)  # before the evaluation, not only after
    # One step's rows share one software environment (library versions alone move perplexity): checked
    # before evaluating, so a mismatch never spends the single test score.
    assert_env_matches(evaluator, load_results(out, allow_stub=True), str(out))
    if match_env is not None:
        assert_env_matches(evaluator, load_results(match_env, allow_stub=True), str(match_env))
    if evaluator.name == "torch":
        env = getattr(evaluator, "env", None) or {}
        now = (env.get("gpu"), getattr(evaluator, "batch_size", None), env.get("torch"))
        if now != row_env(row):
            raise SystemExit(f"{row['run_id']} was scored in {row_env(row)} (GPU, batch, torch), not {now}")

    res = controller.ev.evaluate(cfg, split="test")
    if evaluator.name == "torch":
        calib = src.get("calibration_ids_sha256")
        if calib and res.extra.get("calibration_ids_sha256") != calib:
            raise SystemExit(f"{row['run_id']}: calibration data differs from the validation run")
        ref = fp16_reference("test", model_id=cfg.model.hf_id)
        if ref is not None:
            want = (ref["config"]["meta"].get("token_sha256"), ref["config"]["meta"].get("n_windows"))
            if (res.extra.get("token_sha256"), res.extra.get("n_windows")) != want:
                raise SystemExit(f"test: scored different tokens than the fp16 row {ref['run_id']}")

    return controller.record_final(
        cfg,
        res,
        split="test",
        n_configs_evaluated=row.get("n_configs_evaluated") or 1,
        search_wall_s=row.get("search_wall_s") or 0.0,
        notes=f"{exp_id}: test score of {row['run_id']} ({src.get('exp_id') or row['method']})",
        force_test=force_test,
    )


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-id", required=True, help="run_id of the committed final validation row")
    p.add_argument("--exp-id", required=True, help="run ID in docs/EXPERIMENTS.md, e.g. B9.2-01")
    p.add_argument("--out", default=None, help="output JSONL (default results/<step>.jsonl)")
    p.add_argument("--results-dir", default="results", help="directory to look up committed validation rows")
    p.add_argument("--evaluator", default="torch", choices=["torch"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument(
        "--offload-base",
        action="store_true",
        help="keep FP16 base model on CPU RAM (required for 7B+ models on 24 GB GPUs)",
    )
    p.add_argument("--match-env", default=None, help="step file whose environment this run must match")
    p.add_argument("--force-test", action="store_true", help="override duplicate test split guard")
    a = p.parse_args(argv)

    row = find_val_row(a.run_id, results_dir=a.results_dir)
    spec = get_model_spec(row["config"]["model"])
    if fp16_reference("test", model_id=spec.hf_id) is None:
        raise SystemExit(
            f"Missing the fp16 test row in results/final_fp16.jsonl for {spec.hf_id}; run from the repo root."
        )
    out = a.out or f"results/{a.exp_id.split('-')[0]}.jsonl"
    ev = get_evaluator(
        a.evaluator,
        device=a.device,
        batch_size=a.batch_size,
        model=spec,
        offload_base=a.offload_base,
    )
    rec = score_test(ev, row, a.exp_id, out, force_test=a.force_test, match_env=a.match_env)
    print(f"{a.exp_id} {rec.method} seed={rec.seed} test ppl={rec.ppl:.3f} from {a.run_id} -> {out}")


if __name__ == "__main__":
    main()
