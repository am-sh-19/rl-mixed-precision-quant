"""Row provenance helpers and the figure script's environment guard (torch-free: runs in both CI jobs)."""

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

from rlmpq.eval.perplexity import PplResult
from rlmpq.eval.provenance import assert_one_environment, assert_same_tokens, fp16_reference, model_revision
from rlmpq.results import RunRecord, log_result

ROOT = Path(__file__).resolve().parent.parent


def _log(path, method, split, run_id, timestamp):
    rec = RunRecord(
        method, "torch", 0.0, 0, split, 10.0, 0.0, {"meta": {}}, run_id=run_id, timestamp=timestamp
    )
    log_result(rec, path)


def test_fp16_reference_is_the_latest_fp16_row_of_the_split(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert fp16_reference("val") is None  # no file: None, never an error
    path = "results/final_fp16.jsonl"
    _log(path, "fp16", "val", "old", 1.0)
    _log(path, "fp16", "val", "new", 3.0)
    _log(path, "fp16", "val", "middle", 2.0)  # appended later, but an earlier timestamp
    _log(path, "fp16", "val_subset", "subset", 9.0)
    _log(path, "uniform_w4a4", "val", "other-method", 9.0)
    assert fp16_reference("val")["run_id"] == "new"
    assert fp16_reference("val_subset")["run_id"] == "subset" and fp16_reference("test") is None


def test_same_tokens_needs_both_the_hash_and_the_window_count():
    ref = {"run_id": "r", "config": {"meta": {"token_sha256": "h", "n_windows": 4}}}
    assert_same_tokens(ref, PplResult(1.0, 4, 100, "h"), "val")
    for res in (PplResult(1.0, 4, 100, "other"), PplResult(1.0, 5, 100, "h")):
        with pytest.raises(SystemExit, match="different tokens"):
            assert_same_tokens(ref, res, "val")


def _row(method, gpu, batch_size, evaluator="torch", run_id="r", torch_v="2.14"):
    meta = {"gpu": gpu, "batch_size": batch_size, "torch": torch_v} if gpu else {}
    return {
        "method": method, "evaluator": evaluator, "run_id": run_id, "budget_frac": 0.05, "is_final": True,
        "ppl": 12.0, "exception_bytes": 1e6, "config": {"meta": meta},
    }  # fmt: skip


def test_quantized_rows_from_two_environments_are_refused():
    t4 = [_row("static", "Tesla T4", 8), _row("rl_joint", "Tesla T4", 8)]
    assert_one_environment(t4)
    assert_one_environment(
        t4 + [_row("fp16", "NVIDIA L4", 8), _row("fp16_sanity", "NVIDIA L4", None)]
    )  # unquantized
    assert_one_environment(t4 + [_row("random", None, None, evaluator="stub")])
    with pytest.raises(ValueError, match="2 evaluation environments.*NVIDIA L4"):
        assert_one_environment(t4 + [_row("random", "NVIDIA L4", 8, run_id="x")])
    with pytest.raises(ValueError, match="batch 1"):
        assert_one_environment(t4 + [_row("random", "Tesla T4", 1)])
    with pytest.raises(ValueError, match="torch 2.15"):
        assert_one_environment(t4 + [_row("random", "Tesla T4", 8, torch_v="2.15")])


def test_the_exemptions_are_exact():
    t4 = [_row("static", "Tesla T4", 8)]
    with pytest.raises(
        ValueError, match="does not record the GPU"
    ):  # a real-evaluator row with no environment
        assert_one_environment(t4 + [_row("rl_joint", None, None, run_id="no-env")])
    with pytest.raises(ValueError, match="2 evaluation environments"):  # a quantized method named fp16_...
        assert_one_environment(t4 + [_row("fp16_exceptions_rl", "NVIDIA L4", 8)])


def test_committed_quantized_rows_are_one_environment():
    """Every committed result file is one environment, except the one whose purpose is to compare two."""
    rows, mixed = [], []
    for path in sorted((ROOT / "results").glob("final_*.jsonl")):
        loaded = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        (mixed if path.name == "final_env_sensitivity.jsonl" else rows).extend(loaded)
    assert len(rows) > 300
    assert_one_environment(rows)
    if mixed:  # batch size 1 next to batch size 8: the guard must refuse it alongside anything else
        with pytest.raises(ValueError, match="evaluation environments"):
            assert_one_environment(rows + mixed)


def test_model_revision_is_the_snapshot_folder_and_none_when_unknown(tmp_path, monkeypatch):
    snap = tmp_path / "models--org--name" / "snapshots" / "abc123"
    snap.mkdir(parents=True)

    def snapshot_download(repo_id, local_files_only=False):
        assert local_files_only  # never a network call
        if repo_id != "org/name":
            raise FileNotFoundError(repo_id)
        return str(snap)

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download)
    )
    assert model_revision("org/name") == "abc123"
    assert model_revision("org/not-cached") is None


def _figures():
    spec = importlib.util.spec_from_file_location("make_figures", ROOT / "scripts" / "make_figures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_make_figures_refuses_rows_from_two_environments_unless_told(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    mod = _figures()
    rows = [_row("static", "Tesla T4", 8), _row("random", "NVIDIA L4", 8, run_id="x")]
    path = tmp_path / "runs.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    argv = ["make_figures.py", "--results", str(path), "--out", str(tmp_path / "figs")]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="2 evaluation environments"):
        mod.main()
    assert not (tmp_path / "figs").exists()
    monkeypatch.setattr(sys, "argv", argv + ["--allow-mixed-env"])
    mod.main()
    assert (tmp_path / "figs" / "pareto_5pct.png").exists()
