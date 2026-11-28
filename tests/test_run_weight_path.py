"""Resume logic of scripts/run_weight_path.py (torch-free: runs in both CI jobs)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _script():
    spec = importlib.util.spec_from_file_location("run_weight_path", ROOT / "scripts" / "run_weight_path.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _row(score: str, calib: str | None = None) -> dict:
    meta = {"score": score, "weight_frac": 0.01, "seed": None}
    if calib is not None:
        meta["calibration_ids_sha256"] = calib
    return {"method": f"weight_path_{score}", "split": "val", "config": {"a_bits": 4, "meta": meta}}


def test_resume_key_separates_calibration_draws():
    mod = _script()
    done = {mod.row_key(_row("awq", calib="draw0")), mod.row_key(_row("wnorm"))}
    assert mod.key("weight_path_awq", 4, 0.01, None, "val", "draw0") in done
    assert mod.key("weight_path_awq", 4, 0.01, None, "val", "draw1") not in done  # another draw: run it
    assert mod.key("weight_path_wnorm", 4, 0.01, None, "val", None) in done  # uses no calibration data


def test_committed_awq_rows_count_as_done_for_the_committed_calibration():
    """Committed awq rows predate the hash field: a default rerun must skip them, not append duplicates."""
    mod = _script()
    committed = json.loads((ROOT / "results" / "calib_c4_index.json").read_text())["ids_sha256"]
    assert mod.LEGACY_CALIB == committed  # the default run's draw is the one those rows used
    lines = (ROOT / "results" / "final_weight_path.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    old = [r for r in rows if r["config"]["meta"]["score"] in mod.TABLE_SCORES]
    old = [r for r in old if "calibration_ids_sha256" not in r["config"]["meta"]]
    assert old  # the file is append-only, so these stay
    for r in old:
        frac = r["config"]["meta"]["weight_frac"]
        expected = mod.key(r["method"], r["config"]["a_bits"], frac, None, r["split"], committed)
        assert mod.row_key(r) == expected


def test_calibration_scores_without_their_index_are_refused_before_any_model_work(
    tmp_path, monkeypatch, capsys
):
    mod = _script()
    monkeypatch.setattr(mod, "fp16_reference", lambda split: {"run_id": "x"})
    monkeypatch.setitem(sys.modules, "torch", None)  # reaching the model load fails differently
    scores = tmp_path / "channel_scores_tinyllama.npz"  # no calib_c4_index.json next to it
    argv = ["run_weight_path.py", "--scores", "awq", "--channel-scores", str(scores)]
    monkeypatch.setattr(sys, "argv", argv + ["--out", str(tmp_path / "rows.jsonl")])
    with pytest.raises(SystemExit) as e:
        mod.main()
    assert e.value.code == 2 and "calib_c4_index.json not found" in capsys.readouterr().err
