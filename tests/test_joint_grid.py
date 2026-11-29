"""scripts/run_joint_grid.py: row logging, resume and the table (torch-free: runs in both CI jobs)."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from rlmpq.config import TINYLLAMA, QuantConfig
from rlmpq.evaluator import EvalResult
from rlmpq.joint_grid import cost_bytes
from rlmpq.memory import exception_bytes
from rlmpq.results import load_results

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "run_joint_grid.py"
SCORES = ROOT / "results" / "channel_scores_tinyllama.npz"
CALIB = json.loads((ROOT / "results" / "calib_c4_index.json").read_text())["ids_sha256"]


def _script():
    spec = importlib.util.spec_from_file_location("run_joint_grid", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeEvaluator:
    """Stands in for TorchEvaluator: perplexity falls with both fractions; same extra fields and env."""

    name = "torch"

    def __init__(self, gpu="Tesla T4", batch_size=8):
        self.calibration_sha, self.batch_size, self.calls = CALIB, batch_size, []
        self.env = {"gpu": gpu, "torch": "2.x", "model_revision": "rev"}
        self.scores_fn = self.awq = lambda w, k: None
        self.offset = 0.0

    def use_scores(self, scores_fn):
        self.scores_fn = scores_fn
        self.offset = 0.0 if scores_fn is self.awq else 3.0  # any other way to choose channels is worse

    def evaluate(self, cfg, split="val_subset"):
        a = cfg.allocs[0]
        self.calls.append((a.weight_frac, a.act_frac, split))
        ppl = (
            100.0 - 1000 * a.weight_frac - 2000 * a.act_frac + (5.0 if split == "val" else 0.0) + self.offset
        )
        extra = {
            "split": split,
            "cfg_key": cfg.key(),
            "calibration_ids_sha256": self.calibration_sha,  # the loaded draw, used by the config or not
            "n_windows": 64,
            "n_tokens": 64 * 511,
            "token_sha256": "tok",
            "batch_size": self.batch_size,
            **self.env,
        }
        return EvalResult(ppl=ppl, exception_bytes=exception_bytes(cfg), extra=extra)


def _run(mod, monkeypatch, out, ev, *extra_args, device="cpu"):
    monkeypatch.setattr(mod, "get_evaluator", lambda name, **kw: ev)
    monkeypatch.setattr(mod, "fp16_reference", lambda split: {"run_id": "x"})
    argv = ["run_joint_grid.py", "--device", device, "--out", str(out), "--channel-scores", str(SCORES)]
    small = ["--weight-fracs", "0", "0.005", "0.01", "--act-fracs", "0", "0.01", "0.02"]
    monkeypatch.setattr(sys, "argv", argv + small + list(extra_args))
    mod.main()


def test_script_imports_without_torch():
    code = (
        "import sys; sys.modules['torch'] = None; import importlib.util as u; "
        f"s = u.spec_from_file_location('g', {str(SCRIPT)!r}); m = u.module_from_spec(s); "
        "s.loader.exec_module(m); print('ok')"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.startswith("ok"), out.stderr


def test_rows_carry_the_evaluators_environment_not_the_scripts(tmp_path, monkeypatch):
    """The label resume and the table trust is what the evaluator scored on, whatever --device says."""
    mod = _script()
    out = tmp_path / "grid.jsonl"
    ev = _FakeEvaluator(gpu="mps")
    _run(mod, monkeypatch, out, ev, device="cpu")
    rows = load_results(out)
    assert len(rows) == (9 + 4) * 2 == len(ev.calls)  # 3 x 3 grid + 4 noise-floor points, two splits
    assert {r["split"] for r in rows} == {"val_subset", "val"}  # never the test split
    for r in rows:
        m = r["config"]["meta"]
        cfg = QuantConfig.from_dict(r["config"])
        assert r["method"] == mod.METHOD and r["budget_frac"] == 0.0 and not r["is_final"]
        assert cfg.key() == m["cfg_key"] and r["exception_bytes"] == exception_bytes(cfg)
        assert {a.weight_frac for a in cfg.allocs} == {m["weight_frac"]}  # uniform over the 22 blocks
        assert (m["gpu"], m["batch_size"], m["model_revision"], m["n_tokens"]) == ("mps", 8, "rev", 64 * 511)
        assert m["calibration_ids_sha256"] == (CALIB if m["weight_frac"] else None)  # only where it is used
        assert m["weight_score"] == ("awq" if m["weight_frac"] else None) and not m["control"]
    assert sum(r["config"]["meta"]["noise_point"] for r in rows) == 8


def test_resume_is_per_environment_and_the_table_never_mixes_them(tmp_path, monkeypatch):
    mod = _script()
    out = tmp_path / "grid.jsonl"
    t4 = _FakeEvaluator()
    _run(mod, monkeypatch, out, t4)
    _run(mod, monkeypatch, out, t4)  # same environment: every cell is done
    assert len(load_results(out)) == 26 == len(t4.calls)
    for other in (_FakeEvaluator(gpu="NVIDIA L4"), _FakeEvaluator(batch_size=1)):  # GPU type, then batch size
        _run(mod, monkeypatch, out, other, "--no-noise")
        assert len(other.calls) == 18  # new rows, not skipped
    assert len(load_results(out)) == 26 + 36

    text = "\n".join(mod.table_lines(load_results(out), "val", root=str(tmp_path)))
    assert "WARNING: 3 environments" in text
    for label in ("gpu=Tesla T4, batch=8", "gpu=NVIDIA L4, batch=8", "gpu=Tesla T4, batch=1"):
        assert text.count(f"split=val, {label}") == 1
    first = text.split("== joint_grid")[1]
    assert "105.000" in first and "55.000" in first  # (0, 0) and (0.01, 0.02) on val
    assert "act_frac 0.02: 65.000 -> 60.000 -> 55.000; falls at every step: True" in first
    assert "channel-perturbation spread: 5 near-identical configs at act_frac 0.01" in first
    assert "same cells, ('Tesla T4', 8, '2.x') vs ('NVIDIA L4', 8, '2.x'): 9 cells" in text
    assert mod.table_lines(load_results(out), "test") == [f"no {mod.METHOD} rows for split test"]


def test_controls_use_other_scores_and_are_reported_next_to_the_awq_cell(tmp_path, monkeypatch):
    pytest.importorskip("torch")  # the control score functions live in rlmpq.quant.channels
    mod = _script()
    out = tmp_path / "grid.jsonl"
    ev = _FakeEvaluator()
    _run(mod, monkeypatch, out, ev, "--no-noise")
    _run(mod, monkeypatch, out, ev, "--controls", "--seeds", "0", "1", "2")
    rows = [r for r in load_results(out) if r["config"]["meta"]["control"]]
    assert len(rows) == 2 * (1 + 3) * 2  # two cells x (wnorm + 3 random seeds) x two splits
    assert {r["method"] for r in rows} == {"joint_grid_wnorm", "joint_grid_random_layer"}
    assert all(
        r["config"]["meta"]["calibration_ids_sha256"] is None for r in rows
    )  # no calibration data used
    assert {r["config"]["meta"]["seed"] for r in rows if r["method"].endswith("random_layer")} == {0, 1, 2}
    assert ev.scores_fn is ev.awq  # the evaluator is handed back with its own scores
    text = "\n".join(mod.table_lines(load_results(out), "val", root=str(tmp_path)))
    assert (
        "(w 0.005, a 0.01): none 85.000; awq 80.000; wnorm 83.000; random_layer 83.000 +-0.000 (n=3)" in text
    )
    _run(mod, monkeypatch, out, ev, "--controls", "--seeds", "0", "1", "2")
    assert len([r for r in load_results(out) if r["config"]["meta"]["control"]]) == 16  # resumed: nothing new


def test_recosting_matches_memory_py_at_its_own_accounting_and_shrinks_when_inputs_are_shared():
    for w, a in ((0.0, 0.02), (0.005, 0.01), (0.04, 0.04)):
        cfg = QuantConfig.uniform(0.0, weight_frac=w, act_frac=a)
        assert cost_bytes(w, a, 512, shared=False) == exception_bytes(cfg)
        assert cost_bytes(w, a, 1024, shared=False) > exception_bytes(cfg)
        assert cost_bytes(w, a, 512, shared=True) < exception_bytes(cfg)
    # shared: residual (q/k/v), o_proj, MLP input (gate/up) and down_proj inputs stored once each
    per_token = (3 * round(0.01 * 2048) + round(0.01 * 5632)) * 6
    assert cost_bytes(0.0, 0.01, 512, shared=True) == TINYLLAMA.n_layers * per_token * 512


def test_committed_rows_table_and_cross_check():
    """The committed sweep: the table runs on it, re-costs it, and its 13 overlapping cells match exactly."""
    mod = _script()
    path = ROOT / "results" / "final_joint_grid.jsonl"
    if not path.exists():
        pytest.skip("no committed joint-grid rows")
    ref = mod.committed_counterparts("val", root=str(ROOT / "results"))
    assert ref[(0.0, 0.0)]["method"] == "uniform_w4a4" and ref[(0.005, 0.005)]["method"] == "act_path_topk"
    assert ref[(0.01, 0.0)]["method"] == "weight_path_awq" and (0.01, 0.01) not in ref
    text = "\n".join(mod.table_lines(load_results(path), "val", root=str(ROOT / "results")))
    assert "WARNING" not in text and "25 grid cells" in text
    assert "13 cells, 13 within 1e-4" in text
    assert "per linear           512 tokens (the accounting in memory.py)" in text
