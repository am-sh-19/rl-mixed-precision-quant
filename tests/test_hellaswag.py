import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_hellaswag", ROOT / "scripts/run_hellaswag.py")
rh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rh)


class FakeEv:
    base = "fp16-model"
    tok = "tok"
    env = {"gpu": "Tesla T4", "torch": "x"}

    def __init__(self):
        self.built = []

    def build(self, cfg):
        self.built.append(cfg.key())
        return f"model-{len(self.built)}"


def fake_score(model, tok, limit=None, batch_size=16):
    return {"acc_norm": 0.59, "acc_norm_stderr": 0.005, "acc": 0.4, "acc_stderr": 0.005, "n_questions": limit}


def test_sources_pick_committed_rows_and_best_rl_seed():
    rows = rh.load_rows()
    s = rh.sources(rows)
    assert list(s) == ["fp16", "uniform_w4a4", "static", "rl_joint", "uniform_joint"]
    assert s["rl_joint"]["run_id"] == min(rh.RL_SEEDS, key=lambda k: rows[k]["ppl"])
    assert all(r["evaluator"] == "torch" and r["split"] == "val" for r in s.values())


def test_main_writes_rows_builds_quantized_models_and_resumes(tmp_path):
    out = tmp_path / "hs.jsonl"
    ev = FakeEv()
    recs = rh.main(["--out", str(out), "--limit", "20"], ev=ev, score_fn=fake_score)
    assert len(recs) == 5 and len(ev.built) == 4  # FP16 uses the unquantized base model
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert {r["config"]["meta"]["setup"] for r in rows} == set(rh.SOURCES)
    assert all(r["split"] == "hellaswag" and r["hellaswag_acc"] == 0.59 for r in rows)
    meta = [r["config"]["meta"] for r in rows]
    assert all(m["limit"] == 20 and m["gpu"] == "Tesla T4" and m["batch_size"] == 16 for m in meta)
    # resume: same limit skips everything; a different limit scores again
    assert rh.main(["--out", str(out), "--limit", "20"], ev=FakeEv(), score_fn=fake_score) == []
    assert len(rh.main(["--out", str(out), "--only", "fp16"], ev=FakeEv(), score_fn=fake_score)) == 1


def test_hellaswag_reads_lm_eval_results(monkeypatch):
    calls = {}

    def simple_evaluate(model, tasks, num_fewshot, limit, log_samples):
        calls.update(tasks=tasks, num_fewshot=num_fewshot, limit=limit)
        m = {"acc_norm,none": 0.59, "acc_norm_stderr,none": 0.005, "acc,none": 0.45, "acc_stderr,none": 0.005}
        return {"results": {"hellaswag": m}}

    lm_eval = types.ModuleType("lm_eval")
    lm_eval.simple_evaluate = simple_evaluate
    hf = types.ModuleType("lm_eval.models.huggingface")
    hf.HFLM = lambda pretrained, tokenizer, batch_size: ("lm", pretrained)
    monkeypatch.setitem(sys.modules, "lm_eval", lm_eval)
    monkeypatch.setitem(sys.modules, "lm_eval.models", types.ModuleType("lm_eval.models"))
    monkeypatch.setitem(sys.modules, "lm_eval.models.huggingface", hf)
    from rlmpq.eval.hellaswag import N_QUESTIONS, hellaswag

    s = hellaswag("model", "tok")
    assert s["acc_norm"] == pytest.approx(0.59) and s["n_questions"] == N_QUESTIONS
    assert calls == {"tasks": ["hellaswag"], "num_fewshot": 0, "limit": None}


def test_fp16_outside_published_range_stops_before_quantized_runs(tmp_path):
    def bad(model, tok, limit=None, batch_size=16):
        return {**fake_score(model, tok, limit), "acc_norm": 0.30}

    ev = FakeEv()
    with pytest.raises(SystemExit, match="outside"):
        rh.main(["--out", str(tmp_path / "hs.jsonl")], ev=ev, score_fn=bad)
    assert ev.built == []


def test_committed_hellaswag_rows_score_every_setup_on_the_same_questions():
    path = ROOT / "results/final_hellaswag.jsonl"
    if not path.exists():
        pytest.skip("no committed HellaSwag rows yet")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    by_limit = {}
    for r in rows:
        by_limit.setdefault(r["config"]["meta"]["limit"], set()).add(r["config"]["meta"]["setup"])
    allowed = {*rh.SOURCES, *rh.EXTRA}
    assert any(set(rh.SOURCES) <= setups <= allowed for setups in by_limit.values()), by_limit


def test_rl_v2_is_scored_only_when_named(tmp_path):
    rows = rh.load_rows()
    assert "rl_anchored" not in rh.sources(rows)
    assert rh.sources(rows, extra=True)["rl_anchored"]["run_id"] == "bac11966"
