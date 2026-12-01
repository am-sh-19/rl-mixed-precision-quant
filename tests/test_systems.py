import importlib.util
import json
from pathlib import Path

import pytest

from rlmpq import memory
from rlmpq.config import TINYLLAMA

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_systems", ROOT / "scripts/run_systems.py")
rs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rs)

TOTAL = TINYLLAMA.quantized_params + 300_000_000  # quantized linears plus embeddings, head, norms


class P:
    def __init__(self, n):
        self.n = n

    def numel(self):
        return self.n


class FakeBase:
    def parameters(self):
        return [P(TINYLLAMA.quantized_params), P(300_000_000)]


class FakeTok:
    eos_token_id = 2


class FakeEv:
    base = FakeBase()
    tok = FakeTok()
    env = {"gpu": "Tesla T4", "torch": "x"}

    def __init__(self):
        self.built = []

    def build(self, cfg):
        self.built.append(cfg.key())
        return "model"


def fake_measure(model, ids, new_tokens=128, runs=10, pad_token_id=None):
    return {
        "latency_ms": 50.0,
        "tokens_per_s": 20.0,
        "generate_ms": 6450.0,
        "new_tokens": new_tokens,
        "prompt_tokens": 512,
        "runs": runs,
        "model_bytes": 4e9,
        "runtime_extra_bytes": 1e9,
        "peak_mem_bytes": 5e9,
    }


def test_storage_fp16_vs_4bit():
    rows = rs.load_rows()
    srcs = rs.sources(rows)
    fp16 = rs.storage_bytes("fp16", srcs["fp16"], TOTAL)
    w4 = rs.storage_bytes("uniform_w4a4", srcs["uniform_w4a4"], TOTAL)
    joint = rs.storage_bytes("uniform_joint", srcs["uniform_joint"], TOTAL)
    assert fp16 == TOTAL * 2
    assert w4 == pytest.approx(memory.w4a4_weight_bytes(TINYLLAMA) + 300_000_000 * 2)
    weight_exc, act = rs.exception_split(rs.QuantConfig.from_dict(srcs["uniform_joint"]["config"]))
    assert weight_exc + act == pytest.approx(srcs["uniform_joint"]["exception_bytes"])
    assert joint == pytest.approx(w4 + weight_exc)  # activation outliers are runtime memory, not storage


def test_main_writes_rows_and_resumes(tmp_path):
    out = tmp_path / "sys.jsonl"
    ev = FakeEv()
    recs = rs.main(["--out", str(out), "--runs", "3"], ev=ev, measure_fn=fake_measure, prompt_ids="ids")
    assert len(recs) == 5 and len(ev.built) == 4  # FP16 measures the base model
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert all(
        r["split"] == "systems" and r["latency_ms"] == 50.0 and r["peak_mem_bytes"] == 5e9 for r in rows
    )
    assert all(
        r["config"]["meta"]["systems"]["runs"] == 3 and r["config"]["meta"]["gpu"] == "Tesla T4" for r in rows
    )
    assert (
        rs.main(["--out", str(out), "--runs", "3"], ev=FakeEv(), measure_fn=fake_measure, prompt_ids="ids")
        == []
    )
    assert (
        len(
            rs.main(
                ["--out", str(out), "--only", "fp16"], ev=FakeEv(), measure_fn=fake_measure, prompt_ids="ids"
            )
        )
        == 1
    )


def test_unknown_setup_name_is_rejected(tmp_path):
    with pytest.raises(SystemExit):
        rs.main(
            ["--out", str(tmp_path / "x.jsonl"), "--only", "fp61"],
            ev=FakeEv(),
            measure_fn=fake_measure,
            prompt_ids="ids",
        )
