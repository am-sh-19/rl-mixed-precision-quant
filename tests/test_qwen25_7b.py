"""Tests for B11 multi-model generalization (Qwen2.5-7B), dynamic fine anchor, and zero-shot transfer."""

from __future__ import annotations

import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

from rlmpq.baselines.search import (
    random_policy_search,
    random_search,
    static_saliency,
    uniform_fill_search,
    uniform_fill_weight_fracs,
)
from rlmpq.calib.salience import calibration_paths
from rlmpq.config import QWEN25_7B, TINYLLAMA, LayerAlloc, QuantConfig, get_model_spec, model_slug
from rlmpq.eval.provenance import assert_env_matches, bos_policy_for, fp16_reference
from rlmpq.evaluator import StubEvaluator
from rlmpq.memory import budget_bytes, exception_bytes, is_feasible
from rlmpq.results import RunRecord, load_results, log_result
from rlmpq.rl import train_ppo
from rlmpq.rl.controller import SearchController
from rlmpq.rl.env import AllocationEnv, fine_grid_around

SCRIPTS_DIR = str(Path(__file__).resolve().parent.parent / "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import run_b11_colab  # noqa: E402
import run_hellaswag  # noqa: E402
import run_search  # noqa: E402


def test_qwen25_7b_spec_registry_and_roundtrip():
    assert get_model_spec("qwen2.5-7b") == QWEN25_7B
    assert get_model_spec(QWEN25_7B.hf_id) == QWEN25_7B
    assert get_model_spec("tinyllama") == TINYLLAMA
    assert model_slug(TINYLLAMA) == "tinyllama"
    assert model_slug(QWEN25_7B) == "qwen2.5-7b"
    assert TINYLLAMA.dtype == "float16"
    assert QWEN25_7B.dtype == "bfloat16"
    assert QWEN25_7B.n_layers == 28
    assert 6.5e9 < QWEN25_7B.quantized_params < 6.6e9

    cfg = QuantConfig.uniform(0.025, 0.001, 0.015, model=QWEN25_7B)
    restored = QuantConfig.from_dict(cfg.to_dict())
    assert restored.model == QWEN25_7B
    assert len(restored.allocs) == 28
    assert restored.key() == cfg.key()

    with pytest.raises(ValueError, match="unknown model"):
        get_model_spec("does-not-exist/model")


def test_calibration_paths_keep_tinyllama_defaults_and_suffix_qwen():
    assert calibration_paths(TINYLLAMA) == (
        "results/calib_c4_index.json",
        "results/channel_scores_tinyllama.npz",
        "results/act_outliers_tinyllama.json",
        "results/salience_tinyllama.json",
    )
    assert calibration_paths(QWEN25_7B) == (
        "results/calib_c4_index_qwen2.5-7b.json",
        "results/channel_scores_qwen2.5-7b.npz",
        "results/act_outliers_qwen2.5-7b.json",
        "results/salience_qwen2.5-7b.json",
    )


def test_qwen25_7b_uniform_fill_budgets_and_feasibility():
    w25 = uniform_fill_weight_fracs(0.025, min_act_frac=0.005, spec=QWEN25_7B)
    w50 = uniform_fill_weight_fracs(0.05, min_act_frac=0.005, spec=QWEN25_7B)
    assert len(w25) == 11
    assert len(w50) == 24

    ev = StubEvaluator(seed=0, spec=QWEN25_7B)
    best_cfg, _, trials = uniform_fill_search(ev, 0.025, min_act_frac=0.005)
    assert len(trials) == 11
    assert best_cfg.model == QWEN25_7B
    assert len(best_cfg.allocs) == 28
    assert is_feasible(best_cfg)
    assert exception_bytes(best_cfg) > 0.95 * budget_bytes(QWEN25_7B, 0.025)


def test_fine_grid_around_handles_zero_small_and_regular_anchors():
    w0, a0 = fine_grid_around(LayerAlloc(0.0, 0.0245))
    assert w0 == (0.0, 0.001, 0.002)
    assert len(a0) == 3 and a0[1] == 0.0245 and a0[0] < a0[1] < a0[2]

    ws, as_ = fine_grid_around(LayerAlloc(0.0005, 0.015))
    assert ws == (0.0, 0.0005, 0.001)
    assert len(as_) == 3 and as_[1] == 0.015 and as_[0] < as_[1] < as_[2]

    wr, ar = fine_grid_around(LayerAlloc(0.002, 0.01))
    assert wr == (0.001, 0.002, 0.003)
    assert ar[1] == 0.01 and ar[0] < ar[1] < ar[2]


def test_qwen25_7b_env_and_baselines_dynamic_anchor():
    ev = StubEvaluator(seed=1, spec=QWEN25_7B)
    anchor = LayerAlloc(0.002, 0.015)
    fine_w, fine_a = fine_grid_around(anchor)
    min_act = min(fine_a)

    env = AllocationEnv(
        ev,
        budget_frac=0.025,
        mode="anchored_fine",
        min_act_frac=min_act,
        pace_cap=1.5,
        anchor=anchor,
        fine_weight_fracs=fine_w,
        fine_act_fracs=fine_a,
    )
    assert env.spec == QWEN25_7B
    assert env.action_space == gym.spaces.Discrete(9)
    assert env.observation_space.shape == (7,)

    rng = np.random.default_rng(7)
    for _ in range(5):
        cfg = env.random_rollout(rng)
        assert cfg.model == QWEN25_7B
        assert len(cfg.allocs) == 28
        assert is_feasible(cfg)

    # Static and random baselines work on 28-layer Qwen2.5-7B
    static_cfg = static_saliency(ev.salience(), 0.025, spec=QWEN25_7B)
    assert static_cfg.model == QWEN25_7B and len(static_cfg.allocs) == 28 and is_feasible(static_cfg)

    rand_cfg, _, rand_trials = random_search(ev, 0.025, n=4, seed=0, min_act_frac=0.005)
    assert len(rand_trials) == 4 and rand_cfg.model == QWEN25_7B and is_feasible(rand_cfg)

    pol_cfg, _, pol_trials = random_policy_search(
        ev,
        0.025,
        n=4,
        seed=0,
        mode="anchored_fine",
        min_act_frac=min_act,
        pace_cap=1.5,
        anchor=anchor,
        fine_weight_fracs=fine_w,
        fine_act_fracs=fine_a,
    )
    assert len(pol_trials) == 4 and pol_cfg.model == QWEN25_7B and is_feasible(pol_cfg)

    # Validation guards reject infeasible anchor or wrong min_act_frac
    with pytest.raises(ValueError, match="exceeds budget"):
        AllocationEnv(
            ev,
            budget_frac=0.025,
            mode="anchored_fine",
            min_act_frac=0.03,
            anchor=LayerAlloc(0.02, 0.04),
            fine_weight_fracs=(0.01, 0.02, 0.03),
            fine_act_fracs=(0.03, 0.04, 0.05),
        )
    with pytest.raises(ValueError, match="min_act_frac must be"):
        AllocationEnv(
            ev,
            budget_frac=0.025,
            mode="anchored_fine",
            min_act_frac=0.005,
            anchor=anchor,
            fine_weight_fracs=fine_w,
            fine_act_fracs=fine_a,
        )
    with pytest.raises(ValueError, match="sorted ascending"):
        AllocationEnv(
            ev,
            budget_frac=0.025,
            mode="anchored_fine",
            min_act_frac=min_act,
            anchor=anchor,
            fine_weight_fracs=(0.003, 0.002, 0.001),
            fine_act_fracs=fine_a,
        )
    with pytest.raises(ValueError, match="exceeds budget"):
        AllocationEnv(ev, budget_frac=0.025, mode="anchored", min_act_frac=0.005)


def test_rollout_policy_zero_shot_transfer_and_space_check(tmp_path):
    ckpt = tmp_path / "ppo_tinyllama.zip"
    ckpt.write_bytes(b"fake-zip")

    class FakePPO:
        def __init__(self, n_actions: int):
            self.action_space = gym.spaces.Discrete(n_actions)
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(7,), dtype=np.float32)

        @classmethod
        def load(cls, path: str):
            return cls(9)

        def predict(self, obs, action_masks=None, deterministic=True):
            assert obs.shape == (7,)
            assert action_masks is not None and action_masks.any()
            return int(np.flatnonzero(action_masks)[-1]), None

    ev = StubEvaluator(seed=0, spec=QWEN25_7B)
    anchor = LayerAlloc(0.002, 0.015)
    fine_w, fine_a = fine_grid_around(anchor)

    cfg, res = train_ppo.rollout_policy(
        ckpt,
        ev,
        0.025,
        mode="anchored_fine",
        min_act_frac=min(fine_a),
        pace_cap=1.5,
        anchor=anchor,
        fine_weight_fracs=fine_w,
        fine_act_fracs=fine_a,
        ppo_cls=FakePPO,
    )
    assert cfg.model == QWEN25_7B
    assert len(cfg.allocs) == 28
    assert is_feasible(cfg)
    assert res.ppl > 0

    class WrongSpacePPO(FakePPO):
        @classmethod
        def load(cls, path: str):
            return cls(25)

    with pytest.raises(ValueError, match="action_space"):
        train_ppo.rollout_policy(
            ckpt,
            ev,
            0.025,
            mode="anchored_fine",
            min_act_frac=min(fine_a),
            pace_cap=1.5,
            anchor=anchor,
            fine_weight_fracs=fine_w,
            fine_act_fracs=fine_a,
            ppo_cls=WrongSpacePPO,
        )

    # Shifted anchor (weight_frac=0.0 sits at index 0, not 1) refused by default for zero-shot
    zero_w_anchor = LayerAlloc(0.0, 0.0245)
    zw, za = fine_grid_around(zero_w_anchor)
    with pytest.raises(ValueError, match="not centered"):
        train_ppo.rollout_policy(
            ckpt,
            ev,
            0.025,
            mode="anchored_fine",
            min_act_frac=min(za),
            pace_cap=1.5,
            anchor=zero_w_anchor,
            fine_weight_fracs=zw,
            fine_act_fracs=za,
            ppo_cls=FakePPO,
        )


def test_checkpoint_paths_and_resume_spec_validation(tmp_path):
    p_qwen = train_ppo._checkpoint_paths(
        tmp_path, "torch", "anchored_fine", 0.025, 0, min_act_frac=0.01, spec=QWEN25_7B
    )[0].name
    p_tiny = train_ppo._checkpoint_paths(
        tmp_path, "torch", "anchored_fine", 0.02, 0, min_act_frac=0.01, spec=TINYLLAMA
    )[0].name
    assert "qwen2.5-7b" in p_qwen and "bp250" in p_qwen and p_qwen != p_tiny

    state_path = tmp_path / "ppo_B11.2-03_state.json"
    spec_25 = train_ppo._run_spec(QWEN25_7B, 0.025, "anchored_fine", LayerAlloc(0.002, 0.015), None, None)
    spec_50 = train_ppo._run_spec(QWEN25_7B, 0.05, "anchored_fine", LayerAlloc(0.002, 0.015), None, None)
    train_ppo._save_state(state_path, 2, {"k1"}, None, [], run_spec=spec_25)
    train_ppo._load_state(state_path, expected_spec=spec_25)
    with pytest.raises(ValueError, match="was saved for"):
        train_ppo._load_state(state_path, expected_spec=spec_50)


def test_model_scoped_fp16_reference_env_match_and_test_guard(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fp16_path = Path("results/final_fp16.jsonl")
    tiny_cfg = QuantConfig.uniform(0.0, model=TINYLLAMA).to_dict()
    qwen_cfg = QuantConfig.uniform(0.0, model=QWEN25_7B).to_dict()
    log_result(
        RunRecord("fp16", "torch", 0.0, 0, "test", 10.04, 0.0, tiny_cfg, run_id="t1", timestamp=1.0),
        fp16_path,
    )
    log_result(
        RunRecord("fp16", "torch", 0.0, 0, "test", 6.12, 0.0, qwen_cfg, run_id="q1", timestamp=2.0), fp16_path
    )

    # Un-scoped fp16_reference defaults to TinyLlama so appending Qwen2.5-7B never breaks TinyLlama scripts
    assert fp16_reference("test")["run_id"] == "t1"
    assert fp16_reference("test", model_id=TINYLLAMA.hf_id)["run_id"] == "t1"
    assert fp16_reference("test", model_id=QWEN25_7B.hf_id)["run_id"] == "q1"

    class _TokNoBos:
        bos_token = None

    class _TokBos:
        bos_token = "<s>"

    assert bos_policy_for(_TokNoBos()) == "none (bos_token is None)"
    assert bos_policy_for(_TokBos()) == "stream start only"

    # assert_env_matches refuses cross-model rows even with stub env keys matching
    qwen_ev = StubEvaluator(spec=QWEN25_7B)
    with pytest.raises(SystemExit, match="scored on model"):
        assert_env_matches(qwen_ev, [{"run_id": "t1", "config": tiny_cfg}], "tiny.jsonl")

    # SearchController test guard scopes by model: TinyLlama test row does not block Qwen2.5-7B
    b9_test = Path("results/B9.2.jsonl")
    log_result(
        RunRecord("static", "torch", 0.05, 0, "test", 11.78, 25e6, tiny_cfg, is_final=True, run_id="t2"),
        b9_test,
    )
    qwen_ctrl = SearchController(
        evaluator=qwen_ev,
        method="static",
        budget_frac=0.05,
        seed=0,
        runs_path=Path("results/B11.3.jsonl"),
        final_out=Path("results/B11.3.jsonl"),
    )
    qwen_ctrl.assert_can_record_test()  # allowed: different model
    log_result(
        RunRecord("static", "torch", 0.05, 0, "test", 7.10, 160e6, qwen_cfg, is_final=True, run_id="q2"),
        Path("results/B11.3.jsonl"),
    )
    with pytest.raises(RuntimeError, match="test split already recorded"):
        qwen_ctrl.assert_can_record_test()


def test_b11_colab_stub_smoke_and_resume(tmp_path):
    res_dir = tmp_path / "results"
    work_dir = tmp_path / "work"

    # Stage B11.1 on stub: runs the locked 2.5% uniform_fill sweep (11 splits)
    run_b11_colab.main(
        [
            "--stage",
            "b11.1",
            "--evaluator",
            "stub",
            "--work-dir",
            str(work_dir),
            "--results-dir",
            str(res_dir),
        ]
    )
    b11_1 = res_dir / "B11.1.jsonl"
    rows = load_results(b11_1, allow_stub=True)
    assert len(rows) == 1
    assert rows[0]["budget_frac"] == 0.025
    anchor, run_id = run_b11_colab.find_uniform_fill_anchor(b11_1, 0.025, QWEN25_7B.hf_id, allow_stub=True)
    assert run_id == rows[0]["run_id"]
    assert is_feasible(QuantConfig.uniform(0.025, anchor.weight_frac, anchor.act_frac, model=QWEN25_7B))

    # Re-running B11.1 skips the already-completed run
    run_b11_colab.main(
        [
            "--stage",
            "b11.1",
            "--evaluator",
            "stub",
            "--work-dir",
            str(work_dir),
            "--results-dir",
            str(res_dir),
        ]
    )
    assert len(load_results(b11_1, allow_stub=True)) == 1

    # B11 HellaSwag source resolution picks best-val RL and random seeds from B11 step files
    q_cfg = QuantConfig.uniform(0.025, anchor.weight_frac, anchor.act_frac, model=QWEN25_7B).to_dict()
    fake_rows = {
        "fp1": {
            "run_id": "fp1",
            "method": "fp16",
            "split": "val",
            "budget_frac": 0.0,
            "seed": 0,
            "ppl": 6.5,
            "exception_bytes": 0.0,
            "is_final": True,
            "timestamp": 1.0,
            "config": QuantConfig.uniform(0.0, model=QWEN25_7B).to_dict(),
        },
        "w41": {
            "run_id": "w41",
            "method": "uniform_w4a4",
            "split": "val",
            "budget_frac": 0.0,
            "seed": 0,
            "ppl": 90.0,
            "exception_bytes": 0.0,
            "is_final": True,
            "timestamp": 2.0,
            "config": QuantConfig.uniform(0.0, model=QWEN25_7B).to_dict(),
        },
        "uf1": {
            "run_id": "uf1",
            "method": "uniform_fill",
            "split": "val",
            "budget_frac": 0.025,
            "seed": 0,
            "ppl": 7.4,
            "exception_bytes": 80e6,
            "is_final": True,
            "timestamp": 3.0,
            "config": q_cfg,
        },
        "rl0": {
            "run_id": "rl0",
            "method": "rl_anchored_fine",
            "split": "val",
            "budget_frac": 0.025,
            "seed": 0,
            "ppl": 7.2,
            "exception_bytes": 80e6,
            "is_final": True,
            "timestamp": 4.0,
            "config": q_cfg,
        },
        "rl1": {
            "run_id": "rl1",
            "method": "rl_anchored_fine",
            "split": "val",
            "budget_frac": 0.025,
            "seed": 1,
            "ppl": 7.1,
            "exception_bytes": 80e6,
            "is_final": True,
            "timestamp": 5.0,
            "config": q_cfg,
        },
        "rd0": {
            "run_id": "rd0",
            "method": "random_anchored_fine",
            "split": "val",
            "budget_frac": 0.025,
            "seed": 0,
            "ppl": 7.5,
            "exception_bytes": 80e6,
            "is_final": True,
            "timestamp": 6.0,
            "config": q_cfg,
        },
    }
    b11_srcs = run_hellaswag.b11_sources(fake_rows, QWEN25_7B.hf_id, 0.025)
    assert set(b11_srcs) == {
        "fp16",
        "uniform_w4a4",
        "uniform_fill",
        "rl_anchored_fine",
        "random_anchored_fine",
    }
    assert b11_srcs["rl_anchored_fine"]["run_id"] == "rl1"

    # run_search CLI works with --model qwen2.5-7b and dynamic anchor on stub
    fine_w, fine_a = fine_grid_around(anchor)
    run_search.main(
        [
            "--method",
            "random_anchored_fine",
            "--model",
            "qwen2.5-7b",
            "--budget",
            "0.025",
            "--n",
            "3",
            "--seed",
            "0",
            "--pace-cap",
            "1.5",
            "--min-act-frac",
            str(min(fine_a)),
            "--anchor-w",
            str(anchor.weight_frac),
            "--anchor-a",
            str(anchor.act_frac),
            "--fine-w-grid",
            ",".join(str(x) for x in fine_w),
            "--fine-a-grid",
            ",".join(str(x) for x in fine_a),
            "--exp-id",
            "B11.2-06",
            "--out",
            str(res_dir / "B11.2-06.trials.jsonl"),
            "--final-out",
            str(res_dir / "B11.2.jsonl"),
        ]
    )
    b11_2_rows = load_results(res_dir / "B11.2.jsonl", allow_stub=True)
    assert len(b11_2_rows) == 1
    assert b11_2_rows[0]["config"]["model"] == QWEN25_7B.hf_id
    assert len(b11_2_rows[0]["config"]["allocs"]) == 28


def test_apply_config_bias_and_target_device_leaves_base_untouched():
    torch = pytest.importorskip("torch")
    from torch import nn

    from rlmpq.config import LinearShape, ModelSpec
    from rlmpq.quant.apply import apply_config
    from rlmpq.quant.qlinear import QuantLinear

    class MiniBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(128, 128, bias=True, dtype=torch.float16)
            self.k_proj = nn.Linear(128, 64, bias=True, dtype=torch.float16)
            self.v_proj = nn.Linear(128, 64, bias=True, dtype=torch.float16)
            self.o_proj = nn.Linear(128, 128, bias=False, dtype=torch.float16)
            self.gate_proj = nn.Linear(128, 256, bias=False, dtype=torch.float16)
            self.up_proj = nn.Linear(128, 256, bias=False, dtype=torch.float16)
            self.down_proj = nn.Linear(256, 128, bias=False, dtype=torch.float16)

    class MiniModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(32, 128, dtype=torch.float16)
            self.layers = nn.ModuleList([MiniBlock(), MiniBlock()])

    spec = ModelSpec(
        "mini/qwen-like",
        2,
        (
            LinearShape("q_proj", 128, 128),
            LinearShape("k_proj", 128, 64),
            LinearShape("v_proj", 128, 64),
            LinearShape("o_proj", 128, 128),
            LinearShape("gate_proj", 128, 256),
            LinearShape("up_proj", 128, 256),
            LinearShape("down_proj", 256, 128),
        ),
    )
    base = MiniModel()
    before_q = base.layers[0].q_proj.weight.detach().clone()
    before_bias = base.layers[0].q_proj.bias.detach().clone()

    cfg = QuantConfig(0.05, [LayerAlloc(0.02, 0.02), LayerAlloc(0.0, 0.01)], model=spec)
    qmodel = apply_config(base, cfg, target_device="cpu")

    assert torch.equal(base.layers[0].q_proj.weight, before_q)
    assert torch.equal(base.layers[0].q_proj.bias, before_bias)
    assert isinstance(base.layers[0].q_proj, nn.Linear)
    assert isinstance(qmodel.layers[0].q_proj, QuantLinear)
    assert qmodel.layers[0].q_proj.bias is not None
    assert torch.equal(qmodel.layers[0].q_proj.bias, before_bias)

    pytest.importorskip("transformers")
    from rlmpq.eval.torch_evaluator import stored_exception_bytes

    expected = exception_bytes(cfg)
    stored = stored_exception_bytes(qmodel)
    assert abs(stored - expected) <= 0.01 * max(expected, 1)
