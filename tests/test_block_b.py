"""Unit tests for Block B (RL env, baselines, controller, PPO loop; torch-free)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from rlmpq.baselines.search import (
    random_search,
    random_valid,
    static_saliency,
    uniform_fill_act_frac,
    uniform_fill_search,
    uniform_fill_weight_fracs,
)
from rlmpq.config import ACT_FRAC_GRID, TINYLLAMA, WEIGHT_FRAC_GRID, LayerAlloc, QuantConfig
from rlmpq.evaluator import EvalResult, SalienceStats, StubEvaluator
from rlmpq.memory import budget_bytes, exception_bytes, is_feasible
from rlmpq.results import load_results
from rlmpq.rl.controller import CachedEvaluator, SearchController, build_record
from rlmpq.rl.env import ACTIONS, AllocationEnv, reward_fn
from rlmpq.rl.train_ppo import ppo_hyperparams, train

REPO_ROOT = Path(__file__).resolve().parent.parent


class _FakeTorchEvaluator:
    """Lightweight Evaluator with name='torch' for cache-signature tests (no torch import)."""

    name = "torch"

    def __init__(self, gpu: str, batch_size: int, torch_ver: str, calibration_sha: str, ppl: float = 12.0):
        self.env = {"gpu": gpu, "torch": torch_ver}
        self.batch_size = batch_size
        self.calibration_sha = calibration_sha
        self.ppl = ppl
        self.calls = 0

    def salience(self) -> SalienceStats:
        return StubEvaluator().salience()

    def evaluate(self, cfg: QuantConfig, split: str = "val_subset") -> EvalResult:
        self.calls += 1
        return EvalResult(
            ppl=self.ppl,
            exception_bytes=exception_bytes(cfg),
            extra={
                "gpu": self.env["gpu"],
                "batch_size": self.batch_size,
                "torch": self.env["torch"],
                "calibration_ids_sha256": self.calibration_sha,
            },
        )


class _FakeMasker:
    """Minimal ActionMasker replacement wrapping an env and mask function."""

    def __init__(self, env: AllocationEnv, mask_fn) -> None:
        self.env = env
        self._mask_fn = mask_fn

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)

    def step(self, action: int):
        return self.env.step(action)

    def action_masks(self) -> np.ndarray:
        return self._mask_fn(self.env)

    def __getattr__(self, name: str):
        return getattr(self.env, name)


class _FakePPO:
    """Deterministic MaskablePPO stand-in for testing train_ppo without torch or sb3_contrib."""

    def __init__(self, policy: str, env: _FakeMasker, seed: int = 0, **kwargs) -> None:
        self.policy = policy
        self.env = env
        self.seed = seed
        self.kwargs = kwargs
        self._rng = np.random.default_rng(seed)

    def save(self, path: str) -> None:
        Path(path).write_text(json.dumps({"seed": self.seed, "bit_gen_state": self._rng.bit_generator.state}))

    @classmethod
    def load(cls, path: str, env: _FakeMasker) -> _FakePPO:
        data = json.loads(Path(path).read_text())
        model = cls("MlpPolicy", env, seed=int(data["seed"]))
        model._rng.bit_generator.state = data["bit_gen_state"]
        return model

    def learn(self, total_timesteps: int, callback=None, reset_num_timesteps: bool = True) -> _FakePPO:
        done = True
        for _ in range(total_timesteps):
            if done:
                self.env.reset(seed=self.seed)
                done = False
            valid = np.flatnonzero(self.env.action_masks())
            action = int(self._rng.choice(valid))
            _, _, terminated, truncated, _ = self.env.step(action)
            done = terminated or truncated
            if callback is not None and not callback._on_step():
                break
        return self


def test_default_latency_weight_and_reward_handles_none():
    env = AllocationEnv(StubEvaluator(), 0.05, ref_ppl=20.0)
    assert env.latency_weight == 0.0

    res_none = EvalResult(ppl=10.0, exception_bytes=0.0, latency_ms=None)
    r = reward_fn(res_none, ref_ppl=20.0, ref_latency_ms=40.0, latency_weight=0.5)
    assert math.isclose(r, math.log(20.0) - math.log(10.0))

    res_with_lat = EvalResult(ppl=10.0, exception_bytes=0.0, latency_ms=80.0)
    assert math.isclose(reward_fn(res_with_lat, 20.0, 40.0), math.log(20.0) - math.log(10.0))
    assert math.isclose(
        reward_fn(res_with_lat, 20.0, 40.0, latency_weight=0.1),
        math.log(20.0) - math.log(10.0) - 0.1,
    )


def test_action_masks_match_is_feasible_full_episode():
    env = AllocationEnv(StubEvaluator(), 0.05, ref_ppl=20.0)
    rng = np.random.default_rng(7)
    env.reset(seed=7)
    n = env.spec.n_layers
    done = False
    steps = 0
    while not done:
        mask = env.action_masks()
        for idx, (w, a) in enumerate(ACTIONS):
            tail = [LayerAlloc(0.0, 0.0)] * (n - len(env.allocs) - 1)
            cfg = QuantConfig(env.budget_frac, list(env.allocs) + [LayerAlloc(w, a)] + tail)
            assert bool(mask[idx]) == is_feasible(cfg)
        valid = np.flatnonzero(mask)
        assert len(valid) > 0
        _, _, done, _, info = env.step(int(rng.choice(valid)))
        steps += 1
    assert steps == n
    assert is_feasible(info["cfg"])


def test_clip_returns_feasible_in_mode_and_bounded_action():
    for mode in ("joint", "weight_only", "act_only"):
        env = AllocationEnv(StubEvaluator(), 0.05, mode=mode, ref_ppl=20.0)
        env.reset()
        for remaining in (env.budget, env.budget * 0.05, 0.0):
            env.remaining = remaining
            for idx, (w0, a0) in enumerate(ACTIONS):
                clipped = env._clip(idx)
                wc, ac = ACTIONS[clipped]
                assert wc <= w0 and ac <= a0
                assert env._mode_mask[clipped]
                assert env.costs[clipped] <= env.remaining + 1e-6
                if mode == "weight_only":
                    assert ac == 0.0
                elif mode == "act_only":
                    assert wc == 0.0
                if env._mode_mask[idx] and env.costs[idx] <= env.remaining + 1e-6:
                    assert clipped == idx
                feasible_le = [
                    i
                    for i, (w, a) in enumerate(ACTIONS)
                    if env._mode_mask[i] and w <= w0 and a <= a0 and env.costs[i] <= env.remaining + 1e-6
                ]
                assert env.costs[clipped] == max(env.costs[i] for i in feasible_le)


def test_modes_and_invalid_mode():
    with pytest.raises(ValueError, match="mode"):
        AllocationEnv(StubEvaluator(), 0.05, mode="invalid_mode")

    max_idx = ACTIONS.index((max(WEIGHT_FRAC_GRID), max(ACT_FRAC_GRID)))

    w_env = AllocationEnv(StubEvaluator(), 0.05, mode="weight_only", ref_ppl=20.0)
    w_env.reset()
    w_mask = w_env.action_masks()
    assert not any(w_mask[i] for i, (_, a) in enumerate(ACTIONS) if a > 0.0)
    w_env.step(max_idx)
    assert w_env.allocs[-1].act_frac == 0.0

    a_env = AllocationEnv(StubEvaluator(), 0.05, mode="act_only", ref_ppl=20.0)
    a_env.reset()
    a_mask = a_env.action_masks()
    assert not any(a_mask[i] for i, (w, _) in enumerate(ACTIONS) if w > 0.0)
    a_env.step(max_idx)
    assert a_env.allocs[-1].weight_frac == 0.0


def test_ref_ppl_skips_init_eval_and_on_eval_fires_once_per_episode():
    ev_no_ref = StubEvaluator()
    AllocationEnv(ev_no_ref, 0.05)
    assert ev_no_ref.calls == 1

    ev = StubEvaluator()
    seen: list[str] = []
    env = AllocationEnv(ev, 0.05, ref_ppl=25.0, on_eval=lambda cfg, _res: seen.append(cfg.key()))
    assert ev.calls == 0

    for ep in range(2):
        env.reset()
        for step_i in range(env.spec.n_layers):
            _, _, done, _, _ = env.step(0)
            if step_i < env.spec.n_layers - 1:
                assert not done
                assert len(seen) == ep
            else:
                assert done
                assert len(seen) == ep + 1
    assert ev.calls == 2


def test_obs_shape_finite_and_budget_pace_slot():
    env = AllocationEnv(StubEvaluator(), 0.05, ref_ppl=20.0)
    obs, _ = env.reset()
    assert obs.shape == (7,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert math.isclose(float(obs[1]), 1.0, rel_tol=1e-5)

    obs_conserve, _, _, _, _ = env.step(0)
    assert obs_conserve.shape == (7,)
    assert np.all(np.isfinite(obs_conserve))
    assert float(obs_conserve[1]) > 1.0

    env.reset()
    big_idx = ACTIONS.index((max(WEIGHT_FRAC_GRID), max(ACT_FRAC_GRID)))
    obs_overspend, _, _, _, _ = env.step(big_idx)
    assert obs_overspend.shape == (7,)
    assert np.all(np.isfinite(obs_overspend))
    assert float(obs_overspend[1]) < 1.0


def test_static_saliency_real_salience_covers_all_22_layers():
    sal = SalienceStats.load(REPO_ROOT / "results" / "salience_tinyllama.json")
    for budget in (0.05, 0.10):
        cfg = static_saliency(sal, budget)
        assert is_feasible(cfg)
        assert len(cfg.allocs) == 22
        assert all(a.act_frac > 0 for a in cfg.allocs)
        assert all(a.weight_frac > 0 for a in cfg.allocs)
        assert exception_bytes(cfg) / budget_bytes(TINYLLAMA, budget) > 0.90


def test_random_search_unique_callbacks_and_determinism():
    ev1, ev2 = StubEvaluator(), StubEvaluator()
    cb_keys: list[str] = []
    best1, res1, trials1 = random_search(
        ev1,
        0.05,
        n=10,
        seed=42,
        on_eval=lambda cfg, _res: cb_keys.append(cfg.key()),
        unique=True,
    )
    assert len(trials1) == 10
    assert len({c.key() for c, _ in trials1}) == 10
    assert cb_keys == [c.key() for c, _ in trials1]
    assert ev1.calls == 10
    assert res1.ppl == min(r.ppl for _, r in trials1)

    best2, res2, trials2 = random_search(ev2, 0.05, n=10, seed=42, unique=True)
    assert [c.key() for c, _ in trials2] == [c.key() for c, _ in trials1]
    assert [r.ppl for _, r in trials2] == [r.ppl for _, r in trials1]
    assert best2.key() == best1.key() and res2.ppl == res1.ppl


def test_cached_evaluator_disk_resume(tmp_path: Path):
    cache_path = tmp_path / "cache.jsonl"
    cfg = QuantConfig.uniform(0.05, weight_frac=0.005, act_frac=0.005)

    ev1 = StubEvaluator()
    ce1 = CachedEvaluator(ev1, cache_path=cache_path, method="random", seed=0)
    r1 = ce1.evaluate(cfg, split="val_subset")
    assert ev1.calls == 1 and ce1.fresh_evals == 1 and ce1.cache_hits == 0

    ev2 = StubEvaluator()
    ce2 = CachedEvaluator(ev2, cache_path=cache_path, method="random", seed=0)
    r2 = ce2.evaluate(cfg, split="val_subset")
    assert ev2.calls == 0 and ce2.fresh_evals == 0 and ce2.cache_hits == 1
    assert r2.ppl == r1.ppl and r2.exception_bytes == r1.exception_bytes


def test_cached_evaluator_signature_mismatch_not_hit(tmp_path: Path):
    cache_path = tmp_path / "torch_cache.jsonl"
    cfg = QuantConfig.uniform(0.05, weight_frac=0.005, act_frac=0.005)

    base_ev = _FakeTorchEvaluator("Tesla T4", 8, "2.4.0", "calib_aaa", ppl=11.5)
    ce_base = CachedEvaluator(base_ev, cache_path=cache_path, method="static", seed=0)
    r_base = ce_base.evaluate(cfg, split="val_subset")
    assert base_ev.calls == 1 and r_base.ppl == 11.5

    for kwargs in (
        {"gpu": "Tesla T4", "batch_size": 8, "torch_ver": "2.4.0", "calibration_sha": "calib_bbb"},
        {"gpu": "NVIDIA L4", "batch_size": 8, "torch_ver": "2.4.0", "calibration_sha": "calib_aaa"},
        {"gpu": "Tesla T4", "batch_size": 1, "torch_ver": "2.4.0", "calibration_sha": "calib_aaa"},
    ):
        mismatch_ev = _FakeTorchEvaluator(**kwargs, ppl=12.9)
        ce_mis = CachedEvaluator(mismatch_ev, cache_path=cache_path, method="static", seed=0)
        r_mis = ce_mis.evaluate(cfg, split="val_subset")
        assert ce_mis.cache_hits == 0 and ce_mis.fresh_evals == 1 and mismatch_ev.calls == 1
        assert r_mis.ppl == 12.9

    match_ev = _FakeTorchEvaluator("Tesla T4", 8, "2.4.0", "calib_aaa", ppl=99.0)
    ce_hit = CachedEvaluator(match_ev, cache_path=cache_path, method="static", seed=0)
    r_hit = ce_hit.evaluate(cfg, split="val_subset")
    assert ce_hit.cache_hits == 1 and ce_hit.fresh_evals == 0 and match_ev.calls == 0
    assert r_hit.ppl == 11.5


def test_cached_evaluator_retry_and_fatal_errors(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("rlmpq.rl.controller.time.sleep", lambda _: None)
    cfg = QuantConfig.uniform(0.05, act_frac=0.005)

    class _FlakyEvaluator:
        name = "stub"

        def __init__(self, errors: list[BaseException]) -> None:
            self._errors = list(errors)
            self.calls = 0

        def salience(self) -> SalienceStats:
            return StubEvaluator().salience()

        def evaluate(self, c: QuantConfig, split: str = "val_subset") -> EvalResult:
            self.calls += 1
            if self._errors:
                raise self._errors.pop(0)
            return EvalResult(ppl=12.0, exception_bytes=exception_bytes(c))

    ev_ok = _FlakyEvaluator([RuntimeError("transient CUDA failure")])
    res = CachedEvaluator(ev_ok, max_retries=2).evaluate(cfg)
    assert res.ppl == 12.0 and ev_ok.calls == 2

    for exc in (ValueError("bad split"), AssertionError("shape mismatch")):
        ev_fatal = _FlakyEvaluator([exc, RuntimeError("should not reach")])
        with pytest.raises(type(exc)):
            CachedEvaluator(ev_fatal, max_retries=2).evaluate(cfg)
        assert ev_fatal.calls == 1


def test_promote_top_k_dedup_limit_and_val_winner(tmp_path: Path):
    c0 = QuantConfig.uniform(0.05, act_frac=0.005)
    c1 = QuantConfig.uniform(0.05, weight_frac=0.005)
    c2 = QuantConfig.uniform(0.05, weight_frac=0.01)
    c3 = QuantConfig.uniform(0.05, act_frac=0.01)
    c0_dup = QuantConfig.uniform(0.05, act_frac=0.005)
    c0_dup.meta = {"trial": "duplicate"}

    val_ppls = {c0.key(): 15.0, c1.key(): 11.0, c2.key(): 14.0, c3.key(): 16.0}
    eval_calls: list[tuple[str, str]] = []

    class _RankSwapEvaluator:
        name = "stub"

        def salience(self) -> SalienceStats:
            return StubEvaluator().salience()

        def evaluate(self, cfg: QuantConfig, split: str = "val_subset") -> EvalResult:
            eval_calls.append((cfg.key(), split))
            return EvalResult(ppl=val_ppls[cfg.key()], exception_bytes=exception_bytes(cfg))

    ctrl = SearchController(
        _RankSwapEvaluator(),
        method="random",
        budget_frac=0.05,
        seed=0,
        runs_path=tmp_path / "runs.jsonl",
    )
    trials = [
        (c0, EvalResult(ppl=10.0, exception_bytes=0.0)),  # best on val_subset, worse on val
        (c0_dup, EvalResult(ppl=10.5, exception_bytes=0.0)),  # duplicate key
        (c1, EvalResult(ppl=11.0, exception_bytes=0.0)),  # 2nd on val_subset, best on val
        (c2, EvalResult(ppl=12.0, exception_bytes=0.0)),
        (c3, EvalResult(ppl=13.0, exception_bytes=0.0)),
    ]
    best_cfg, best_res, promoted = ctrl.promote_top_k(trials, split="val", top_k=3)
    assert len(promoted) == 3
    assert [c.key() for c, _ in promoted] == [c0.key(), c1.key(), c2.key()]
    assert eval_calls == [(c0.key(), "val"), (c1.key(), "val"), (c2.key(), "val")]
    assert best_cfg.key() == c1.key() and best_res.ppl == 11.0

    _, _, promoted_dup = ctrl.promote_top_k(
        [(c0, trials[0][1]), (c0_dup, trials[1][1])], split="val", top_k=5
    )
    assert len(promoted_dup) == 1


def test_record_final_writes_both_and_guards_duplicate_test(tmp_path: Path):
    runs_path = tmp_path / "runs.jsonl"
    final_out = tmp_path / "final_rl_joint.jsonl"
    ctrl = SearchController(
        StubEvaluator(),
        method="rl_joint",
        budget_frac=0.05,
        seed=0,
        runs_path=runs_path,
        final_out=final_out,
    )
    cfg = QuantConfig.uniform(0.05, act_frac=0.005)
    res = EvalResult(ppl=12.3, exception_bytes=exception_bytes(cfg))

    ctrl.record_final(cfg, res, split="test", n_configs_evaluated=10, search_wall_s=1.5, notes="smoke")
    for path in (runs_path, final_out):
        rows = load_results(path, allow_stub=True)
        assert len(rows) == 1
        assert rows[0]["is_final"] is True and rows[0]["split"] == "test"

    with pytest.raises(RuntimeError, match="test split already recorded"):
        ctrl.record_final(cfg, res, split="test", n_configs_evaluated=10, search_wall_s=1.5)

    ctrl.record_final(cfg, res, split="test", n_configs_evaluated=10, search_wall_s=1.5, force_test=True)
    for path in (runs_path, final_out):
        rows = load_results(path, allow_stub=True)
        assert len(rows) == 2 and all(r["is_final"] is True for r in rows)


def test_ppo_hyperparams_divisible():
    for episodes in (1, 3, 10, 100):
        hp = ppo_hyperparams(episodes)
        assert hp["n_steps"] >= hp["batch_size"]
        assert hp["n_steps"] % hp["batch_size"] == 0

    hp_small = ppo_hyperparams(3, n_layers=8)
    assert hp_small["n_steps"] >= hp_small["batch_size"]
    assert hp_small["n_steps"] % hp_small["batch_size"] == 0


def test_train_ppo_completes_max_unique_and_resumes(tmp_path: Path):
    ckpt_dir = tmp_path / "ckpt"
    ev1 = StubEvaluator()
    eval_keys: list[str] = []
    best_cfg, best_res, trials = train(
        ev1,
        0.05,
        episodes=4,
        seed=0,
        checkpoint_dir=ckpt_dir,
        checkpoint_every=2,
        on_eval=lambda cfg, _res: eval_keys.append(cfg.key()),
        ppo_cls=_FakePPO,
        masker_cls=_FakeMasker,
    )
    assert len(trials) == 4 and len(eval_keys) == 4
    assert best_res.ppl == min(r.ppl for _, r in trials)
    assert best_cfg.key() == min(trials, key=lambda t: t[1].ppl)[0].key()

    ckpt_zip = ckpt_dir / "ppo_stub_joint_b5_s0.zip"
    ckpt_state = ckpt_dir / "ppo_stub_joint_b5_s0_state.json"
    assert ckpt_zip.exists() and ckpt_state.exists()
    assert json.loads(ckpt_state.read_text())["episodes_done"] == 4

    ev_resume = StubEvaluator()
    resumed_keys: list[str] = []
    _, _, trials_resumed = train(
        ev_resume,
        0.05,
        episodes=6,
        seed=0,
        checkpoint_dir=ckpt_dir,
        checkpoint_every=2,
        on_eval=lambda cfg, _res: resumed_keys.append(cfg.key()),
        ppo_cls=_FakePPO,
        masker_cls=_FakeMasker,
    )
    assert len(resumed_keys) == 2
    assert len(trials_resumed) == 6
    assert json.loads(ckpt_state.read_text())["episodes_done"] == 6

    ev_done = StubEvaluator()
    done_keys: list[str] = []
    _, _, trials_done = train(
        ev_done,
        0.05,
        episodes=6,
        seed=0,
        checkpoint_dir=ckpt_dir,
        on_eval=lambda cfg, _res: done_keys.append(cfg.key()),
        ppo_cls=_FakePPO,
        masker_cls=_FakeMasker,
    )
    assert len(done_keys) == 0
    assert len(trials_done) == 6
    assert ev_done.calls == 1

    # Missing policy zip with partial state fails fast rather than resetting policy silently.
    ckpt_zip.unlink()
    with pytest.raises(FileNotFoundError, match="policy archive"):
        train(
            StubEvaluator(),
            0.05,
            episodes=8,
            seed=0,
            checkpoint_dir=ckpt_dir,
            ppo_cls=_FakePPO,
            masker_cls=_FakeMasker,
        )

    ev_cap = StubEvaluator()
    _, _, trials_cap = train(
        ev_cap,
        0.05,
        episodes=10,
        seed=5,
        max_unique_evals=3,
        ppo_cls=_FakePPO,
        masker_cls=_FakeMasker,
    )
    assert len({c.key() for c, _ in trials_cap}) == 3
    assert len(trials_cap) < 10


def test_run_search_avoids_val_selection_bias_and_guards_test_before_eval(tmp_path: Path):
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_search

    splits_seen: list[str] = []

    class _CountingStub(StubEvaluator):
        def evaluate(self, cfg: QuantConfig, split: str = "val_subset") -> EvalResult:
            splits_seen.append(split)
            return super().evaluate(cfg, split=split)

    ev = _CountingStub()
    runs_path = tmp_path / "runs.jsonl"
    final_out = tmp_path / "final_random.jsonl"

    # final_split="val" must evaluate only 1 config on val even with top_k=5 (no val re-ranking bias).
    run_search.run_search(
        ev,
        "random",
        0.05,
        n=6,
        seed=0,
        top_k=5,
        runs_path=runs_path,
        final_out=final_out,
        final_split="val",
    )
    assert splits_seen.count("val") == 1

    # final_split="test" promotes top-k on val, scores test once, and blocks a repeat BEFORE calling test.
    splits_seen.clear()
    run_search.run_search(
        ev,
        "random",
        0.05,
        n=6,
        seed=1,
        top_k=3,
        runs_path=runs_path,
        final_out=final_out,
        final_split="test",
    )
    assert splits_seen.count("val") == 3
    assert splits_seen.count("test") == 1

    splits_seen.clear()
    with pytest.raises(RuntimeError, match="test split already recorded"):
        run_search.run_search(
            ev,
            "random",
            0.05,
            n=6,
            seed=1,
            top_k=3,
            runs_path=runs_path,
            final_out=final_out,
            final_split="test",
        )
    assert splits_seen == []


def test_allocation_env_min_act_frac_floor_and_validation():
    env = AllocationEnv(StubEvaluator(), 0.05, ref_ppl=20.0, min_act_frac=0.005)
    env.reset(seed=0)
    done = False
    while not done:
        mask = env.action_masks()
        valid = np.flatnonzero(mask)
        assert len(valid) > 0
        assert all(ACTIONS[i][1] >= 0.005 for i in valid)
        assert not any(mask[i] for i, (_, a) in enumerate(ACTIONS) if a < 0.005)
        greedy_idx = int(valid[np.argmax(env.costs[valid])])
        _, _, done, _, info = env.step(greedy_idx)

    cfg = info["cfg"]
    assert len(cfg.allocs) == env.spec.n_layers
    assert is_feasible(cfg)
    assert sum(a.act_frac == 0.0 for a in cfg.allocs) == 0
    assert all(a.act_frac >= 0.005 for a in cfg.allocs)

    with pytest.raises(ValueError):
        AllocationEnv(StubEvaluator(), 0.05, mode="weight_only", ref_ppl=20.0, min_act_frac=0.005)

    for bad_min_act in (-0.01, 0.003, 0.04):
        with pytest.raises(ValueError):
            AllocationEnv(StubEvaluator(), 0.05, ref_ppl=20.0, min_act_frac=bad_min_act)


def test_random_valid_min_act_frac_floor():
    rng = np.random.default_rng(123)
    for _ in range(50):
        cfg = random_valid(0.05, rng, min_act_frac=0.005)
        assert is_feasible(cfg)
        assert len(cfg.allocs) == TINYLLAMA.n_layers
        assert all(a.act_frac >= 0.005 for a in cfg.allocs)


def test_train_ppo_min_act_frac_checkpoint_and_hyperparams(tmp_path: Path):
    hp = ppo_hyperparams(100)
    assert hp["n_steps"] == 44 and hp["batch_size"] == 22

    ckpt_dir = tmp_path / "ckpt_ma"
    ev = StubEvaluator()
    best_cfg, _, trials = train(
        ev,
        0.05,
        episodes=2,
        seed=0,
        checkpoint_dir=ckpt_dir,
        checkpoint_every=2,
        min_act_frac=0.005,
        ppo_cls=_FakePPO,
        masker_cls=_FakeMasker,
    )
    assert (ckpt_dir / "ppo_stub_joint_b5_ma50_s0.zip").exists()
    assert (ckpt_dir / "ppo_stub_joint_b5_ma50_s0_state.json").exists()
    assert is_feasible(best_cfg)
    assert all(all(a.act_frac >= 0.005 for a in cfg.allocs) for cfg, _ in trials)


def test_run_b6_colab_find_completed_filters_by_min_act_frac(tmp_path: Path):
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import run_b6_colab
    import run_search

    ev = StubEvaluator()
    with pytest.raises(ValueError, match="rl_weight_only requires min_act_frac=0.0"):
        run_search.run_search(ev, "rl_weight_only", 0.05, min_act_frac=0.005)

    runs_path = tmp_path / "runs.jsonl"
    final_path = tmp_path / "final_random.jsonl"

    out_unconstrained = run_search.run_search(
        ev,
        "random",
        0.05,
        n=4,
        seed=0,
        min_act_frac=0.0,
        runs_path=runs_path,
        final_out=final_path,
        final_split="val",
    )
    assert out_unconstrained.final_rec.config["meta"]["min_act_frac"] == 0.0

    # Unconstrained row (0.0) must not satisfy Option B (0.005).
    assert (
        run_b6_colab._find_completed(
            final_path,
            ev,
            "random",
            0.05,
            0,
            "val",
            episodes=100,
            max_unique_evals=None,
            min_act_frac=0.005,
        )
        is None
    )
    assert (
        run_b6_colab._find_completed(
            final_path,
            ev,
            "random",
            0.05,
            0,
            "val",
            episodes=100,
            max_unique_evals=None,
            min_act_frac=0.0,
        )
        is not None
    )

    out_opt_b = run_search.run_search(
        ev,
        "random",
        0.05,
        n=4,
        seed=0,
        min_act_frac=0.005,
        runs_path=runs_path,
        final_out=final_path,
        final_split="val",
    )
    assert out_opt_b.final_rec.config["meta"]["min_act_frac"] == 0.005
    assert all(a.act_frac >= 0.005 for a in out_opt_b.controller.trials[0][0].allocs)

    matched = run_b6_colab._find_completed(
        final_path,
        ev,
        "random",
        0.05,
        0,
        "val",
        episodes=100,
        max_unique_evals=None,
        min_act_frac=0.005,
    )
    assert matched is not None
    val_row, final_row = matched
    assert val_row["config"]["meta"]["min_act_frac"] == 0.005
    assert final_row["config"]["meta"]["min_act_frac"] == 0.005

    with pytest.raises(ValueError, match="min_act_frac=0.0"):
        run_search.run_search(ev, "static", 0.05, min_act_frac=0.005, runs_path=runs_path)

    cache_path = tmp_path / "shared_cache.jsonl"
    cfg_a = QuantConfig.uniform(0.05, act_frac=0.005)
    cfg_a.meta = {"method": "random", "min_act_frac": 0.0}
    CachedEvaluator(StubEvaluator(), cache_path=cache_path, method="random", seed=0).evaluate(
        cfg_a, split="val_subset"
    )
    cfg_b = QuantConfig.uniform(0.05, act_frac=0.005)
    cfg_b.meta = {"method": "random", "min_act_frac": 0.005}
    ce2 = CachedEvaluator(StubEvaluator(), cache_path=cache_path, method="random", seed=0)
    res_b = ce2.evaluate(cfg_b, split="val_subset")
    assert ce2.cache_hits == 1 and "min_act_frac" not in res_b.extra
    assert (
        build_record("random", "stub", 0.05, 0, cfg_b, res_b, "val_subset").config["meta"]["min_act_frac"]
        == 0.005
    )


def _anchored_env(**kw) -> AllocationEnv:
    return AllocationEnv(StubEvaluator(), 0.05, mode="anchored", min_act_frac=0.005, **kw)


def test_anchored_mode_actions_are_one_step_around_the_anchor():
    from rlmpq.rl.env import ANCHOR

    env = _anchored_env()
    allowed = {ACTIONS[i] for i in np.flatnonzero(env._mode_mask)}
    assert allowed == {(w, a) for w in (0.0, 0.005, 0.01) for a in (0.005, 0.01, 0.02)}
    assert (ANCHOR.weight_frac, ANCHOR.act_frac) in allowed
    ref = StubEvaluator().evaluate(QuantConfig.uniform(0.05, 0.005, 0.01), split="val_subset")
    assert env.ref_ppl == ref.ppl  # reward is measured against the uniform split itself
    with pytest.raises(ValueError, match="min_act_frac"):
        AllocationEnv(StubEvaluator(), 0.05, mode="anchored", min_act_frac=0.0)


def test_anchored_all_keep_reproduces_the_anchor_with_zero_reward():
    from rlmpq.rl.env import ANCHOR

    env = _anchored_env()
    env.reset(seed=0)
    keep = ACTIONS.index((ANCHOR.weight_frac, ANCHOR.act_frac))
    for _ in range(TINYLLAMA.n_layers):
        assert env.action_masks()[keep]
        _, r, done, _, info = env.step(keep)
    assert done and info["n_clipped"] == 0 and r == pytest.approx(0.0)
    assert all(a == ANCHOR for a in info["cfg"].allocs)


@pytest.mark.parametrize("seed", range(5))
def test_anchored_greedy_spending_stays_feasible_and_paced(seed):
    # always take the costliest unmasked action: the pace cap must leave every later block at least the floor
    env = _anchored_env()
    env.reset(seed=seed)
    budget = budget_bytes(TINYLLAMA, 0.05)
    for _ in range(TINYLLAMA.n_layers):
        mask = env.action_masks()
        assert mask.any()
        assert all(env.costs[i] <= env._pace_limit() + 1e-6 for i in np.flatnonzero(mask))
        idx = max(np.flatnonzero(mask), key=lambda i: env.costs[i])
        _, _, done, _, info = env.step(int(idx))
    assert done and is_feasible(info["cfg"])
    assert exception_bytes(info["cfg"]) <= budget + 1e-6
    assert all(a.act_frac >= 0.005 for a in info["cfg"].allocs)


def test_pace_cap_off_by_default_outside_anchored_mode():
    env = AllocationEnv(StubEvaluator(), 0.05, min_act_frac=0.005)
    assert env.pace_cap is None and env._pace_limit() == math.inf


def test_train_ppo_anchored_runs_on_stub(tmp_path: Path):
    pytest.importorskip("sb3_contrib")
    best_cfg, best_res, trials = train(
        StubEvaluator(), 0.05, episodes=4, seed=0, mode="anchored", min_act_frac=0.005
    )
    assert len(trials) >= 4 and is_feasible(best_cfg)
    ws, acts = {0.0, 0.005, 0.01}, {0.005, 0.01, 0.02}
    assert all(a.weight_frac in ws and a.act_frac in acts for c, _ in trials for a in c.allocs)


def test_ppo_overrides_apply_and_reject_typos():
    from rlmpq.rl.train_ppo import hyperparams

    assert hyperparams(100, 22) == ppo_hyperparams(100)
    hp = hyperparams(100, 22, {"learning_rate": 1e-3, "ent_coef": 0.05, "n_epochs": 4, "update_episodes": 4})
    assert (hp["learning_rate"], hp["ent_coef"], hp["n_epochs"], hp["n_steps"]) == (1e-3, 0.05, 4, 88)
    assert hp["n_steps"] % hp["batch_size"] == 0
    with pytest.raises(ValueError, match="unknown PPO"):
        hyperparams(100, 22, {"learnig_rate": 1e-3})


def test_run_search_records_tuning_settings_in_meta(tmp_path: Path):
    pytest.importorskip("sb3_contrib")
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import run_search

    out = run_search.run_search(
        StubEvaluator(),
        "rl_anchored",
        0.05,
        episodes=4,
        min_act_frac=0.005,
        runs_path=tmp_path / "runs.jsonl",
        ppo_overrides={"learning_rate": 1e-3, "update_episodes": 4},
        pace_cap=3.0,
        notches=2,
    )
    meta = out.final_rec.config["meta"]
    assert meta["ppo_overrides"] == {"learning_rate": 1e-3, "update_episodes": 4} and meta["pace_cap"] == 3.0
    assert meta["notches"] == 2


def test_random_anchored_matches_rl_action_space_and_is_unique():
    from rlmpq.baselines.search import random_policy_search

    seen = []
    best_cfg, best_res, trials = random_policy_search(
        StubEvaluator(), 0.05, 20, seed=1, on_eval=lambda c, r: seen.append(c.key())
    )
    assert len(trials) == 20 and len(set(seen)) == 20
    ws, acts = {0.0, 0.005, 0.01}, {0.005, 0.01, 0.02}
    for cfg, _ in trials:
        assert is_feasible(cfg) and all(a.weight_frac in ws and a.act_frac in acts for a in cfg.allocs)
    again = random_policy_search(StubEvaluator(), 0.05, 20, seed=1)[2]
    assert [c.key() for c, _ in again] == [c.key() for c, _ in trials]  # seeded


def test_notches_two_widens_actions_keeps_floor_and_pace_binds():
    env = _anchored_env(notches=2)
    allowed = {ACTIONS[i] for i in np.flatnonzero(env._mode_mask)}
    ws, acts = {0.0, 0.005, 0.01, 0.02}, {0.005, 0.01, 0.02, 0.04}
    assert allowed == {(w, a) for w in ws for a in acts}  # 16 actions, 0.5% activation floor kept
    env.reset()
    assert not env.action_masks()[ACTIONS.index((0.02, 0.04))]  # 3.4x an even share > 2x pace cap
    with pytest.raises(ValueError, match="notches"):
        _anchored_env(notches=0)


def test_random_anchored_radius_two_stays_feasible_and_in_space():
    from rlmpq.baselines.search import random_policy_search

    trials = random_policy_search(StubEvaluator(), 0.05, 20, seed=0, notches=2)[2]
    ws, acts = {0.0, 0.005, 0.01, 0.02}, {0.005, 0.01, 0.02, 0.04}
    for cfg, _ in trials:
        assert is_feasible(cfg) and all(a.weight_frac in ws and a.act_frac in acts for a in cfg.allocs)
    assert any(a.weight_frac == 0.02 or a.act_frac == 0.04 for cfg, _ in trials for a in cfg.allocs)


def test_checkpoint_name_is_the_run_id_or_encodes_notches():
    from rlmpq.rl.train_ppo import _checkpoint_paths

    r1 = _checkpoint_paths("ck", "torch", "anchored", 0.05, 0, min_act_frac=0.005)[0].name
    r2 = _checkpoint_paths("ck", "torch", "anchored", 0.05, 0, min_act_frac=0.005, notches=2)[0].name
    by_id = _checkpoint_paths("ck", "torch", "anchored", 0.05, 0, notches=2, exp_id="B8.4-01")[0].name
    assert r1 == "ppo_torch_anchored_b5_ma50_s0.zip" and r2 == "ppo_torch_anchored_b5_ma50_n2_s0.zip"
    assert by_id == "ppo_B8.4-01.zip"


def test_cached_row_does_not_leak_run_settings_into_another_run():
    from rlmpq.rl.controller import _result_from_row

    row = {
        "ppl": 11.0,
        "exception_bytes": 1.0,
        "config": {
            "meta": {
                "notches": 2,
                "pace_cap": 3.0,
                "ppo_overrides": {"learning_rate": 1e-3},
                "dtype": "float16",
            }
        },
    }
    assert _result_from_row(row).extra == {"dtype": "float16"}


def test_notches_rejected_outside_anchored_methods(tmp_path: Path):
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import run_search

    with pytest.raises(ValueError, match="notches"):
        run_search.run_search(StubEvaluator(), "rl_joint", 0.05, notches=2, runs_path=tmp_path / "r")


def test_exp_id_recorded_and_test_scored_once_across_result_files(tmp_path: Path):
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import run_search

    with pytest.raises(ValueError, match="experiment ID"):
        run_search.run_search(StubEvaluator(), "static", 0.05, exp_id="tuning-1", runs_path=tmp_path / "r")
    runs = tmp_path / "runs.jsonl"
    out = run_search.run_search(
        StubEvaluator(),
        "static",
        0.05,
        exp_id="B8.3-01",
        runs_path=runs,
        final_out=tmp_path / "B8.3.jsonl",
        final_split="test",
    )
    assert out.final_rec.config["meta"]["exp_id"] == "B8.3-01"
    (tmp_path / "other_runs.jsonl").write_text("")
    with pytest.raises(
        RuntimeError, match="test split already recorded"
    ):  # a new step file cannot re-score test
        run_search.run_search(
            StubEvaluator(),
            "static",
            0.05,
            exp_id="B8.4-01",
            runs_path=tmp_path / "other_runs.jsonl",
            final_out=tmp_path / "B8.4.jsonl",
            final_split="test",
        )


def test_search_rows_record_best_val_subset_ppl(tmp_path: Path):
    import sys

    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import run_search

    out = run_search.run_search(StubEvaluator(), "random", 0.05, n=8, runs_path=tmp_path / "r.jsonl")
    trial_ppl = [
        r["ppl"] for r in load_results(tmp_path / "r.jsonl", allow_stub=True) if r["split"] == "val_subset"
    ]
    assert out.final_rec.config["meta"]["best_val_subset_ppl"] == pytest.approx(min(trial_ppl))


def _import_score_test():
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import score_test

    return score_test


def _committed_val_row(results: Path, run_id: str = "abc12345") -> dict:
    cfg = QuantConfig.uniform(0.05, weight_frac=0.005, act_frac=0.01)
    cfg = QuantConfig.from_dict(
        {**cfg.to_dict(), "meta": {"exp_id": "B9.1-01", "pace_cap": 1.5, "notches": 1, "gpu": "Tesla T4"}}
    )
    res = StubEvaluator().evaluate(cfg, split="val")
    rec = build_record(
        "rl_anchored", "torch", 0.05, 1, cfg, res, "val", is_final=True, n_configs_evaluated=300
    )
    rec.run_id = run_id
    results.mkdir(exist_ok=True)
    (results / "B9.1.jsonl").write_text(json.dumps(rec.__dict__) + "\n")
    (results / "B9.1-01.trials.jsonl").write_text(json.dumps(rec.__dict__) + "\n")  # ignored
    return json.loads((results / "B9.1.jsonl").read_text())


def test_score_test_scores_the_validation_pick_once(tmp_path: Path):
    score_test = _import_score_test()
    results = tmp_path / "results"
    row = _committed_val_row(results)
    assert score_test.find_val_row("abc12345", results, committed_only=False) == row

    splits: list[str] = []

    class _Counting(StubEvaluator):
        def evaluate(self, cfg, split="val_subset"):
            splits.append(split)
            return super().evaluate(cfg, split=split)

    out = results / "B9.2.jsonl"
    rec = score_test.score_test(_Counting(), row, "B9.2-02", out)
    assert splits == ["test"]
    assert (rec.method, rec.seed, rec.split, rec.is_final) == ("rl_anchored", 1, "test", True)
    assert rec.config["allocs"] == row["config"]["allocs"]
    meta = rec.config["meta"]
    assert meta["exp_id"] == "B9.2-02" and meta["selected_from"] == "abc12345"
    assert meta["selected_from_exp_id"] == "B9.1-01" and meta["pace_cap"] == 1.5
    assert "gpu" not in meta  # validation provenance is not copied onto the test row
    assert len(load_results(out, allow_stub=True)) == 1

    # A second test score for the same method, budget and seed is refused before evaluating, from any step.
    with pytest.raises(RuntimeError, match="test split already recorded"):
        score_test.score_test(_Counting(), row, "B9.3-01", results / "B9.3.jsonl")
    assert splits == ["test"]


def test_score_test_rejects_bad_sources(tmp_path: Path):
    score_test = _import_score_test()
    results = tmp_path / "results"
    row = _committed_val_row(results)
    with pytest.raises(ValueError, match="found 0"):
        score_test.find_val_row("missing0", results, committed_only=False)
    (results / "B9.1.jsonl").write_text(json.dumps({**row, "split": "test"}) + "\n")
    with pytest.raises(ValueError, match="not a final validation row"):
        score_test.find_val_row("abc12345", results, committed_only=False)
    with pytest.raises(ValueError, match="experiment ID"):
        score_test.score_test(StubEvaluator(), row, "test-run", results / "B9.2.jsonl")


def test_score_test_refuses_a_second_environment_in_one_step(tmp_path: Path):
    score_test = _import_score_test()
    results = tmp_path / "results"
    row = _committed_val_row(results)
    out = results / "B9.2.jsonl"
    score_test.score_test(StubEvaluator(), row, "B9.2-02", out)

    calls: list[str] = []

    class _OtherTorch(StubEvaluator):
        env = {"torch": "other"}

        def evaluate(self, cfg, split="val_subset"):
            calls.append(split)
            return super().evaluate(cfg, split=split)

    with pytest.raises(SystemExit, match="was scored in"):  # refused before evaluating
        score_test.score_test(_OtherTorch(), {**row, "seed": 2}, "B9.2-03", out)
    with pytest.raises(SystemExit, match="was scored in"):  # and against a reference step file
        score_test.score_test(
            _OtherTorch(), {**row, "seed": 2}, "B9.3-02", results / "B9.3.jsonl", match_env=out
        )
    assert calls == [] and len(load_results(out, allow_stub=True)) == 1


def test_score_test_checks_setup_and_calibration_for_torch(tmp_path: Path, monkeypatch):
    score_test = _import_score_test()
    monkeypatch.setattr(score_test, "fp16_reference", lambda split, model_id=None: None)
    results = tmp_path / "results"
    row = _committed_val_row(results)
    row["config"]["meta"] |= {"batch_size": 8, "torch": "2.x", "calibration_ids_sha256": "aaa"}

    class _FakeTorch(StubEvaluator):
        name = "torch"

        def __init__(self, gpu, calib):
            super().__init__()
            self.env, self.batch_size, self.calib = {"gpu": gpu, "torch": "2.x"}, 8, calib

        def evaluate(self, cfg, split="val_subset"):
            res = super().evaluate(cfg, split=split)
            return EvalResult(res.ppl, res.exception_bytes, extra={"calibration_ids_sha256": self.calib})

    out = results / "B9.2.jsonl"
    with pytest.raises(SystemExit, match="was scored in"):  # another GPU: refused before evaluating
        score_test.score_test(_FakeTorch("NVIDIA L4", "aaa"), row, "B9.2-02", out)
    with pytest.raises(SystemExit, match="calibration data differs"):
        score_test.score_test(_FakeTorch("Tesla T4", "bbb"), row, "B9.2-02", out)
    assert not out.exists()
    rec = score_test.score_test(_FakeTorch("Tesla T4", "aaa"), row, "B9.2-02", out)
    assert rec.split == "test"


def test_uniform_fill_fills_the_budget_and_picks_on_val_subset(tmp_path: Path):
    weights = uniform_fill_weight_fracs(0.05, 0.005)
    assert weights[0] == 0.0 and weights[1] == 0.0005
    assert not is_feasible(QuantConfig.uniform(0.05, round(weights[-1] + 0.0005, 6), 0.005))
    for w in weights:
        a = uniform_fill_act_frac(0.05, w)
        assert is_feasible(QuantConfig.uniform(0.05, w, a))
        assert not is_feasible(QuantConfig.uniform(0.05, w, round(a + 0.0005, 6)))  # nothing left to add

    splits: list[str] = []

    class _Counting(StubEvaluator):
        def evaluate(self, cfg, split="val_subset"):
            splits.append(split)
            return super().evaluate(cfg, split=split)

    ev = _Counting()
    best, res, trials = uniform_fill_search(ev, 0.05, min_act_frac=0.005)
    assert len(trials) == len(weights) and set(splits) == {"val_subset"}
    assert all(len({(a.weight_frac, a.act_frac) for a in c.allocs}) == 1 for c, _ in trials)
    assert res.ppl == min(r.ppl for _, r in trials) and best.meta["method"] == "uniform_fill"

    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_search

    splits.clear()
    out = run_search.run_search(
        ev, "uniform_fill", 0.05, min_act_frac=0.005, runs_path=tmp_path / "r.jsonl", exp_id="B9.3-01"
    )
    assert splits.count("val") == 1 and out.n_unique == len(weights)
    assert out.final_rec.method == "uniform_fill" and out.final_rec.config["meta"]["exp_id"] == "B9.3-01"


def _fine_env(**kw):
    return AllocationEnv(StubEvaluator(), 0.05, mode="anchored_fine", min_act_frac=0.015, **kw)


def test_anchored_fine_actions_keep_and_reserve():
    from rlmpq.rl.env import ANCHOR_FINE, FINE_ACTIONS

    env = _fine_env()
    assert env.actions == FINE_ACTIONS and env.action_space.n == 9 and env.pace_cap == 2.0
    assert env._reserve_unit == pytest.approx(min(env.costs))  # cheapest fine action, not the old floor
    env.reset(seed=0)
    keep = FINE_ACTIONS.index((ANCHOR_FINE.weight_frac, ANCHOR_FINE.act_frac))
    for _ in range(TINYLLAMA.n_layers):
        assert env.action_masks()[keep]
        _, r, done, _, info = env.step(keep)
    # keeping the anchor everywhere is the budget-filling uniform split, with zero reward against itself
    assert done and info["n_clipped"] == 0 and r == pytest.approx(0.0)
    assert all(a == ANCHOR_FINE for a in info["cfg"].allocs) and is_feasible(info["cfg"])

    with pytest.raises(ValueError, match="min_act_frac must be 0.015"):
        AllocationEnv(StubEvaluator(), 0.05, mode="anchored_fine", min_act_frac=0.005)
    with pytest.raises(ValueError, match="notches must be 1"):
        _fine_env(notches=2)
    with pytest.raises(ValueError, match="use 0.05"):
        AllocationEnv(StubEvaluator(), 0.10, mode="anchored_fine", min_act_frac=0.015)
    with pytest.raises(ValueError, match="pace_cap below 1"):
        _fine_env(pace_cap=0.5)
    obs, _ = env.reset(seed=0)
    env.step(FINE_ACTIONS.index((0.002, 0.025)))
    assert env._obs()[4:6] == pytest.approx([1.0, 1.0])  # previous block at the fine grid's maxima


@pytest.mark.parametrize("seed", range(3))
def test_anchored_fine_greedy_and_clipped_spending_stay_feasible(seed):
    from rlmpq.rl.env import FINE_ACTIONS

    env = _fine_env(pace_cap=1.5)
    env.reset(seed=seed)
    costliest = max(range(len(FINE_ACTIONS)), key=lambda i: env.costs[i])
    for _ in range(TINYLLAMA.n_layers):
        assert env.action_masks().any()
        _, _, done, _, info = env.step(costliest)  # clipped once the budget runs short
    assert done and is_feasible(info["cfg"]) and info["n_clipped"] > 0
    assert all((a.weight_frac, a.act_frac) in FINE_ACTIONS for a in info["cfg"].allocs)


def test_fine_methods_run_through_run_search(tmp_path: Path):
    pytest.importorskip("sb3_contrib")
    import sys

    from rlmpq.rl.env import FINE_ACT_FRACS, FINE_WEIGHT_FRACS

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_search

    kw = dict(min_act_frac=0.015, pace_cap=1.5, runs_path=tmp_path / "r.jsonl")
    for method, extra in (("rl_anchored_fine", {"episodes": 4}), ("random_anchored_fine", {"n": 6})):
        out = run_search.run_search(StubEvaluator(), method, 0.05, **kw, **extra)
        meta = out.final_rec.config["meta"]
        assert meta["pace_cap"] == 1.5 and meta["notches"] == 1
        allocs = out.final_rec.config["allocs"]
        assert all(a["weight_frac"] in FINE_WEIGHT_FRACS and a["act_frac"] in FINE_ACT_FRACS for a in allocs)
    with pytest.raises(ValueError, match="notches"):
        run_search.run_search(StubEvaluator(), "rl_anchored_fine", 0.05, notches=2, **kw)


def _scripts_on_path():
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)


def test_paired_gap_is_exact_for_identical_and_shifted_losses():
    _scripts_on_path()
    from window_intervals import as_ratio, paired_gap

    rng = np.random.default_rng(1)
    a = rng.normal(1500.0, 50.0, size=521)
    assert paired_gap(a, a) == (0.0, 0.0, 0.0)
    mean, lo, hi = paired_gap(a + 2.0, a)  # every window 2 nats worse: no spread to resample
    assert mean == pytest.approx(2.0) and lo == pytest.approx(2.0) and hi == pytest.approx(2.0)
    assert as_ratio(511.0 * math.log(1.01), 511) == pytest.approx(0.01)
    with pytest.raises(ValueError, match="paired"):
        paired_gap(a, a[:-1])


def test_paired_gap_interval_covers_noisy_gap_and_is_reproducible():
    _scripts_on_path()
    from window_intervals import paired_gap

    rng = np.random.default_rng(2)
    b = rng.normal(1500.0, 50.0, size=521)
    a = b + rng.normal(0.5, 5.0, size=521)
    mean, lo, hi = paired_gap(a, b)
    assert lo < mean < hi and lo > 0.0  # a real 0.5-nat gap against 5-nat window noise on 521 windows
    assert paired_gap(a, b) == (mean, lo, hi)
    noise = rng.normal(0.0, 5.0, size=521)
    _, lo0, hi0 = paired_gap(b + noise - noise.mean(), b)  # no gap at all: the interval straddles zero
    assert lo0 < 0.0 < hi0


def _fake_torch_ev(ppl, n_windows=70):
    from types import SimpleNamespace

    from rlmpq.eval.perplexity import PplResult

    window_nll = (511 * math.log(ppl),) * n_windows  # adds up to ppl, as wikitext2_eval's do
    res = PplResult(ppl, n_windows, n_windows * 511, "sha", window_nll)
    ev = SimpleNamespace(
        name="torch",
        tok=None,
        batch_size=8,
        calibration_sha="calib",
        env={"gpu": "Tesla T4", "torch": "t", "transformers": "tr", "datasets": "d", "python": "p"},
        build=lambda cfg: None,
    )
    return ev, res


def test_window_rescore_reproduces_source_and_keeps_window_losses(tmp_path: Path, monkeypatch):
    _scripts_on_path()
    import rlmpq.eval.perplexity as perplexity
    import window_rescore

    cfg = QuantConfig.uniform(0.05, 0.001, 0.0195)
    src = {
        "run_id": "abc12345",
        "method": "uniform_fill",
        "evaluator": "torch",
        "budget_frac": 0.05,
        "seed": 0,
        "split": "val",
        "ppl": 11.0,
        "config": QuantConfig(
            0.05,
            cfg.allocs,
            meta={
                "exp_id": "B9.3-02",
                "calibration_ids_sha256": "calib",
                "gpu": "Tesla T4",
                "batch_size": 8,
                "torch": "t",
                "transformers": "tr",
                "datasets": "d",
                "python": "p",
            },
        ).to_dict(),
    }
    (tmp_path / "B9.3.jsonl").write_text(json.dumps(src) + "\n")
    trial = {**src, "split": "val_subset", "ppl": 11.5}  # a search logs its pick in its trials too
    (tmp_path / "B9.3-02.trials.jsonl").write_text(json.dumps(trial) + "\n")
    assert window_rescore.find_row("abc12345", tmp_path, committed_only=False)["ppl"] == 11.0
    (tmp_path / "B9.3.jsonl").write_text("")
    assert window_rescore.find_row("abc12345", tmp_path, committed_only=False)["split"] == "val_subset"
    with pytest.raises(ValueError, match="found 0"):
        window_rescore.find_row("nope", tmp_path, committed_only=False)

    monkeypatch.setattr(window_rescore, "fp16_reference", lambda split, model_id=None: None)
    ev, res = _fake_torch_ev(11.0)
    monkeypatch.setattr(perplexity, "wikitext2_eval", lambda *a, **k: res)
    out = tmp_path / "B10.4.jsonl"
    row = window_rescore.rescore(ev, src, "B10.4-01", out)
    assert row["split"] == "val" and row["window_nll"] == list(res.window_nll)
    meta = row["config"]["meta"]
    assert meta["exp_id"] == "B10.4-01" and meta["selected_from"] == "abc12345"
    assert meta["source_ppl_rel_diff"] == 0.0
    assert QuantConfig.from_dict(row["config"]).key() == cfg.key()
    assert load_results(out)[0]["window_nll"] == row["window_nll"]

    _, off = _fake_torch_ev(11.01)
    monkeypatch.setattr(perplexity, "wikitext2_eval", lambda *a, **k: off)
    with pytest.raises(SystemExit, match="does not reproduce"):
        window_rescore.rescore(ev, src, "B10.4-02", out)
    with pytest.raises(ValueError, match="experiment ID"):
        window_rescore.rescore(ev, src, "B10.4", out)

    # a trial source is checked on its quick-subset windows
    monkeypatch.setattr(perplexity, "wikitext2_eval", lambda *a, **k: res)
    assert window_rescore.rescore(ev, {**src, "split": "val_subset"}, "B10.4-02", out)["window_nll"]
    with pytest.raises(SystemExit, match="does not reproduce"):
        window_rescore.rescore(ev, {**src, "split": "val_subset", "ppl": 11.5}, "B10.4-03", out)
    moved = {**src, "config": {**src["config"], "meta": {**src["config"]["meta"], "transformers": "old"}}}
    row = window_rescore.rescore(ev, {**moved, "ppl": 11.5, "split": "val"}, "B10.4-04", out)
    assert row["config"]["meta"]["source_env_matches"] is False  # other libraries: recorded, not fatal
    other = {**src, "config": {**src["config"], "meta": {"calibration_ids_sha256": "other"}}}
    with pytest.raises(SystemExit, match="calibration"):
        window_rescore.rescore(ev, other, "B10.4-03", out)

    _scripts_on_path()
    from window_intervals import checked_rows

    rows = load_results(out)
    for r in rows:
        r["config"]["meta"] |= {"gpu": "Tesla T4", "batch_size": 8, "torch": "t"}
    assert len(checked_rows(rows)) == 3
    with pytest.raises(SystemExit, match="more than one row"):
        checked_rows(rows + rows[:1])


def test_wikitext2_eval_window_losses_add_up_to_its_perplexity(monkeypatch):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    import rlmpq.eval.perplexity as perplexity

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.emb = torch.nn.Embedding(50, 50)

        def forward(self, x):
            return SimpleNamespace(logits=self.emb(x))

    ids = list(np.random.default_rng(0).integers(0, 50, size=16 * 5 + 3))
    monkeypatch.setattr(perplexity, "load_token_ids", lambda tok, split: ids)
    assert perplexity.wikitext2_eval(Tiny(), None, "val", seq_len=16, batch_size=2).window_nll == ()
    res = perplexity.wikitext2_eval(Tiny(), None, "val", seq_len=16, batch_size=2, keep_windows=True)
    assert res.n_windows == len(res.window_nll) == 5
    assert math.exp(sum(res.window_nll) / res.n_tokens) == pytest.approx(res.ppl, rel=1e-6)


def test_block_errors_separable_isolates_a_block_and_propagated_compounds():
    torch = pytest.importorskip("torch")
    import copy
    from types import SimpleNamespace

    from rlmpq.eval.block_error import block_errors

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(8, 8)

        def forward(self, hidden_states, scale=1.0):
            return (hidden_states + torch.tanh(self.lin(hidden_states)) * scale,)

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.emb = torch.nn.Embedding(20, 8)
            self.model = SimpleNamespace(layers=torch.nn.ModuleList([Block() for _ in range(3)]))
            self.layers = self.model.layers  # registered as a submodule

        def forward(self, x, use_cache=False):
            h = self.emb(x)
            for i, layer in enumerate(self.model.layers):
                h = layer(h, scale=1.0)[0] if i % 2 else layer(hidden_states=h)[0]  # positional and keyword
            return h

    base = Tiny()
    ids = np.random.default_rng(0).integers(0, 20, size=(5, 6))
    same = block_errors(base, copy.deepcopy(base), ids, batch_size=2)
    assert all(np.allclose(v, 0.0) for v in same.values())
    quant = copy.deepcopy(base)
    with torch.no_grad():
        quant.model.layers[1].lin.weight.add_(0.5)
    err = block_errors(base, quant, ids, batch_size=2)
    assert (
        err["separable"][0] == 0.0 and err["separable"][1] > 0.0 and err["separable"][2] == pytest.approx(0.0)
    )
    assert err["propagated"][0] == 0.0 and err["propagated"][1] == pytest.approx(err["separable"][1])
    assert err["propagated"][2] > 0.0  # block 2 inherits block 1's error


def test_b12_rank_check_rule():
    _scripts_on_path()
    from b12_rank_check import spearman, verdict

    assert spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert spearman([1, 2, 3], [30, 20, 10]) == pytest.approx(-1.0)
    assert spearman([1, 1, 2], [1, 1, 2]) == pytest.approx(1.0)
    rows = [
        {"held_out": h, "quick": q, "proxy_propagated": h * 2, "proxy_separable": -h}
        for h, q in [(1.0, 3.0), (2.0, 1.0), (3.0, 2.0), (4.0, 4.0)]
    ]
    v = verdict(rows)
    assert v["propagated"]["passes"] and not v["separable"]["passes"]


def test_solve_knapsack_matches_brute_force():
    pytest.importorskip("scipy")
    import itertools

    from rlmpq.baselines.proxy_knapsack import solve_knapsack

    rng = np.random.default_rng(3)
    err = rng.uniform(0.0, 1.0, size=(4, 3))
    costs = np.array([1.0, 2.0, 4.0])
    for budget in (4.0, 7.0, 10.0, 16.0):
        best = min(
            (c for c in itertools.product(range(3), repeat=4) if costs[list(c)].sum() <= budget),
            key=lambda c: sum(err[l, k] for l, k in enumerate(c)),
        )
        got = solve_knapsack(err, costs, budget)
        assert costs[got].sum() <= budget
        assert sum(err[l, k] for l, k in enumerate(got)) == pytest.approx(
            sum(err[l, k] for l, k in enumerate(best))
        )
    with pytest.raises(ValueError, match="fits the budget"):
        solve_knapsack(err, costs, 3.0)


def test_knapsack_config_is_feasible_and_uses_fine_choices():
    pytest.importorskip("scipy")
    _scripts_on_path()
    from b12_knapsack import knapsack_config
    from rlmpq.rl.env import FINE_ACTIONS

    rng = np.random.default_rng(0)
    err = rng.uniform(0.0, 0.01, size=(TINYLLAMA.n_layers, len(FINE_ACTIONS)))
    err[:, -1] = 0.0  # the costliest choice is free of error: the budget, not the error, must bind
    cfg, pick = knapsack_config(err)
    assert is_feasible(cfg)
    assert {(a.weight_frac, a.act_frac) for a in cfg.allocs} <= set(FINE_ACTIONS)
    assert [FINE_ACTIONS[k] for k in pick] == [(a.weight_frac, a.act_frac) for a in cfg.allocs]


def test_b12_sample_is_fixed_and_fresh():
    _scripts_on_path()
    from b12_rank_check import sample_late_rl

    ids = sample_late_rl()
    assert len(ids) == len(set(ids)) == 20 and ids == sample_late_rl()


def test_demo_replay_rebuilds_committed_allocations_and_matches_registry():
    pytest.importorskip("scipy")
    pytest.importorskip("gymnasium")
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import demo_replay

    d = demo_replay.build()
    tiny, qwen = d["models"]
    for m in (tiny, qwen):
        assert all(len(e["steps"]) == m["n_layers"] for e in m["episodes"])
        # every RL and random choice is one the training environment allowed, and no allocation is over budget
        assert all(s["allowed"] for e in m["episodes"] if e["kind"] in ("rl", "random") for s in e["steps"])
        for e in m["episodes"]:
            assert sum(s["options"][s["chosen"]]["mib"] for s in e["steps"]) <= m["budget_mib"] + 1e-9
    ep = {e["key"]: e for e in tiny["episodes"]}
    assert tiny["price_mismatched_blocks"] <= 2  # the price rule reproduces the exact solver on 20+ of 22
    assert round(ep["uniform"]["test"], 3) == 10.982 and round(ep["exact"]["test"], 3) == 10.998
    # one run per search method, the seed with the best full-validation score (never test)
    assert list(ep) == ["uniform", "exact", "rl", "rand"]
    assert ep["rl"]["run_id"] == "df7cd96b" and ep["rand"]["run_id"] == "1462a9f5"
    assert set(tiny["training"]) == {"rl", "rand"}
    # B13.1: the recovered policy probabilities sit on every TinyLlama RL step and give blocked options zero
    for s in ep["rl"]["steps"]:
        assert abs(sum(o["p"] for o in s["options"]) - 1) < 1e-5 and s["options"][s["chosen"]]["p"] > 0
    q = {e["key"]: e for e in qwen["episodes"]}
    assert list(q) == ["uniform", "rl", "rand"]
    assert [q[k]["run_id"] for k in ("rl", "rand")] == ["2787c8d6", "5f70f960"]
    assert [round(q[k]["test"], 3) for k in ("uniform", "rl", "rand")] == [9.673, 9.665, 9.661]


def test_b13_policy_replay_reproduces_a_logged_run_exactly_and_records_probabilities():
    """Train RL v3 for a few episodes on the stub evaluator, then retrain from that log with recording on:
    the replay must propose every logged configuration in order, and record a valid distribution per layer."""
    pytest.importorskip("sb3_contrib")
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import b13_policy_replay as b
    from rlmpq.evaluator import StubEvaluator
    from rlmpq.rl import train_ppo

    stub = StubEvaluator()
    orig = stub.evaluate
    rows = []
    stub.evaluate = lambda cfg, split="val_subset": rows.append((cfg, orig(cfg, split))) or rows[-1][1]
    train_ppo.train(
        stub,
        0.05,
        episodes=8,
        seed=3,
        mode="anchored_fine",
        max_unique_evals=8,
        min_act_frac=0.015,
        pace_cap=1.5,
        ppo_cls=None,
    )
    as_row = lambda c, r: {"config": c.to_dict(), "ppl": r.ppl, "exception_bytes": r.exception_bytes}  # noqa: E731
    reference = {rows[0][0].key(): as_row(*rows[0])}
    log = [as_row(c, r) for c, r in rows[1:]]
    ev = b.LogEvaluator(log, reference)
    ev.salience = stub.salience
    err, probs = b.retrain(
        ev,
        0.05,
        3,
        max_unique_evals=8,
        min_act_frac=0.015,
        pace_cap=1.5,
        record=(0, len(log) - 1),
        device="cpu",
    )
    assert err is None and ev.episode == len(log)
    for p in probs.values():
        assert len(p) == 22 and all(abs(sum(x) - 1) < 1e-5 for x in p)


def test_reproduce_script_lists_its_steps():
    import subprocess

    script = str(Path(__file__).resolve().parents[1] / "scripts/reproduce.sh")
    out = subprocess.run(["bash", script, "--list"], capture_output=True, text=True)
    assert out.returncode == 0 and "b14.1" in out.stdout and "calibration" in out.stdout
    bad = subprocess.run(["bash", script, "--rerun", "nope"], capture_output=True)
    assert bad.returncode == 2
