import numpy as np

from rlmpq.baselines.search import random_valid, static_saliency
from rlmpq.config import TINYLLAMA, QuantConfig
from rlmpq.evaluator import StubEvaluator
from rlmpq.memory import budget_bytes, exception_bytes, is_feasible, w4a4_weight_bytes
from rlmpq.rl.env import AllocationEnv


def test_tinyllama_param_count():
    # 22 blocks x 44.04M linear params ~= 969M; plus 2 x 65.5M embeddings ~= 1.1B total
    assert 960e6 < TINYLLAMA.quantized_params < 975e6


def test_budget_scale():
    mib = w4a4_weight_bytes(TINYLLAMA) / 2**20
    assert 480 < mib < 500
    assert abs(budget_bytes(TINYLLAMA, 0.05) - 0.05 * w4a4_weight_bytes(TINYLLAMA)) < 1


def test_roundtrip():
    cfg = static_saliency(StubEvaluator().salience(), 0.05)
    assert QuantConfig.from_dict(cfg.to_dict()).key() == cfg.key()


def test_baselines_feasible_and_use_budget():
    sal = StubEvaluator().salience()
    rng = np.random.default_rng(0)
    for b in (0.05, 0.10):
        s = static_saliency(sal, b)
        assert is_feasible(s) and exception_bytes(s) > 0.8 * budget_bytes(TINYLLAMA, b)
        for _ in range(20):
            assert is_feasible(random_valid(b, rng))


def test_env_episode_is_feasible():
    env = AllocationEnv(StubEvaluator(), 0.05)
    obs, _ = env.reset(seed=0)
    rng = np.random.default_rng(0)
    done = False
    while not done:
        obs, r, done, _, info = env.step(int(rng.integers(env.action_space.n)))
        assert env.observation_space.contains(obs)
    assert is_feasible(info["cfg"]) and np.isfinite(r)


def test_stub_more_budget_helps():
    ev = StubEvaluator()
    sal = ev.salience()
    p0 = ev.evaluate(QuantConfig.uniform(0.05)).ppl
    p5 = ev.evaluate(static_saliency(sal, 0.05)).ppl
    p10 = ev.evaluate(static_saliency(sal, 0.10)).ppl
    assert p0 > p5 > p10
