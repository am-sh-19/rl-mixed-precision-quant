import numpy as np

from rlmpq.baselines.search import random_valid, static_saliency
from rlmpq.config import TINYLLAMA, LayerAlloc, QuantConfig
from rlmpq.evaluator import StubEvaluator
from rlmpq.memory import (
    REF_TOKENS,
    budget_bytes,
    exception_bytes,
    is_feasible,
    layer_exception_bytes,
    w4a4_weight_bytes,
)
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


def test_memory_accounting_is_pinned_to_hand_computed_bytes():
    """Decision A-2 in numbers: a change to REF_TOKENS, the index width or the sidecar shape fails here.

    One block has six linears with 2048 inputs (outputs 2048, 256, 256, 2048, 5632, 5632: 15872 in all) and
    down_proj with 5632 inputs and 2048 outputs. At a fraction of 0.005 that is round(10.24) = 10 channels
    in each of the six and round(28.16) = 28 in down_proj."""
    assert REF_TOKENS == 512
    # activation path: (6 * 10 + 28) outlier channels per token, 512 tokens, FP16 value + int32 index
    assert layer_exception_bytes(TINYLLAMA, LayerAlloc(0.0, 0.005)) == 88 * 512 * (2 + 4) == 270_336
    # weight path: FP16 column of out_features per channel, plus one int32 index per channel
    assert (
        layer_exception_bytes(TINYLLAMA, LayerAlloc(0.005, 0.0)) == 10 * 15_872 * 2 + 28 * 2048 * 2 + 88 * 4
    )
    assert layer_exception_bytes(TINYLLAMA, LayerAlloc(0.005, 0.005)) == 270_336 + 432_480
    # the budget denominator: 968,884,224 weights at 0.5 B plus two FP16 numbers per group of 128
    assert w4a4_weight_bytes(TINYLLAMA) == 968_884_224 * (0.5 + 4 / 128) == 514_719_744
    assert exception_bytes(QuantConfig.uniform(0.05, act_frac=0.005)) == 22 * 270_336


def test_key_covers_what_changes_the_model_and_nothing_else():
    base = QuantConfig.uniform(0.05, weight_frac=0.01, act_frac=0.02)
    for field, value in (("w_bits", 16), ("a_bits", 16), ("group_size", 64)):
        other = QuantConfig.uniform(0.05, weight_frac=0.01, act_frac=0.02)
        setattr(other, field, value)
        assert other.key() != base.key(), field
    assert QuantConfig.uniform(0.05, weight_frac=0.02, act_frac=0.01).key() != base.key()  # not symmetric
    same = QuantConfig.uniform(0.10, weight_frac=0.01, act_frac=0.02)  # budget and meta are not the model
    same.meta = {"method": "x"}
    assert same.key() == base.key()
