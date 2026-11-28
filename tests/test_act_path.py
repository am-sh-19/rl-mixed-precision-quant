import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from rlmpq.config import ACT_FRAC_GRID, TINYLLAMA, LayerAlloc  # noqa: E402
from rlmpq.memory import REF_TOKENS, layer_exception_bytes  # noqa: E402
from rlmpq.quant.apply import apply_uniform_quant  # noqa: E402
from rlmpq.quant.fake_quant import quantize_act_per_token, split_outliers  # noqa: E402
from rlmpq.quant.qlinear import QuantLinear  # noqa: E402


def _reference_plain(x, bits=4):
    """The A2 per-token quantizer, written out: k = 0 must reproduce it exactly."""
    qmax = 2 ** (bits - 1) - 1
    xf = x.float()
    scale = (xf.abs().amax(-1, keepdim=True) / qmax).clamp_min(1e-12)
    return (torch.clamp(torch.round(xf / scale), -qmax - 1, qmax) * scale).to(x.dtype)


def _heavy_tokens(tokens=64, width=256, n_big=3, seed=0):
    """Gaussian tokens with a few massive channels at token-dependent places, like real outliers."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(tokens, width, generator=g)
    for t in range(tokens):
        x[t, torch.randperm(width, generator=g)[:n_big]] *= 80
    return x


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_zero_outliers_is_bit_identical_to_the_plain_quantizer(dtype):
    x = _heavy_tokens().to(dtype)
    assert torch.equal(quantize_act_per_token(x, 4, k=0), _reference_plain(x))
    assert torch.equal(quantize_act_per_token(x, 4), _reference_plain(x))


def test_topk_keeps_exactly_the_largest_channels_exactly():
    torch.manual_seed(1)
    x = torch.randn(2, 5, 64) * 3
    k = 4
    values, idx = split_outliers(x, k)
    assert values.shape == idx.shape == (2, 5, k) and idx.dtype == torch.int32
    expected = x.abs().sort(-1, descending=True).indices[..., :k]  # independent: full sort
    assert torch.equal(idx.long().sort(-1).values, expected.sort(-1).values)
    assert torch.equal(values, x.gather(-1, idx.long()))
    out = quantize_act_per_token(x, 4, k)
    kept = torch.zeros_like(x, dtype=torch.bool).scatter(-1, idx.long(), True)
    assert torch.equal(out[kept], x[kept])  # exact at the kept channels
    assert kept.sum(-1).eq(k).all()  # exactly k per token


def test_inliers_are_4bit_with_a_scale_that_ignores_the_outliers():
    x = _heavy_tokens(tokens=16)
    k = 3  # the three massive channels per token
    out = quantize_act_per_token(x, 4, k)
    _, idx = split_outliers(x, k)
    kept = torch.zeros_like(x, dtype=torch.bool).scatter(-1, idx.long(), True)
    inlier = x.masked_fill(kept, 0.0)
    scale = inlier.abs().amax(-1, keepdim=True) / 7
    assert ((out - x).abs().masked_fill(kept, 0.0) <= 0.5 * scale + 1e-6).all()
    for t in range(x.shape[0]):
        assert out[t][~kept[t]].unique().numel() <= 16
    assert scale.max() < 8  # the inlier scale is set by Gaussian tokens, not by the x80 outliers


def test_two_term_form_equals_the_merged_matmul():
    torch.manual_seed(2)
    x, w = _heavy_tokens(tokens=8, width=128), torch.randn(24, 128)
    k = 5
    values, idx = split_outliers(x, k)
    index = idx.long()
    x_in = x.scatter(-1, index, 0)
    inlier_q = quantize_act_per_token(x_in, 4)  # k = 0 on the zeroed tensor
    outlier_part = torch.zeros_like(x).scatter(-1, index, values)
    two_term = F.linear(inlier_q, w) + F.linear(outlier_part, w)
    assert torch.allclose(F.linear(quantize_act_per_token(x, 4, k), w), two_term, atol=1e-4)


def test_error_falls_with_k_and_magnitude_selection_beats_random():
    x = _heavy_tokens(tokens=128, width=512, n_big=6)

    def err(k, select="topk", seed=0):
        g = torch.Generator().manual_seed(seed)
        return float((quantize_act_per_token(x, 4, k, select, g) - x).pow(2).mean())

    errs = [err(k) for k in (0, 2, 6, 12)]
    assert errs == sorted(errs, reverse=True) and errs[-1] < 0.1 * errs[0]
    for k in (2, 6, 12):
        assert err(k) < err(k, "random")  # choosing by magnitude is what makes it work


def test_all_channels_kept_returns_the_input_and_k_is_clipped():
    x = _heavy_tokens(tokens=4, width=32)
    assert torch.equal(quantize_act_per_token(x, 4, k=32), x)
    assert torch.equal(quantize_act_per_token(x, 4, k=999), x)


def test_random_control_is_seeded_and_picks_distinct_channels():
    x = _heavy_tokens(tokens=8, width=64)
    gen = lambda s: torch.Generator().manual_seed(s)  # noqa: E731
    a, ia = split_outliers(x, 5, "random", gen(3))
    b, ib = split_outliers(x, 5, "random", gen(3))
    _, ic = split_outliers(x, 5, "random", gen(4))
    assert torch.equal(ia, ib) and not torch.equal(ia, ic)
    assert all(len(set(row.tolist())) == 5 for row in ia)
    with pytest.raises(ValueError, match="unknown outlier selection"):
        split_outliers(x, 5, "median")


def test_quantlinear_forward_matches_the_functional_form_and_is_reproducible():
    torch.manual_seed(3)
    lin = nn.Linear(256, 24, bias=True)
    x = _heavy_tokens(tokens=6, width=256).reshape(2, 3, 256)
    ql = QuantLinear(lin)
    ql.set_activation_path(0.03)
    k = round(0.03 * 256)
    ref = F.linear(quantize_act_per_token(x, 4, k), ql.weight, ql.bias)
    assert ql.act_k == k and torch.equal(ql(x), ref) and torch.equal(ql(x), ql(x))
    ql.set_activation_path(0.03, "random", seed=7)
    first = ql(x)
    ql.set_activation_path(0.03, "random", seed=7)  # reset: same picks again
    assert torch.equal(first, ql(x))
    ql.set_activation_path(0.0)
    assert torch.equal(ql(x), F.linear(_reference_plain(x), ql.weight, ql.bias))  # back to plain W4A4


def test_activation_bytes_match_memory_accounting_for_every_linear_shape():
    """memory.py charges k * REF_TOKENS * (FP16 + int32) per linear: check it against the stored tensors."""
    torch.manual_seed(4)
    layers = [
        QuantLinear(nn.Linear(s.in_features, s.out_features, bias=False).half()) for s in TINYLLAMA.linears
    ]
    probes = [torch.randn(1, REF_TOKENS, m.in_features).half() for m in layers]
    for frac in ACT_FRAC_GRID:
        for m in layers:
            m.set_activation_path(frac)
        total = sum(m.activation_exception_bytes(p) for m, p in zip(layers, probes, strict=True))
        expected = layer_exception_bytes(TINYLLAMA, LayerAlloc(weight_frac=0.0, act_frac=frac))
        assert total == pytest.approx(expected, rel=0.01), (frac, total, expected)


def test_apply_uniform_quant_with_act_frac_on_a_real_hf_llama(tiny_llama):
    model = tiny_llama(layers=2)
    assert apply_uniform_quant(model, act_frac=0.05) == 2 * 7
    mods = [m for m in model.modules() if isinstance(m, QuantLinear)]
    assert all(m.act_k == round(0.05 * m.in_features) for m in mods)
    with torch.no_grad():
        logits = model(torch.randint(0, 200, (2, 16))).logits
    assert torch.isfinite(logits).all()


def test_random_control_depends_only_on_its_seed_when_reset_before_each_split():
    """A sweep resumed after one split must reproduce the uninterrupted run (the sweep resets per split)."""
    torch.manual_seed(5)
    lin = nn.Linear(256, 16, bias=False)
    split_a = _heavy_tokens(tokens=8, width=256, seed=1).reshape(2, 4, 256)
    split_b = _heavy_tokens(tokens=8, width=256, seed=2).reshape(2, 4, 256)

    def evaluate(ql, x):
        ql.set_activation_path(0.05, "random", seed=0)  # what run_act_path.py does before every split
        return ql(x)

    full = QuantLinear(lin)
    evaluate(full, split_a)
    after_full = evaluate(full, split_b)
    resumed = QuantLinear(lin)
    assert torch.equal(after_full, evaluate(resumed, split_b))  # split A was skipped, B is unchanged
    # without the reset the stream just continues, which is why the script must not rely on it
    no_reset = QuantLinear(lin)
    no_reset.set_activation_path(0.05, "random", seed=0)
    no_reset(split_a)
    assert not torch.equal(no_reset(split_b), after_full)


def test_invalid_outlier_selection_fails_at_configuration_time():
    ql = QuantLinear(nn.Linear(256, 8, bias=False))
    with pytest.raises(ValueError, match="unknown outlier selection"):
        ql.set_activation_path(0.01, "median")
