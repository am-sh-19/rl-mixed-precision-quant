import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from rlmpq.config import ACT_FRAC_GRID, TINYLLAMA, LayerAlloc  # noqa: E402
from rlmpq.memory import REF_TOKENS, layer_exception_bytes  # noqa: E402
from rlmpq.quant.apply import apply_uniform_quant  # noqa: E402
from rlmpq.quant.fake_quant import outlier_index, quantize_act_per_token, split_outliers  # noqa: E402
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
    for frac in ACT_FRAC_GRID:
        for m in layers:
            m.set_activation_path(frac)
        total = sum(m.activation_exception_bytes(REF_TOKENS) for m in layers)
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


def test_scale_only_control_clips_the_outliers_it_leaves_out_of_the_scale():
    x = _heavy_tokens(tokens=16, width=256, n_big=3)
    k = 3
    out = quantize_act_per_token(x, 4, k, mode="scale_only")
    idx = outlier_index(x, k)
    kept = torch.zeros_like(x, dtype=torch.bool).scatter(-1, idx, True)
    scale = x.masked_fill(kept, 0.0).abs().amax(-1, keepdim=True) / 7
    assert torch.equal(out[~kept], quantize_act_per_token(x.masked_fill(kept, 0.0), 4)[~kept])  # same inliers
    assert (out.abs() <= 8 * scale + 1e-5).all()  # clipped to the 4-bit range (-8..7), not exact
    assert not torch.equal(out[kept], x[kept])
    assert torch.equal(quantize_act_per_token(x, 4, 0, mode="scale_only"), _reference_plain(x))


def test_exact_only_control_keeps_the_outliers_but_not_the_scale_benefit():
    x = _heavy_tokens(tokens=16, width=256, n_big=3)
    k = 3
    out = quantize_act_per_token(x, 4, k, mode="exact_only")
    idx = outlier_index(x, k)
    kept = torch.zeros_like(x, dtype=torch.bool).scatter(-1, idx, True)
    assert torch.equal(out[kept], x[kept])
    assert torch.equal(out[~kept], _reference_plain(x)[~kept])  # scale set by the outliers, as in plain W4A4
    method = quantize_act_per_token(x, 4, k)
    err = lambda y: float((y - x).pow(2).mean())  # noqa: E731
    assert err(method) < err(out) < err(_reference_plain(x))  # each effect alone helps less than both
    with pytest.raises(ValueError, match="unknown mode"):
        quantize_act_per_token(x, 4, k, mode="both")


def test_static_channels_are_the_same_for_every_token_and_exact():
    x = _heavy_tokens(tokens=12, width=64)
    ch = torch.tensor([3, 17, 40])
    idx = outlier_index(x, 3, "static", channels=ch)
    assert idx.shape == (12, 3) and (idx == ch).all()
    out = quantize_act_per_token(x, 4, 3, "static", channels=ch)
    assert torch.equal(out[:, ch], x[:, ch])
    with pytest.raises(ValueError, match="exactly 3 channels"):
        outlier_index(x, 3, "static", channels=ch[:2])
    ql = QuantLinear(nn.Linear(128, 8, bias=False).half())
    with pytest.raises(ValueError, match="exactly"):
        ql.set_activation_path(3 / 128, "static")  # no channels given
    ql.set_activation_path(3 / 128, "static", channels=ch)
    # values for every token, the indices once per linear: no per-token index bytes
    assert ql.activation_exception_bytes(REF_TOKENS) == 3 * REF_TOKENS * 2 + 3 * 4


def test_random_streams_differ_per_linear_when_the_seed_is_mixed_with_the_index():
    """The sweep seeds linear i with seed * SEED_STRIDE + i: same-width linears must not draw one pattern."""
    x = _heavy_tokens(tokens=32, width=256)
    picks = []
    for i in range(3):
        ql = QuantLinear(nn.Linear(256, 8, bias=False))
        ql.set_activation_path(0.05, "random", seed=100003 * 0 + i)
        gen = torch.Generator().manual_seed(ql.act_seed)
        picks.append(split_outliers(x, ql.act_k, "random", gen)[1])
    assert not torch.equal(picks[0], picks[1]) and not torch.equal(picks[1], picks[2])


def _script():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "scripts" / "run_act_path.py"
    spec = importlib.util.spec_from_file_location("run_act_path", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_resume_key_separates_calibration_draws():
    mod = _script()

    def row(calib):
        meta = {"setting": "w4a4_awq", "act_frac": 0.01, "seed": None, "calibration_ids_sha256": calib}
        return {"method": "act_path_topk", "split": "val", "config": {"meta": meta}}

    assert mod.row_key(row("aaa")) != mod.row_key(row("bbb"))
    assert mod.row_key(row("aaa")) == ("act_path_topk", "w4a4_awq", 0.01, None, "val", "aaa")
    assert set(mod.SELECTS) >= mod.CONTROLS | {"topk", "random_layer", "random"}


@pytest.mark.parametrize("act_frac", [0.0, 0.02])
def test_a_window_scores_the_same_alone_and_inside_a_batch(act_frac):
    """Nothing in the quantized forward looks across the batch: scales and top-k are per token. In float32
    on the CPU a token's output is bit-identical whether its window is alone or one of eight, so a
    perplexity that moves with the batch size comes from the numerics underneath, not from this code."""
    torch.manual_seed(7)
    ql = QuantLinear(nn.Linear(256, 48, bias=True), weight_idx=torch.tensor([3, 70, 200]), act_frac=act_frac)
    x = _heavy_tokens(tokens=8 * 16, width=256).reshape(8, 16, 256)
    together = quantize_act_per_token(x, 4, ql.act_k)
    for i in range(8):
        assert torch.equal(quantize_act_per_token(x[i : i + 1], 4, ql.act_k), together[i : i + 1])
    out = ql(x)
    for i in range(8):
        assert torch.allclose(ql(x[i : i + 1]), out[i : i + 1], rtol=0, atol=1e-5)  # matmul blocking only
