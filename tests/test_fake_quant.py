import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from rlmpq.quant.apply import BLOCK_LINEARS, apply_uniform_quant  # noqa: E402
from rlmpq.quant.fake_quant import quantize_act_per_token, quantize_weight_per_group  # noqa: E402
from rlmpq.quant.qlinear import QuantLinear  # noqa: E402

G = 128


def _groups(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(t.shape[0], -1, G)


def _step(w: torch.Tensor) -> torch.Tensor:
    return (_groups(w).amax(-1) - _groups(w).amin(-1)) / 15


def test_weight_at_most_16_values_per_group_and_bounded_error():
    torch.manual_seed(0)
    w = torch.randn(16, 4 * G) * torch.rand(16, 1) * 3  # rows with different scales
    dq = quantize_weight_per_group(w, 4, G)
    assert dq.shape == w.shape and dq.dtype == w.dtype
    for row in _groups(dq):
        for grp in row:
            assert grp.unique().numel() <= 16
    step = _step(w)
    err = (_groups(dq) - _groups(w)).abs().amax(-1)
    assert (err <= 0.51 * step).all()  # round-to-nearest: half a step, plus FP16 scale rounding


def test_weight_scale_is_fp16_representable():
    """memory.py counts one FP16 scale per group, so the code must not use a finer scale."""
    torch.manual_seed(6)
    dq = quantize_weight_per_group(torch.randn(16, 4 * G) * (0.5 + torch.rand(16, 1)), 4, G)
    for row in _groups(dq):
        for grp in row:
            levels = grp.unique()
            assert levels.numel() > 8  # enough levels to read the spacing off
            scale = (levels[1:] - levels[:-1]).median()
            assert abs(scale - scale.half().float()) <= 3e-4 * scale


def test_weight_preserves_fp16_dtype_and_extremes():
    torch.manual_seed(1)
    w = torch.randn(4, 2 * G).half()
    dq = quantize_weight_per_group(w, 4, G)
    assert dq.dtype == torch.float16
    # the group min and max are representable levels, up to FP16 scale/zero rounding
    assert torch.allclose(_groups(dq).amax(-1).float(), _groups(w).amax(-1).float(), atol=2e-2)
    assert torch.allclose(_groups(dq).amin(-1).float(), _groups(w).amin(-1).float(), atol=2e-2)


def test_weight_constant_and_zero_groups_are_exact():
    w = torch.zeros(2, 2 * G)
    w[0, :G] = 0.37  # constant nonzero group
    dq = quantize_weight_per_group(w, 4, G)
    assert torch.allclose(dq[0, :G], torch.full((G,), 0.37), atol=1e-3)
    assert (dq[0, G:] == 0).all() and (dq[1] == 0).all()
    assert torch.isfinite(dq).all()


def test_weight_zero_point_stays_finite_far_from_zero():
    w = torch.zeros(1, G)
    w[0] = torch.linspace(50.0, 50.01, G)  # all-positive, tiny range: the raw zero-point overflows FP16
    assert torch.isfinite(quantize_weight_per_group(w, 4, G)).all()


def test_weight_requires_group_multiple():
    with pytest.raises(ValueError):
        quantize_weight_per_group(torch.randn(4, 100), 4, G)


def test_weight_stable_under_requantization():
    torch.manual_seed(2)
    w = torch.randn(8, 2 * G)
    once = quantize_weight_per_group(w, 4, G)
    twice = quantize_weight_per_group(once, 4, G)
    step = _step(w)
    assert ((_groups(once) - _groups(twice)).abs().amax(-1) <= 0.05 * step).all()


def test_act_at_most_16_values_per_token_and_bounded_error():
    torch.manual_seed(3)
    x = torch.randn(2, 5, 64) * torch.rand(2, 5, 1) * 10
    dq = quantize_act_per_token(x, 4)
    assert dq.shape == x.shape
    scale = x.abs().amax(-1, keepdim=True) / 7
    for tok in dq.reshape(-1, 64):
        assert tok.unique().numel() <= 16
    assert ((dq - x).abs() <= 0.5 * scale + 1e-6).all()
    assert (dq / scale).round().min() >= -8 and (dq / scale).round().max() <= 7


def test_act_tokens_are_independent_and_zero_token_stays_zero():
    torch.manual_seed(4)
    x = torch.randn(3, 32)
    base = quantize_act_per_token(x, 4)
    x2 = x.clone()
    x2[1] *= 1000  # a massive-activation token must not change its neighbours
    out = quantize_act_per_token(x2, 4)
    assert torch.equal(out[0], base[0]) and torch.equal(out[2], base[2])
    z = quantize_act_per_token(torch.zeros(2, 32), 4)
    assert (z == 0).all() and torch.isfinite(z).all()
    assert quantize_act_per_token(x.half(), 4).dtype == torch.float16


def test_quantlinear_matches_manual_w4a4_and_keeps_bias():
    torch.manual_seed(5)
    lin = nn.Linear(2 * G, 24, bias=True)
    x = torch.randn(3, 7, 2 * G)
    ql = QuantLinear(lin)
    ref = F.linear(quantize_act_per_token(x, 4), quantize_weight_per_group(lin.weight, 4, G), lin.bias)
    assert torch.allclose(ql(x), ref, atol=1e-6)
    # buffers, not parameters: nothing here is trainable
    assert not list(ql.parameters())
    # the weight was quantized once at construction: later FP weight edits do not leak in
    lin.weight.data.zero_()
    assert torch.allclose(ql(x), ref, atol=1e-6)


def test_quantlinear_full_precision_sides():
    torch.manual_seed(7)
    lin = nn.Linear(2 * G, 24, bias=True)
    x = torch.randn(3, 2 * G)
    identity = QuantLinear(lin, w_bits=16, a_bits=16)
    assert torch.equal(identity(x), F.linear(x, lin.weight, lin.bias))
    w4a16 = QuantLinear(lin, w_bits=4, a_bits=16)  # activations untouched, weights quantized
    dq = quantize_weight_per_group(lin.weight, 4, G)
    assert torch.allclose(w4a16(x), F.linear(x, dq, lin.bias), atol=1e-6)
    w16a4 = QuantLinear(lin, w_bits=16, a_bits=4)  # weights untouched, activations quantized
    ref = F.linear(quantize_act_per_token(x, 4), lin.weight, lin.bias)
    assert torch.allclose(w16a4(x), ref, atol=1e-6)


def test_apply_uniform_quant_refuses_a_second_application():
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(G, G, bias=False)

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.block = Block()

    m = Tiny()
    assert apply_uniform_quant(m) == 1
    with pytest.raises(ValueError, match="already contains QuantLinear"):
        apply_uniform_quant(m)


def test_quantlinear_exception_paths_not_implemented_yet():
    lin = nn.Linear(G, 8, bias=False)
    with pytest.raises(NotImplementedError, match="A3"):
        QuantLinear(lin, weight_idx=torch.tensor([0, 1]))
    with pytest.raises(NotImplementedError, match="A4"):
        QuantLinear(lin, act_frac=0.01)
    QuantLinear(lin, weight_idx=torch.tensor([], dtype=torch.long), act_frac=0.0)  # empty = uniform


def test_apply_uniform_quant_on_real_hf_llama_structure():
    """Real transformers module names: a hand-built stand-in could drift from them."""
    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(
        vocab_size=200,
        hidden_size=2 * G,
        intermediate_size=4 * G,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    model = transformers.LlamaForCausalLM(cfg).eval()
    model.model.layers[0].mlp.extra = nn.Linear(G, G, bias=False)  # not one of the 7: must stay FP
    assert apply_uniform_quant(model) == 3 * len(BLOCK_LINEARS)
    left = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    assert left == ["model.layers.0.mlp.extra", "lm_head"]  # lm_head and non-block linears stay FP
    with torch.no_grad():
        logits = model(torch.randint(0, 200, (2, 16))).logits
    assert logits.shape == (2, 16, 200) and torch.isfinite(logits).all()


def _reference_weight(w, bits, group_size):
    """The original A2 implementation (commit 71f36af), kept to pin the committed results."""
    out_features, in_features = w.shape
    qmax = 2**bits - 1
    wg = w.float().reshape(out_features, in_features // group_size, group_size)
    wmin, wmax = wg.amin(-1, keepdim=True), wg.amax(-1, keepdim=True)
    rng = wmax - wmin
    scale = torch.where(rng > 0, rng / qmax, torch.ones_like(rng)).half().float()
    zero = (-wmin / scale).half().float()
    q = torch.clamp(torch.round(wg / scale + zero), 0, qmax)
    return ((q - zero) * scale).reshape(out_features, in_features).to(w.dtype)


def _reference_act(x, bits):
    qmax = 2 ** (bits - 1) - 1
    xf = x.float()
    scale = (xf.abs().amax(-1, keepdim=True) / qmax).clamp_min(1e-12)
    return (torch.clamp(torch.round(xf / scale), -qmax - 1, qmax) * scale).to(x.dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_quantizers_are_bit_identical_to_the_original_implementation(dtype):
    """results/final_uniform_w4a4.jsonl was produced by the original code: any rewrite must match it."""
    torch.manual_seed(8)
    w = (torch.randn(24, 3 * G) * torch.rand(24, 1) * 2).to(dtype)
    w[0, :G] = 0.37  # constant group
    w[1, :G] = 0.0  # all-zero group
    x = (torch.randn(6, 96) * torch.rand(6, 1) * 20).to(dtype)
    x[2] = 0.0  # all-zero token
    x[3, 5] = 900.0  # massive activation
    w0, x0 = w.clone(), x.clone()
    for bits in (4, 8):
        assert torch.equal(quantize_weight_per_group(w, bits, G), _reference_weight(w, bits, G))
        assert torch.equal(quantize_act_per_token(x, bits), _reference_act(x, bits))
    assert torch.equal(w, w0) and torch.equal(x, x0)  # the in-place ops never touch the caller's tensors
