import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from rlmpq.quant.apply import BLOCK_LINEARS, apply_uniform_quant  # noqa: E402
from rlmpq.quant.fake_quant import quantize_act_per_token, quantize_weight_per_group  # noqa: E402
from rlmpq.quant.qlinear import QuantLinear  # noqa: E402

G = 128


def _groups(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(t.shape[0], -1, G)


def test_weight_at_most_16_values_per_group_and_bounded_error():
    torch.manual_seed(0)
    w = torch.randn(16, 4 * G) * torch.rand(16, 1) * 3  # rows with different scales
    dq = quantize_weight_per_group(w, 4, G)
    assert dq.shape == w.shape and dq.dtype == w.dtype
    for row in _groups(dq):
        for grp in row:
            assert grp.unique().numel() <= 16
    step = (_groups(w).amax(-1) - _groups(w).amin(-1)) / 15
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


def test_weight_requires_group_multiple():
    with pytest.raises(ValueError):
        quantize_weight_per_group(torch.randn(4, 100), 4, G)


def test_weight_stable_under_requantization():
    torch.manual_seed(2)
    w = torch.randn(8, 2 * G)
    once = quantize_weight_per_group(w, 4, G)
    twice = quantize_weight_per_group(once, 4, G)
    step = (_groups(w).amax(-1) - _groups(w).amin(-1)) / 15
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
    ref = torch.nn.functional.linear(
        quantize_act_per_token(x, 4), quantize_weight_per_group(lin.weight, 4, G), lin.bias
    )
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
    assert torch.equal(identity(x), torch.nn.functional.linear(x, lin.weight, lin.bias))
    w4a16 = QuantLinear(lin, w_bits=4, a_bits=16)  # activations untouched, weights quantized
    dq = quantize_weight_per_group(lin.weight, 4, G)
    assert torch.allclose(w4a16(x), torch.nn.functional.linear(x, dq, lin.bias), atol=1e-6)
    w16a4 = QuantLinear(lin, w_bits=16, a_bits=4)  # weights untouched, activations quantized
    ref = torch.nn.functional.linear(quantize_act_per_token(x, 4), lin.weight, lin.bias)
    assert torch.allclose(w16a4(x), ref, atol=1e-6)
    assert not torch.equal(w4a16(x), w16a4(x))


def test_quantlinear_exception_paths_not_implemented_yet():
    lin = nn.Linear(G, 8, bias=False)
    with pytest.raises(NotImplementedError, match="A3"):
        QuantLinear(lin, weight_idx=torch.tensor([0, 1]))
    with pytest.raises(NotImplementedError, match="A4"):
        QuantLinear(lin, act_frac=0.01)
    QuantLinear(lin, weight_idx=torch.tensor([], dtype=torch.long), act_frac=0.0)  # empty = uniform


def test_apply_uniform_quant_replaces_only_block_linears():
    class Attn(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj, self.k_proj = nn.Linear(G, G, bias=False), nn.Linear(G, G, bias=False)
            self.v_proj, self.o_proj = nn.Linear(G, G, bias=False), nn.Linear(G, G, bias=False)
            self.rotary = nn.Identity()

    class Mlp(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj, self.up_proj = nn.Linear(G, G, bias=False), nn.Linear(G, G, bias=False)
            self.down_proj = nn.Linear(G, G, bias=False)
            self.extra = nn.Linear(G, G, bias=False)  # not one of the 7: must stay FP

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn, self.mlp = Attn(), Mlp()

    class Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Layer(), Layer()])

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Inner()
            self.lm_head = nn.Linear(G, 10, bias=False)

    m = Model()
    assert apply_uniform_quant(m) == 2 * len(BLOCK_LINEARS) == 14
    for layer in m.model.layers:
        for name in BLOCK_LINEARS:
            parent = layer.self_attn if hasattr(layer.self_attn, name) else layer.mlp
            assert isinstance(getattr(parent, name), QuantLinear)
        assert isinstance(layer.mlp.extra, nn.Linear)
    assert isinstance(m.lm_head, nn.Linear)  # lm_head stays FP16


def test_apply_uniform_quant_on_real_hf_llama_structure():
    """Guards against the hand-built stand-in above drifting from transformers' module names."""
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
    assert apply_uniform_quant(model) == 3 * len(BLOCK_LINEARS)
    assert [n for n, m in model.named_modules() if isinstance(m, nn.Linear)] == ["lm_head"]
    with torch.no_grad():
        logits = model(torch.randint(0, 200, (2, 16))).logits
    assert logits.shape == (2, 16, 200) and torch.isfinite(logits).all()
