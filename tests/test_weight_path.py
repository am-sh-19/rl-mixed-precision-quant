import copy

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from rlmpq.config import TINYLLAMA, WEIGHT_FRAC_GRID, LayerAlloc  # noqa: E402
from rlmpq.memory import layer_exception_bytes  # noqa: E402
from rlmpq.quant.apply import apply_uniform_quant, copy_sharing_block_linears  # noqa: E402
from rlmpq.quant.channels import (  # noqa: E402
    random_scores,
    select_channels,
    weight_norm_scores,
)
from rlmpq.quant.fake_quant import quantize_act_per_token, quantize_weight_per_group  # noqa: E402
from rlmpq.quant.qlinear import QuantLinear  # noqa: E402

G = 128


def _outlier_weight(out=32, inn=4 * G, seed=0, n_out=6):
    """Gaussian weights with a few input channels scaled up, like salient/outlier channels."""
    torch.manual_seed(seed)
    w = torch.randn(out, inn)
    idx = torch.randperm(inn)[:n_out]
    w[:, idx] *= 25
    return w, idx.sort().values


def test_select_channels_count_order_and_ties():
    scores = torch.arange(2048, dtype=torch.float32)
    for frac in WEIGHT_FRAC_GRID:
        idx = select_channels(scores, frac)
        assert len(idx) == round(frac * 2048)
        assert idx.tolist() == sorted(idx.tolist()) and len(set(idx.tolist())) == len(idx)
        if len(idx):
            assert idx.min() >= 2048 - len(idx)  # the highest-scoring channels
    tied = select_channels(torch.ones(10), 0.3)
    assert tied.tolist() == [0, 1, 2]  # ties go to the lower index
    assert len(select_channels(scores, 0.0)) == 0


def test_random_scores_are_seeded():
    w = torch.randn(4, 64)
    assert torch.equal(random_scores(w, 1), random_scores(w, 1))
    assert not torch.equal(random_scores(w, 1), random_scores(w, 2))


def test_no_protected_channels_is_bit_identical_to_uniform_w4():
    w, _ = _outlier_weight()
    base = quantize_weight_per_group(w, 4, G)
    assert torch.equal(quantize_weight_per_group(w, 4, G, protect=None), base)
    assert torch.equal(quantize_weight_per_group(w, 4, G, protect=torch.tensor([], dtype=torch.long)), base)


def test_protected_columns_exact_and_rest_still_4bit():
    w, idx = _outlier_weight()
    dq = quantize_weight_per_group(w, 4, G, protect=idx)
    assert torch.equal(dq[:, idx], w[:, idx])
    keep = torch.ones(w.shape[1], dtype=torch.bool)
    keep[idx] = False
    grouped = dq.reshape(w.shape[0], -1, G)
    keepg = keep.reshape(1, -1, G).expand_as(grouped)
    for row in range(w.shape[0]):
        for g in range(grouped.shape[1]):
            vals = grouped[row, g][keepg[row, g]]
            assert vals.unique().numel() <= 16
    assert torch.isfinite(dq).all()


def test_excluding_outliers_from_group_stats_beats_override_only():
    w, idx = _outlier_weight(seed=1)
    keep = torch.ones(w.shape[1], dtype=torch.bool)
    keep[idx] = False
    exclude = quantize_weight_per_group(w, 4, G, protect=idx)
    override_only = quantize_weight_per_group(w, 4, G)  # stats still include the outliers
    override_only[:, idx] = w[:, idx]
    err_ex = (exclude - w)[:, keep].pow(2).mean()
    err_ov = (override_only - w)[:, keep].pow(2).mean()
    assert err_ex < 0.5 * err_ov  # outliers no longer stretch the scale of the other channels


def test_output_error_falls_as_fraction_rises_and_salient_beats_random():
    torch.manual_seed(2)
    out, inn = 64, 16 * G
    w = torch.randn(out, inn) * torch.exp(torch.randn(1, inn))  # heavy-tailed channel scales
    x = torch.randn(256, inn)
    ref = x @ w.T

    def err(scores, frac):
        dq = quantize_weight_per_group(w, 4, G, protect=select_channels(scores, frac))
        return float((x @ dq.T - ref).pow(2).mean())

    fracs = [0.0, 0.005, 0.01, 0.02, 0.04]
    salient = [err(weight_norm_scores(w), f) for f in fracs]
    assert salient == sorted(salient, reverse=True) and salient[-1] < salient[0]
    for f in fracs[1:]:
        assert err(weight_norm_scores(w), f) < err(random_scores(w, 0), f)


def test_group_with_every_channel_protected_stays_finite_and_exact():
    w, _ = _outlier_weight()
    idx = torch.arange(G)  # the whole first group
    dq = quantize_weight_per_group(w, 4, G, protect=idx)
    assert torch.isfinite(dq).all() and torch.equal(dq[:, :G], w[:, :G])


def test_quantlinear_weight_path_matches_functional_and_keeps_activation_quant():
    torch.manual_seed(3)
    lin = nn.Linear(2 * G, 24, bias=True)
    idx = select_channels(weight_norm_scores(lin.weight), 0.05)
    ql = QuantLinear(lin, idx)
    x = torch.randn(5, 2 * G)
    ref = torch.nn.functional.linear(
        quantize_act_per_token(x, 4), quantize_weight_per_group(lin.weight, 4, G, protect=idx), lin.bias
    )
    assert torch.allclose(ql(x), ref, atol=1e-6)
    assert torch.equal(ql.weight[:, idx], lin.weight[:, idx])
    assert (
        ql.weight_sidecar.dtype == torch.float16 and ql.weight_idx.dtype == torch.int32
    )  # FP16 + int32 index


def test_exception_bytes_match_memory_accounting_for_every_linear_shape():
    """AGENTS.md: memory.exception_bytes matches the bytes QuantLinear actually allocates (within 1%)."""
    torch.manual_seed(4)
    for frac in WEIGHT_FRAC_GRID:
        total = 0
        for shape in TINYLLAMA.linears:
            lin = nn.Linear(shape.in_features, shape.out_features, bias=False).half()
            idx = select_channels(torch.rand(shape.in_features), frac)
            total += QuantLinear(lin, idx).exception_bytes()
        expected = layer_exception_bytes(TINYLLAMA, LayerAlloc(weight_frac=frac, act_frac=0.0))
        assert total == pytest.approx(expected, rel=0.01), (frac, total, expected)


def test_apply_uniform_quant_with_weight_frac_on_real_hf_llama(tiny_llama):
    model = tiny_llama(layers=2)
    assert apply_uniform_quant(model, weight_frac=0.05) == 2 * 7
    for module in model.modules():
        if isinstance(module, QuantLinear):
            assert len(module.weight_idx) == round(0.05 * module.weight.shape[1])
    with torch.no_grad():
        logits = model(torch.randint(0, 200, (2, 16))).logits
    assert torch.isfinite(logits).all()


def test_copy_sharing_block_linears_leaves_the_original_untouched(tiny_llama):
    base = tiny_llama(layers=2)
    x = torch.randint(0, 200, (2, 16))
    with torch.no_grad():
        ref = base(x).logits.clone()
    before = {k: v.clone() for k, v in base.state_dict().items()}
    shared, deep = copy_sharing_block_linears(base), copy.deepcopy(base)
    q = base.model.layers[0].self_attn.q_proj
    assert shared.model.layers[0].self_attn.q_proj is q  # block linears shared
    assert (
        shared.model.embed_tokens.weight.data_ptr() != base.model.embed_tokens.weight.data_ptr()
    )  # rest copied
    apply_uniform_quant(shared, weight_frac=0.05)
    apply_uniform_quant(deep, weight_frac=0.05)
    assert isinstance(base.model.layers[0].self_attn.q_proj, nn.Linear)  # original still plain FP16
    assert all(torch.equal(before[k], v) for k, v in base.state_dict().items())
    with torch.no_grad():
        assert torch.equal(shared(x).logits, deep(x).logits)  # identical to the full deepcopy path
        assert torch.equal(base(x).logits, ref)


def test_random_layer_scores_are_independent_per_linear_but_reproducible():
    from rlmpq.quant.channels import random_layer_scores

    w = torch.zeros(4, 2048)
    k1, k2 = "model.layers.0.self_attn.q_proj", "model.layers.3.mlp.gate_proj"
    a, b = (
        select_channels(random_layer_scores(w, 0, k1), 0.01),
        select_channels(random_layer_scores(w, 0, k2), 0.01),
    )
    assert not torch.equal(a, b)  # different linears of the same width protect different channels
    assert torch.equal(
        a, select_channels(random_layer_scores(w, 0, k1), 0.01)
    )  # same seed and key: same pick
    assert not torch.equal(a, select_channels(random_layer_scores(w, 1, k1), 0.01))  # different seed differs
    # the legacy control is shared across linears (kept only to reproduce committed rows)
    assert torch.equal(select_channels(random_scores(w, 0), 0.01), select_channels(random_scores(w, 0), 0.01))


def test_table_scores_reject_a_wrong_length_and_w16_rejects_protection():
    from rlmpq.quant.channels import table_scores

    w = torch.zeros(8, 256)
    with pytest.raises(ValueError, match="scores for 256 input channels"):
        table_scores({"k": np.arange(300, dtype=np.float32)})(w, "k")
    lin = nn.Linear(256, 8, bias=False)
    with pytest.raises(ValueError, match="need quantized weights"):
        QuantLinear(lin, torch.tensor([1, 2, 3]), w_bits=16)
    QuantLinear(lin, None, w_bits=16)  # unquantized without protection stays allowed


def test_weight_is_reconstructible_from_int4_codes_scales_and_sidecar():
    """A deployed layer stores int4 codes, per-group FP16 scale/zero and the FP16 sidecar by index.

    Rebuild the dense weight from exactly those pieces, with the protected columns' int4 codes zeroed
    (they are don't-care), and require bit equality with the weight QuantLinear's forward uses."""
    torch.manual_seed(5)
    out, inn = 24, 4 * G
    lin = nn.Linear(inn, out, bias=False).half()
    lin.weight.data[:, [7, 300]] *= 30  # outlier channels worth protecting
    idx = torch.tensor([7, 300])
    ql = QuantLinear(lin, idx)

    w = lin.weight.detach().float().reshape(out, inn // G, G)
    keep = torch.ones(inn, dtype=torch.bool)
    keep[idx] = False
    kg = keep.reshape(1, -1, G)
    wmin = torch.where(kg, w, torch.full_like(w, float("inf"))).amin(-1, keepdim=True)
    wmax = torch.where(kg, w, torch.full_like(w, float("-inf"))).amax(-1, keepdim=True)
    rng = wmax - wmin
    scale = torch.where(rng > 0, rng / 15, torch.ones_like(rng)).half()  # stored as FP16
    zero = (-wmin / scale.float()).half()  # stored as FP16
    codes = torch.clamp(torch.round(w / scale.float() + zero.float()), 0, 15).to(torch.uint8)
    codes = codes.reshape(out, inn)
    codes[:, idx] = 0  # protected columns carry no information in the int4 tensor
    assert codes.max() <= 15 and codes.dtype == torch.uint8

    rebuilt = ((codes.reshape(out, -1, G).float() - zero.float()) * scale.float()).reshape(out, inn).half()
    rebuilt[:, ql.weight_idx.long()] = ql.weight_sidecar  # scatter the FP16 sidecar back by index
    assert torch.equal(rebuilt, ql.weight)


def test_load_channel_scores_kinds(tmp_path):
    import numpy as np

    from rlmpq.calib.salience import SCORES_PATH, load_channel_scores

    (tmp_path / "results").mkdir()
    np.savez_compressed(
        tmp_path / SCORES_PATH,
        **{"score:a.b": np.array([1.0, 2.0]), "actmean:a.b": np.array([3.0, 4.0])},
    )
    path = str(tmp_path / SCORES_PATH)
    assert load_channel_scores(path)["a.b"].tolist() == [1.0, 2.0]
    assert load_channel_scores(path, "actmean")["a.b"].tolist() == [3.0, 4.0]


def test_forward_equals_the_4bit_path_plus_the_fp16_sidecar_path():
    """Proposal: protected channels are stored and multiplied in FP16. The forward uses one dense tensor,
    so check it against the two-path form built only from what is stored: the 4-bit tensor (protected
    columns carry nothing) and the FP16 sidecar gathered by its index."""
    torch.manual_seed(6)
    lin = nn.Linear(4 * G, 48, bias=True).half()
    lin.weight.data[:, [9, 300]] *= 20  # outlier channels worth protecting
    idx = torch.tensor([9, 300, 301])
    ql = QuantLinear(lin, idx, act_frac=0.02)
    x = (torch.randn(4, 6, 4 * G) * 3).half()
    x[0, 0, 17] = 400.0  # an activation outlier, so the A4 path is active too
    xq = quantize_act_per_token(x, 4, ql.act_k).float()
    main = ql.weight.float().clone()
    main[:, idx] = 0.0
    side = xq[..., ql.weight_idx.long()] @ ql.weight_sidecar.float().T
    two_path = xq @ main.T + side + ql.bias.float()
    merged = torch.nn.functional.linear(xq, ql.weight.float(), ql.bias.float())
    assert torch.allclose(two_path, merged, rtol=1e-5, atol=1e-3)  # fp32: only the summation order differs
    assert torch.allclose(ql(x).float(), two_path, rtol=2e-2, atol=0.5)  # the fp16 forward, to half precision
    assert torch.equal(
        ql.weight_sidecar, lin.weight.detach()[:, idx]
    )  # the sidecar is the original FP16 columns
    wrong = xq[..., (ql.weight_idx.long() + 1)] @ ql.weight_sidecar.float().T  # sidecar on the wrong channels
    assert not torch.allclose(xq @ main.T + wrong + ql.bias.float(), merged, rtol=1e-5, atol=1e-3)
