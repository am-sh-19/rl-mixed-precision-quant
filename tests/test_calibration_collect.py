import numpy as np
import pytest

from rlmpq.calib.salience import ids_sha256

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from rlmpq.calib.salience import (  # noqa: E402
    INDEX_PATH,
    OUTLIERS_PATH,
    SALIENCE_PATH,
    SCORES_PATH,
    collect,
    load_channel_scores,
    save_calibration,
)
from rlmpq.evaluator import SalienceStats  # noqa: E402
from rlmpq.quant.apply import BLOCK_LINEARS, apply_uniform_quant  # noqa: E402
from rlmpq.quant.channels import table_scores  # noqa: E402
from rlmpq.quant.qlinear import QuantLinear  # noqa: E402


def _tiny_llama(layers=3):
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(
        vocab_size=200,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    return transformers.LlamaForCausalLM(cfg).eval()


def test_collect_matches_an_independent_hook_and_leaves_the_model_alone():
    model = _tiny_llama()
    ids = np.random.default_rng(0).integers(0, 200, size=(6, 32)).astype(np.int32)
    before = {k: v.clone() for k, v in model.state_dict().items()}

    # independent reference: our own hook on one linear, plain mean over all tokens
    target = model.model.layers[1].mlp.down_proj
    seen = []
    handle = target.register_forward_pre_hook(lambda m, inp: seen.append(inp[0].detach().float().abs()))
    result = collect(model, ids, batch_size=4)  # batches of 4 and 2: partial last batch
    handle.remove()
    ref_mean = torch.cat([x.reshape(-1, x.shape[-1]) for x in seen]).mean(0)

    key = "model.layers.1.mlp.down_proj"
    assert len(result.channel_scores) == 3 * len(BLOCK_LINEARS)
    assert np.allclose(result.act_mean_abs[key], ref_mean.numpy(), rtol=1e-5)
    wnorm = target.weight.detach().float().norm(dim=0)
    assert np.allclose(result.channel_scores[key], (ref_mean * wnorm).numpy(), rtol=1e-5)
    assert result.channel_scores[key].shape == (512,)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())  # weights untouched
    assert not any(m._forward_pre_hooks for m in model.modules())  # collect's hooks are removed
    assert all(o["token_max_over_mean"] >= 1.0 for o in result.outliers.values())  # max >= mean
    s = result.stats
    assert len(s.weight) == len(s.act) == 3
    assert np.mean(s.weight) == pytest.approx(1.0) and np.mean(s.act) == pytest.approx(1.0)


def test_calibration_files_round_trip(tmp_path):
    model = _tiny_llama(layers=2)
    ids = np.random.default_rng(1).integers(0, 200, size=(4, 16)).astype(np.int32)
    result = collect(model, ids)
    save_calibration(result, {"ids_sha256": ids_sha256(ids), "index": []}, root=str(tmp_path))
    for rel in (INDEX_PATH, SCORES_PATH, OUTLIERS_PATH, SALIENCE_PATH):
        assert (tmp_path / rel).exists()
    loaded = load_channel_scores(str(tmp_path / SCORES_PATH))
    assert loaded.keys() == result.channel_scores.keys()
    assert all(np.array_equal(loaded[k], result.channel_scores[k]) for k in loaded)
    stats = SalienceStats.load(tmp_path / SALIENCE_PATH)
    assert stats.weight == pytest.approx(result.stats.weight) and stats.source == "c4_4x16"


def test_table_scores_choose_the_planned_channels_by_layer_key():
    model = _tiny_llama(layers=2)
    table = {}
    for name, module in model.named_modules():
        if name.rsplit(".", 1)[-1] in BLOCK_LINEARS and isinstance(module, nn.Linear):
            s = np.zeros(module.in_features, dtype=np.float32)
            s[[3, 5]] = 10.0  # the same two channels everywhere...
            if name == "model.layers.1.mlp.up_proj":
                s[[0, 1]] = 99.0  # ...except one linear, found only by its key
            table[name] = s
    assert apply_uniform_quant(model, weight_frac=2 / 256, scores_fn=table_scores(table)) == 14
    quant = {n: m for n, m in model.named_modules() if isinstance(m, QuantLinear)}
    assert quant["model.layers.0.self_attn.q_proj"].weight_idx.tolist() == [3, 5]
    assert quant["model.layers.1.mlp.up_proj"].weight_idx.tolist() == [0, 1]
