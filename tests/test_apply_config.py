import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from torch import nn  # noqa: E402

from rlmpq.config import LayerAlloc, LinearShape, ModelSpec, QuantConfig  # noqa: E402
from rlmpq.eval import torch_evaluator as te  # noqa: E402
from rlmpq.eval.perplexity import PplResult  # noqa: E402
from rlmpq.memory import exception_bytes  # noqa: E402
from rlmpq.quant.apply import apply_config, apply_uniform_quant  # noqa: E402
from rlmpq.quant.channels import select_channels  # noqa: E402
from rlmpq.quant.qlinear import QuantLinear  # noqa: E402

# the shapes of conftest.tiny_llama (hidden 256, MLP 512, 2 KV heads of 64 dims), with 3 blocks
TINY = ModelSpec(
    "tiny",
    3,
    (
        LinearShape("q_proj", 256, 256),
        LinearShape("k_proj", 256, 128),
        LinearShape("v_proj", 256, 128),
        LinearShape("o_proj", 256, 256),
        LinearShape("gate_proj", 256, 512),
        LinearShape("up_proj", 256, 512),
        LinearShape("down_proj", 512, 256),
    ),
)
X = torch.randint(0, 200, (2, 16))


def _logits(model):
    with torch.no_grad():
        return model(X).logits


def _modules_by_layer(model):
    out = {}
    for name, m in model.named_modules():
        if isinstance(m, QuantLinear):
            out.setdefault(int(name.split(".")[2]), []).append(m)
    return out


def test_uniform_config_equals_apply_uniform_quant_bit_for_bit(tiny_llama):
    base = tiny_llama(layers=3)
    ref = tiny_llama(layers=3)
    apply_uniform_quant(ref, weight_frac=0.02, act_frac=0.04)
    cfg = QuantConfig.uniform(0.05, weight_frac=0.02, act_frac=0.04, model=TINY)
    assert torch.equal(_logits(apply_config(base, cfg)), _logits(ref))


def test_zero_fractions_reproduce_uniform_w4a4(tiny_llama):
    base, ref = tiny_llama(layers=3), tiny_llama(layers=3)
    apply_uniform_quant(ref)
    assert torch.equal(_logits(apply_config(base, QuantConfig.uniform(0.0, model=TINY))), _logits(ref))


def test_each_block_gets_its_own_allocation(tiny_llama):
    allocs = [LayerAlloc(0.0, 0.0), LayerAlloc(0.04, 0.0), LayerAlloc(0.0, 0.02)]
    model = apply_config(tiny_llama(layers=3), QuantConfig(0.05, allocs, TINY))
    for layer, alloc in enumerate(allocs):
        for m in _modules_by_layer(model)[layer]:
            assert len(m.weight_idx) == round(alloc.weight_frac * m.in_features)
            assert m.act_k == round(alloc.act_frac * m.in_features)
    assert any(len(m.weight_idx) for m in _modules_by_layer(model)[1])  # not vacuous


def test_apply_config_does_not_touch_the_fp16_model_and_can_be_repeated(tiny_llama):
    base = tiny_llama(layers=3)
    before = _logits(base).clone()
    cfg = QuantConfig.uniform(0.05, weight_frac=0.02, act_frac=0.02, model=TINY)
    first, second = apply_config(base, cfg), apply_config(base, cfg)
    assert not any(isinstance(m, QuantLinear) for m in base.modules())
    assert all(isinstance(m, nn.Linear) for m in [base.model.layers[0].self_attn.q_proj])
    assert torch.equal(_logits(base), before)
    assert torch.equal(_logits(first), _logits(second))  # building twice from the same FP16 model


def test_apply_config_rejects_a_config_for_a_different_depth(tiny_llama):
    with pytest.raises(ValueError, match="3 decoder blocks"):
        apply_config(tiny_llama(layers=3), QuantConfig.uniform(0.05, model=ModelSpec("t", 2, TINY.linears)))


def test_stored_bytes_match_memory_py_for_a_mixed_config(tiny_llama):
    allocs = [LayerAlloc(0.005, 0.04), LayerAlloc(0.04, 0.0), LayerAlloc(0.01, 0.02)]
    cfg = QuantConfig(0.10, allocs, TINY)
    fp16_model = tiny_llama(layers=3).half()  # memory.py counts FP16 values; the fixture is fp32
    stored = te.stored_exception_bytes(apply_config(fp16_model, cfg))
    assert stored == pytest.approx(exception_bytes(cfg), rel=0.01)


class _FakeEval(te.TorchEvaluator):
    """TorchEvaluator on a tiny model with a fake scorer: no download, no WikiText."""

    def __init__(self, base):
        self.base, self.batch_size, self.tok = base, 8, None
        self.device, self.offload_base = "cpu", False
        self.spec, self.bos_policy = TINY, "stream start only"  # set by TorchEvaluator.__init__ since B11
        self.scores_fn = lambda w, key: w.float().norm(dim=0)
        self.calibration_sha = "abc"
        self.env = {"gpu": "cpu-test", "torch": torch.__version__, "model_revision": "rev"}
        self._cache, self._last, self._refs = {}, None, {}


def test_evaluator_caches_by_config_and_split_and_reuses_the_built_model(tiny_llama, monkeypatch):
    calls = []

    def fake_eval(model, tok, split, seq_len, batch_size):
        calls.append(split)
        return PplResult(12.5, 4, 100, "hash")

    monkeypatch.setattr(te, "wikitext2_eval", fake_eval)
    ev = _FakeEval(tiny_llama(layers=3).half())
    cfg = QuantConfig.uniform(0.05, weight_frac=0.01, act_frac=0.01, model=TINY)
    r1 = ev.evaluate(cfg, "val_subset")
    model = ev._last[1]
    r2 = ev.evaluate(cfg, "val")
    assert ev._last[1] is model  # same config, second split: no rebuild
    assert ev.evaluate(cfg, "val_subset") is r1 and calls == ["val_subset", "val"]  # cached
    assert r1.ppl == r2.ppl == 12.5 and r1.exception_bytes == exception_bytes(cfg)
    assert r1.extra["token_sha256"] == "hash" and r1.extra["calibration_ids_sha256"] == "abc"
    # the environment a quantized perplexity depends on travels with every result (and so with every row)
    got = {k: r1.extra[k] for k in ("gpu", "batch_size", "model_revision", "n_tokens", "seq_len")}
    assert got == {
        "gpu": "cpu-test",
        "batch_size": 8,
        "model_revision": "rev",
        "n_tokens": 100,
        "seq_len": 512,
    }
    with pytest.raises(ValueError, match="unknown split"):
        ev.evaluate(cfg, "train")


def test_get_evaluator_stub_needs_no_torch_evaluator_import():
    import subprocess
    import sys

    code = "import sys; from rlmpq.evaluator import get_evaluator; get_evaluator('stub'); "
    code += "sys.exit('rlmpq.eval.torch_evaluator' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def _score_by_logits(model, tok, split, seq_len, batch_size):
    """Stands in for wikitext2_eval with a number that depends on the model that was actually built."""
    return PplResult(float(_logits(model).float().abs().mean()), 4, 100, "hash")


def test_evaluator_builds_a_new_model_for_every_config(tiny_llama, monkeypatch):
    """A stale model (the previous config's) would make every later config report the first one's number."""
    monkeypatch.setattr(te, "wikitext2_eval", _score_by_logits)
    ev = _FakeEval(tiny_llama(layers=3).half())
    a = QuantConfig.uniform(0.05, model=TINY)
    b = QuantConfig.uniform(0.05, weight_frac=0.04, act_frac=0.04, model=TINY)
    pa, pb = ev.evaluate(a).ppl, ev.evaluate(b).ppl
    assert pa != pb and ev._last[0] == b.key()
    assert pb == float(
        _logits(apply_config(ev.base, b, ev.scores_fn)).float().abs().mean()
    )  # really b's model
    ev._cache.clear()
    assert ev.evaluate(a).ppl == pa and ev._last[0] == a.key()  # back to a: rebuilt, not b's model again


def test_evaluator_protects_the_channels_its_scores_choose(tiny_llama, monkeypatch):
    monkeypatch.setattr(te, "wikitext2_eval", _score_by_logits)
    ev = _FakeEval(tiny_llama(layers=3).half())

    def scores(weight, key):  # the reverse of the default weight-norm order
        return -weight.float().norm(dim=0)

    ev.scores_fn = scores
    ev.evaluate(QuantConfig.uniform(0.05, weight_frac=0.04, model=TINY))
    base = dict(ev.base.named_modules())
    built = {n: m for n, m in ev._last[1].named_modules() if isinstance(m, QuantLinear)}
    assert len(built) == 3 * 7
    for name, m in built.items():
        w = base[name].weight
        assert torch.equal(m.weight_idx.long(), select_channels(scores(w, name), 0.04)), name
        assert not torch.equal(m.weight_idx.long(), select_channels(w.float().norm(dim=0), 0.04)), name


def test_apply_config_takes_bits_and_group_size_from_the_config(tiny_llama):
    base = tiny_llama(layers=3)
    default = _logits(apply_config(base, QuantConfig.uniform(0.0, model=TINY)))
    for w_bits, a_bits, group_size in ((4, 16, 128), (16, 4, 128), (4, 4, 64)):
        cfg = QuantConfig.uniform(0.0, model=TINY)
        cfg.w_bits, cfg.a_bits, cfg.group_size = w_bits, a_bits, group_size
        ref = tiny_llama(layers=3)
        apply_uniform_quant(ref, w_bits, a_bits, group_size)
        out = _logits(apply_config(base, cfg))
        assert torch.equal(out, _logits(ref)), (w_bits, a_bits, group_size)
        assert not torch.equal(out, default), (w_bits, a_bits, group_size)


def test_evaluator_refuses_a_token_mismatch_and_a_byte_mismatch(tiny_llama, monkeypatch):
    monkeypatch.setattr(te, "wikitext2_eval", lambda *a: PplResult(12.5, 4, 100, "hash"))
    ev = _FakeEval(tiny_llama(layers=3).half())
    cfg = QuantConfig.uniform(0.05, weight_frac=0.01, act_frac=0.01, model=TINY)

    def ref(token_sha256, n_windows):
        return {"run_id": "r", "config": {"meta": {"token_sha256": token_sha256, "n_windows": n_windows}}}

    ev._refs = {"val": ref("other tokens", 4)}
    with pytest.raises(SystemExit, match="different tokens"):
        ev.evaluate(cfg, "val")
    assert not ev._cache  # a refused evaluation is never cached
    ev._refs = {"val": ref("hash", 4)}
    assert ev.evaluate(cfg, "val").ppl == 12.5
    monkeypatch.setattr(te, "stored_exception_bytes", lambda model: 2 * exception_bytes(cfg) + 1000)
    with pytest.raises(AssertionError, match="stored exception bytes"):
        ev.evaluate(cfg, "val_subset")


def test_build_returns_the_model_evaluate_scores_and_keeps_only_the_last(tiny_llama, monkeypatch):
    monkeypatch.setattr(te, "wikitext2_eval", _score_by_logits)
    ev = _FakeEval(tiny_llama(layers=3).half())
    a = QuantConfig.uniform(0.05, weight_frac=0.02, act_frac=0.02, model=TINY)
    b = QuantConfig.uniform(0.05, weight_frac=0.04, act_frac=0.0, model=TINY)
    model = ev.build(a)
    assert not model.training and sum(isinstance(m, QuantLinear) for m in model.modules()) == 3 * 7
    assert torch.equal(_logits(model), _logits(apply_config(ev.base, a, ev.scores_fn)))
    assert ev.evaluate(a).ppl == float(_logits(model).float().abs().mean())  # the model evaluate scores
    assert ev.build(a) is model  # same config: no rebuild
    other = ev.build(b)
    assert other is not model and ev.build(b) is other and not torch.equal(_logits(other), _logits(model))
    assert not any(isinstance(m, QuantLinear) for m in ev.base.modules())  # the FP16 model stays clean


def test_use_scores_drops_results_and_the_model_built_with_the_old_scores(tiny_llama, monkeypatch):
    """cfg.key() does not say how channels were chosen: results under two score functions must not mix."""
    monkeypatch.setattr(te, "wikitext2_eval", _score_by_logits)
    ev = _FakeEval(tiny_llama(layers=3).half())
    cfg = QuantConfig.uniform(0.05, weight_frac=0.04, model=TINY)
    first = ev.evaluate(cfg).ppl
    ev.use_scores(lambda weight, key: -weight.float().norm(dim=0))
    assert not ev._cache and ev._last is None
    second = ev.evaluate(cfg).ppl
    assert second != first  # same config key, other channels: a fresh model and a fresh number
