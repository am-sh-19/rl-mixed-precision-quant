import math

import pytest

from rlmpq.eval.perplexity import (
    VAL_SUBSET_WINDOWS,
    make_windows,
    ppl_from_nll,
    select_windows,
    wikitext2_ppl,
)


def test_windows_are_exact_and_non_overlapping():
    ids = list(range(1030))
    w = make_windows(ids, 512)
    assert len(w) == 2 and all(len(x) == 512 for x in w)  # 6-token remainder dropped
    assert [t for x in w for t in x] == ids[:1024]  # contiguous, no overlap, no gap


def test_short_stream_gives_no_windows():
    assert make_windows(list(range(511)), 512) == []


def test_a_stream_that_is_an_exact_multiple_keeps_its_last_window():
    w = make_windows(list(range(1024)), 512)
    assert len(w) == 2 and w[-1][-1] == 1023
    assert len(make_windows(list(range(512)), 512)) == 1


def test_val_subset_is_prefix_of_val():
    w = make_windows(list(range(512 * (VAL_SUBSET_WINDOWS + 10))))
    assert select_windows(w, "val_subset") == w[:VAL_SUBSET_WINDOWS]
    assert select_windows(w, "val") == w


def test_unknown_split_rejected_before_touching_model_or_data():
    with pytest.raises(ValueError):
        wikitext2_ppl(None, None, "train")


def test_ppl_from_nll():
    # uniform model over a vocab of 100: NLL = ln(100) per token -> ppl = 100
    assert ppl_from_nll(1533 * math.log(100), 1533) == pytest.approx(100.0)
    with pytest.raises(ValueError):
        ppl_from_nll(0.0, 0)


def test_wikitext2_ppl_scoring_loop(monkeypatch):
    """Fake model whose logits at position t put all mass on token x[t+1].

    Correct shift and token-summed NLL give ppl = 1 + 3*exp(-10) exactly (every predicted
    token has p = e^10 / (e^10 + 3)). A wrong shift, a dropped fp32 cast or a wrong token
    count gives a different number. batch_size=2 over 3 windows covers a partial last batch.
    """
    torch = pytest.importorskip("torch")
    from rlmpq.eval import perplexity

    vocab, seq_len = 4, 8

    class Out:
        def __init__(self, logits):
            self.logits = logits

    class NextTokenOracle(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            logits = torch.zeros(*x.shape, vocab, dtype=torch.float16)
            logits[:, :-1].scatter_(2, x[:, 1:].unsqueeze(-1), 10.0)
            return Out(logits)

    ids = [i % vocab for i in range(seq_len * 3 + 5)]  # 3 full windows + dropped remainder
    monkeypatch.setattr(perplexity, "load_token_ids", lambda tok, split: ids)
    res = perplexity.wikitext2_eval(NextTokenOracle(), None, "val", seq_len=seq_len, batch_size=2)
    assert res.ppl == pytest.approx(1 + 3 * math.exp(-10), rel=1e-3)
    assert (res.n_windows, res.n_tokens) == (3, 3 * (seq_len - 1))
    assert len(res.token_sha256) == 64
    same = perplexity.wikitext2_eval(NextTokenOracle(), None, "val", seq_len=seq_len, batch_size=3)
    assert same.token_sha256 == res.token_sha256  # hash depends on tokens, not batching
    monkeypatch.setattr(perplexity, "load_token_ids", lambda tok, split: ids[::-1])
    other = perplexity.wikitext2_eval(NextTokenOracle(), None, "val", seq_len=seq_len, batch_size=2)
    assert other.token_sha256 != res.token_sha256
    assert perplexity.wikitext2_ppl(NextTokenOracle(), None, "val", seq_len, 2) == pytest.approx(other.ppl)


def test_scoring_matches_a_float64_reference_when_token_losses_differ(monkeypatch):
    """The oracle test above has the same tiny loss at every token, so it cannot see a mis-weighted batch.
    Here a bigram table gives every token a different loss; the reference is float64 NumPy. A partial last
    batch counted as a full one, a mean of batch means or a dropped fp32 cast all move the result."""
    torch = pytest.importorskip("torch")
    import numpy as np

    from rlmpq.eval import perplexity

    vocab, seq_len, n_windows = 11, 9, 5
    table = (torch.randn(vocab, vocab, generator=torch.Generator().manual_seed(0)) * 3).half()

    class Out:
        def __init__(self, logits):
            self.logits = logits

    class Bigram(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1))

        def forward(self, x):
            return Out(table[x])  # fp16 logits, like the real model

    ids = np.random.default_rng(1).integers(0, vocab, size=seq_len * n_windows + 4).tolist()
    monkeypatch.setattr(perplexity, "load_token_ids", lambda tok, split: ids)
    t = table.double().numpy()
    nll = 0.0
    for i in range(n_windows):
        w = np.array(ids[i * seq_len : (i + 1) * seq_len])
        logits = t[w[:-1]]
        logp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
        nll -= logp[np.arange(seq_len - 1), w[1:]].sum()
    ref = math.exp(nll / (n_windows * (seq_len - 1)))
    assert ref > 3  # far from 1: an aggregation error changes it visibly
    for batch_size in (1, 2, 3, 4, 5, 8):  # 2, 3, 4 and 8 leave a partial last batch
        res = perplexity.wikitext2_eval(Bigram(), None, "val", seq_len=seq_len, batch_size=batch_size)
        assert res.ppl == pytest.approx(ref, rel=1e-5), batch_size
        assert res.n_tokens == n_windows * (seq_len - 1)


def _load_script():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "scripts" / "run_baselines.py"
    spec = importlib.util.spec_from_file_location("run_baselines", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_has_row_guard(tmp_path):
    import json

    mod = _load_script()
    out = tmp_path / "rows.jsonl"

    def add(method, split):
        with out.open("a") as f:
            f.write(json.dumps({"method": method, "evaluator": "torch", "split": split}) + "\n")

    assert not mod.has_row(str(out), "fp16", "test")  # missing file
    add("fp16", "val")
    assert not mod.has_row(str(out), "fp16", "test") and mod.has_row(str(out), "fp16", "val")
    add("uniform_w4a4", "test")
    assert not mod.has_row(str(out), "fp16", "test")  # another method's row does not count
    add("fp16", "test")
    assert mod.has_row(str(out), "fp16", "test")
    assert "test" not in mod.NON_TEST_SPLITS


def test_quantized_test_row_needs_an_fp16_test_reference_before_the_model_loads(
    tmp_path, monkeypatch, capsys
):
    """Once a quantized method may score test, a missing fp16 test reference must stop the run before
    the model loads. Checked later, test would be scored and printed, then the run would crash with
    no row logged, and a rerun would score test a second time."""
    import sys

    mod = _load_script()
    monkeypatch.setattr(mod, "TEST_DEFERRED", set())  # as after the quantizer is frozen
    monkeypatch.setattr(
        mod, "fp16_reference", lambda split, model_id=None: None if split == "test" else {"run_id": "x"}
    )
    monkeypatch.setitem(sys.modules, "transformers", None)  # reaching the model load fails differently
    argv = ["run_baselines.py", "--method", "uniform_w4a4", "--include-test"]
    monkeypatch.setattr(sys, "argv", argv + ["--out", str(tmp_path / "rows.jsonl")])
    with pytest.raises(SystemExit) as e:
        mod.main()
    assert e.value.code == 2 and "['test']" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["run_baselines", "run_weight_path", "run_calibration", "run_act_path"])
def test_scripts_import_without_torch(name):
    """CI installs no torch: the scripts' module scope must not need it."""
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parent.parent / "scripts" / f"{name}.py"
    code = (
        "import sys; sys.modules['torch'] = None; import importlib.util as u; "
        f"s = u.spec_from_file_location('rb', {str(script)!r}); m = u.module_from_spec(s); "
        "s.loader.exec_module(m); print('ok')"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.startswith("ok"), out.stderr


def test_git_sha_flags_dirty_tracked_code_but_not_results(tmp_path, monkeypatch):
    import subprocess

    from rlmpq.results import _git_sha

    def git(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (tmp_path / "results").mkdir()
    (tmp_path / "code.py").write_text("x = 1\n")
    (tmp_path / "results" / "rows.jsonl").write_text("{}\n")
    git("add", ".")
    git("commit", "-q", "-m", "init")
    monkeypatch.chdir(tmp_path)
    clean = _git_sha()
    assert clean != "unknown" and not clean.endswith("-dirty")
    (tmp_path / "results" / "rows.jsonl").write_text("{}\n{}\n")  # appending a result row
    assert _git_sha() == clean
    (tmp_path / "code.py").write_text("x = 2\n")  # editing tracked code
    assert _git_sha() == clean + "-dirty"
