import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("poster_numbers", ROOT / "scripts/poster_numbers.py")
pn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pn)


def row(rid, ppl, evaluator="torch"):
    return {"run_id": rid, "ppl": ppl, "evaluator": evaluator}


def test_ppl_and_pct():
    rows = {"a": row("a", 100.0), "b": row("b", 102.5)}
    assert pn.value("ppl", ("a",), rows) == 100.0
    assert pn.value("pct", ("a", "b"), rows) == pytest.approx(2.5)


def test_refuses_missing_and_stub_rows():
    with pytest.raises(SystemExit, match="not in"):
        pn.value("ppl", ("zz",), {})
    with pytest.raises(SystemExit, match="stub"):
        pn.value("ppl", ("s",), {"s": row("s", 1.0, "stub")})


def test_mean_sd_and_pct_over_seeds():
    rows = {k: row(k, v) for k, v in {"r": 10.0, "a": 11.0, "b": 13.0}.items()}
    assert pn.value("mean", ("a", "b"), rows) == 12.0
    assert pn.value("sd", ("a", "b"), rows) == pytest.approx(2**0.5)
    assert pn.value("pct", ("r", "a", "b"), rows) == pytest.approx(20.0)


def test_mib():
    assert pn.value("mib", ("a",), {"a": {**row("a", 1.0), "exception_bytes": 2**21}}) == 2.0


def test_committed_numbers_render_and_are_current():
    text = pn.render(pn.load_rows())
    assert text.count("\\newcommand") == len(pn.NUMBERS) + len(pn.ACCOUNTING)
    assert (ROOT / "poster/numbers.tex").read_text() == text, "rerun scripts/poster_numbers.py"


def test_poster_figures_render(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("poster_figures", ROOT / "scripts/poster_figures.py")
    pf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pf)
    monkeypatch.setattr(pf.pn, "ROOT", tmp_path)
    (tmp_path / "poster").mkdir()
    real = pn.load_rows()
    monkeypatch.setattr(pf.pn, "load_rows", lambda: real)
    pf.main()
    assert {p.name for p in (tmp_path / "poster/figures").iterdir()} == {"hellaswag.pdf"}
