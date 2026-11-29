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


def test_mib():
    assert pn.value("mib", ("a",), {"a": {**row("a", 1.0), "exception_bytes": 2**21}}) == 2.0


def test_committed_numbers_render_and_are_current():
    text = pn.render(pn.load_rows())
    assert text.count("\\newcommand") == len(pn.NUMBERS) + len(pn.ACCOUNTING) + 5 * len(
        pn.BEST_UNIFORM_CONTEXTS
    )
    assert (ROOT / "poster/numbers.tex").read_text() == text, "rerun scripts/poster_numbers.py"


def test_uniform_bytes_matches_committed_rows():
    rows = pn.load_rows()
    for rid in ("2b806bf0", "305a1f3f", "98c78786", "46cde15f"):
        m = rows[rid]["config"]["meta"]
        got = pn.uniform_bytes(m["weight_frac"], m["act_frac"], 512)
        assert got == pytest.approx(rows[rid]["exception_bytes"])


def test_poster_figures_render(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("poster_figures", ROOT / "scripts/poster_figures.py")
    pf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pf)
    monkeypatch.setattr(pf.pn, "ROOT", tmp_path)
    (tmp_path / "poster").mkdir()
    real = pn.load_rows()
    monkeypatch.setattr(pf.pn, "load_rows", lambda: real)
    pf.main()
    assert {p.name for p in (tmp_path / "poster/figures").iterdir()} == {
        "context.pdf",
        "bits.pdf",
        "budget.pdf",
        "mechanism.pdf",
    }
