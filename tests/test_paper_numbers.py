import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("paper_numbers", ROOT / "scripts/paper_numbers.py")
pp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pp)


def row(rid, ppl, **kw):
    return {"run_id": rid, "ppl": ppl, "evaluator": "torch", **kw}


def alloc_row(rid, allocs, floor=0.005):
    cfg = {"allocs": [{"weight_frac": w, "act_frac": a} for w, a in allocs], "meta": {"min_act_frac": floor}}
    return row(rid, 1.0, config=cfg)


def test_matched_evaluation_counts_required():
    rows = {"a": row("a", 1.0, n_configs_evaluated=100), "b": row("b", 1.0, n_configs_evaluated=100)}
    assert pp.value("nall", ("a", "b"), rows) == 100
    rows["b"]["n_configs_evaluated"] = 99
    with pytest.raises(SystemExit, match="unmatched"):
        pp.value("nall", ("a", "b"), rows)


def test_spread_sdpct_meanmib_wallmin():
    rows = {
        "a": row("a", 10.0, exception_bytes=2**20, search_wall_s=60),
        "b": row("b", 11.0, exception_bytes=3 * 2**20, search_wall_s=180),
    }
    assert pp.value("spread", ("a", "b"), rows) == pytest.approx(10.0)
    assert pp.value("meanmib", ("a", "b"), rows) == 2.0
    assert pp.value("wallmin", ("a", "b"), rows) == 2.0
    assert pp.value("sdpct", ("a", "b"), rows) == pytest.approx(100 * 2**-0.5 / 10.5)


def test_allocation_kinds():
    early = [(0.01, 0.01)] * 11 + [(0.0, 0.005)] * 11  # all weight bytes early, every late block at the floor
    mixed = [(0.0, 0.005)] * 11 + [(0.01, 0.01)] * 11
    rows = {"e": alloc_row("e", early), "m": alloc_row("m", mixed)}
    assert pp.value("earlyw", ("e",), rows) == pytest.approx(100.0)
    assert pp.value("earlyw", ("e", "m"), rows) == pytest.approx(50.0)
    assert pp.value("latefloor_max", ("e", "m"), rows) == 11
    assert pp.value("latefloor_min", ("e", "m"), rows) == 0


def test_refuses_stub_rows():
    with pytest.raises(SystemExit, match="stub"):
        pp.value("spread", ("s",), {"s": {**row("s", 1.0), "evaluator": "stub"}})


def test_no_macro_clashes_with_poster():
    assert not set(pp.NUMBERS) & set(pp.pn.NUMBERS)
    assert not set(pp.accounting()) & set(pp.pn.ACCOUNTING)


def test_committed_paper_numbers_are_current():
    for path, text in pp.outputs(pp.load_rows()).items():
        assert path.read_text() == text, f"rerun scripts/paper_numbers.py ({path.name})"


def test_earlyw_min_max():
    early = [(0.01, 0.01)] * 11 + [(0.0, 0.005)] * 11
    mixed = [(0.0, 0.005)] * 11 + [(0.01, 0.01)] * 11
    rows = {"e": alloc_row("e", early), "m": alloc_row("m", mixed)}
    assert pp.value("earlyw_min", ("e", "m"), rows) == pytest.approx(0.0)
    assert pp.value("earlyw_max", ("e", "m"), rows) == pytest.approx(100.0)


def test_group_kinds():
    rows = {
        k: row(k, p, n_configs_evaluated=n)
        for k, p, n in (("a", 10.0, 3), ("b", 12.0, 4), ("c", 9.0, 5), ("d", 11.0, 6))
    }
    assert pp.value("meanlower", ("a", "b", "c", "d"), rows) == pytest.approx(100 * (1 - 10.0 / 11.0))
    assert pp.value("min", ("a", "b"), rows) == 10.0 and pp.value("max", ("a", "b"), rows) == 12.0
    assert pp.value("count", ("a", "b", "c"), rows) == 3 and pp.value("nsum", ("a", "b"), rows) == 7
    # static 12, fp16 9, group mean 10: closes 2 of the 3-point gap
    assert pp.value("gapclosed", ("b", "c", "a"), rows) == pytest.approx(100 * 2 / 3)
    with pytest.raises(ValueError):
        pp.value("meanlower", ("a", "b", "c"), rows)


def test_environment_kinds_and_check():
    def env_row(rid, tf):
        return row(
            rid, 1.0, config={"meta": dict(zip(pp.ENV_KEYS, ("T4", 8, "2", tf, "4", "3"), strict=True))}
        )

    rows = {"x": env_row("x", "5.1"), "y": env_row("y", "5.1"), "z": env_row("z", "5.2")}
    assert pp.value("nenv", ("x", "y", "z"), rows) == 2
    old = pp.SAME_ENV
    try:
        pp.SAME_ENV = (("x", "y"),)
        pp.check_same_env(rows)
        pp.SAME_ENV = (("x", "z"),)
        with pytest.raises(SystemExit, match="one recorded environment"):
            pp.check_same_env(rows)
    finally:
        pp.SAME_ENV = old


def test_step_files_must_be_registered():
    rows = pp.load_rows()
    assert "42bdd638" in rows and "a730d399" in rows  # B9.2 and B8.1 rows are loaded
