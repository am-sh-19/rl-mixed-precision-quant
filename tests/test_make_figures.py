"""scripts/make_figures.py: row selection, best-cell selection, stub refusal, files written (no torch)."""

import importlib.util
import json
import re
from pathlib import Path

import matplotlib.figure
import pytest

from rlmpq.config import ACT_FRAC_GRID, TINYLLAMA, WEIGHT_FRAC_GRID
from rlmpq.joint_grid import best_cells, cost_bytes, grid_cells
from rlmpq.memory import budget_bytes
from rlmpq.results import latest_row, load_results

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "make_figures.py"
NAMES = ("f1_precision_2x2", "f2_joint_grid", "f3_methods_5pct", "f4_accounting")


def _script():
    spec = importlib.util.spec_from_file_location("make_figures", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _row(method, split, ppl, run_id, ts, w=None, a=None, evaluator="torch", budget=0.0, final=False, **cfg):
    meta = {"gpu": "Tesla T4", "batch_size": 8, "torch": "2.x", "seq_len": 512}
    if w is not None:
        meta |= {"weight_frac": w, "act_frac": a, "noise_point": False, "calibration_ids_sha256": "d0"}
    return {
        "method": method,
        "evaluator": evaluator,
        "budget_frac": budget,
        "seed": 0,
        "split": split,
        "ppl": ppl,
        "exception_bytes": cost_bytes(w, a, 512, False) if w is not None else 0.0,
        "config": {"w_bits": 4, "a_bits": 4, "group_size": 128, "meta": meta} | cfg,
        "is_final": final,
        "run_id": run_id,
        "timestamp": ts,
    }


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _vs_ppl(w, a):
    return 200.0 / (1 + 1000 * a) + 10 - 50 * w  # falls with both fractions


JOINT_5 = (0.005, 0.01)  # best feasible joint cell at 5% on the fixture's val_subset
# One feasible joint cell that is poor on val_subset but best on val: selection must ignore val.
TRAP = (0.005, 0.005)


@pytest.fixture
def results(tmp_path):
    _write(
        tmp_path / "final_fp16.jsonl",
        [
            _row("fp16", "val", 99.0, "fp16old", 1.0),  # older duplicate: must lose
            _row("fp16", "val", 10.0, "fp16new", 2.0),
            _row("fp16", "val_subset", 9.0, "fp16vs", 2.0),
        ],
    )
    for m, ppl, bits in (("w4a16", 11.0, (4, 16)), ("w16a4", 150.0, (16, 4)), ("w4a4", 200.0, (4, 4))):
        _write(
            tmp_path / f"final_uniform_{m}.jsonl",
            [_row(f"uniform_{m}", "val", ppl, m, 1.0, w_bits=bits[0], a_bits=bits[1])],
        )
    grid = []
    for w in WEIGHT_FRAC_GRID:
        for a in ACT_FRAC_GRID:
            vs = 1e3 if (w, a) == TRAP else _vs_ppl(w, a)
            val = 1.0 if (w, a) == TRAP else 1.2 * vs
            tag = f"{w}_{a}"
            grid += [_row("joint_grid", "val_subset", vs, f"vs{tag}", 5.0, w, a)]
            grid += [_row("joint_grid", "val", val + 50, f"valold{tag}", 4.0, w, a)]  # re-run: older loses
            grid += [_row("joint_grid", "val", val, f"val{tag}", 6.0, w, a)]
    for seed, ppl in enumerate((40.0, 41.0, 42.0)):  # random-channel control at the 5% joint cell
        r = _row("joint_grid_random_layer", "val", ppl, f"rand{seed}", 7.0, *JOINT_5)
        r["seed"] = seed
        grid.append(r)
    _write(tmp_path / "final_joint_grid.jsonl", grid)
    return tmp_path


@pytest.fixture
def no_render(monkeypatch):
    """Build the figures but skip rasterizing and writing them: savefig only creates the file."""
    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", lambda self, path, **kw: Path(path).touch())


def _main(mod, d, *extra):
    return mod.main(["--results-dir", str(d), "--out", str(d / "out"), *extra])


def test_latest_row_wins(results):
    mod = _script()
    refs, _ = mod.load_final(results, ["fp16"], allow_stub=False)
    assert mod.latest(refs, method="fp16", split="val")["run_id"] == "fp16new"
    final, _ = mod.load_final(results, ["joint_grid"], allow_stub=False)
    grid = grid_cells(final, "val")
    assert len(grid) == 25 and all(
        r["run_id"].startswith("val") and "old" not in r["run_id"] for r in grid.values()
    )


def test_latest_row_breaks_timestamp_ties_by_file_order():
    rows = [
        {"method": "m", "split": "val", "timestamp": t, "run_id": i}
        for t, i in ((1, "a"), (2, "b"), (2, "c"))
    ]
    rows.append({"method": "other", "split": "val", "timestamp": 9, "run_id": "d"})
    assert latest_row(rows, method="m", split="val")["run_id"] == "c"
    assert latest_row(rows, method="m", split="test") is None


def test_best_cell_chosen_on_val_subset_and_reported_on_val(results, no_render):
    mod = _script()
    final, _ = mod.load_final(results, ["joint_grid"], allow_stub=False)
    sel, show = grid_cells(final, "val_subset"), grid_cells(final, "val")
    assert cost_bytes(*TRAP, 512, False) <= budget_bytes(TINYLLAMA, 0.05)  # the trap is feasible
    best = best_cells(sel, 0.05)
    assert best["joint"] != TRAP and best["joint"][0] > 0 and best["joint"][1] > 0
    assert best["activation-only"][0] == 0 and best["weight-only"][1] == 0
    log = _main(mod, results)
    f3 = {what: (split, ppl, rid) for fig, what, split, ppl, rid in log if fig == "F3"}
    joint = next(v for k, v in f3.items() if k.startswith("Best uniform joint"))
    assert joint == ("val", show[best["joint"]]["ppl"], show[best["joint"]]["run_id"])
    assert joint[1] == pytest.approx(1.2 * sel[best["joint"]]["ppl"])
    assert ("F1", "FP16", "val", 10.0, "fp16new") in log


def test_figures_written(results):
    _main(_script(), results)
    out = results / "out"
    for name in NAMES:
        assert (out / f"{name}.pdf").stat().st_size > 0 and (out / f"{name}.png").stat().st_size > 0
    assert not list(out.glob("*_STUB*"))  # the stub runs.jsonl row was not drawn


def test_stub_rows_refused(results, no_render):
    mod = _script()
    stub = _row("static", "val", 12.0, "stubstat", 9.0, evaluator="stub", budget=0.05, final=True)
    _write(results / "final_static.jsonl", [stub])
    with pytest.raises(SystemExit, match="stub"):  # a stub row in any file the figures read stops them
        _main(mod, results)
    log = _main(mod, results, "--allow-stub")  # pipeline test only: watermarked, suffixed
    assert any(rid == "stubstat" for fig, *_, rid in log if fig == "F3")
    assert (results / "out" / "f3_methods_5pct_STUB.png").exists()
    assert (results / "out" / "f2_joint_grid.png").exists()  # F2 uses no stub row


def test_reference_stub_row_watermarks_every_figure_that_uses_it(results, no_render):
    path = results / "final_fp16.jsonl"
    path.write_text(
        path.read_text() + json.dumps(_row("fp16", "val", 10.5, "stubfp", 9.0, evaluator="stub")) + "\n"
    )
    _main(_script(), results, "--allow-stub")
    out = results / "out"
    assert (out / "f1_precision_2x2_STUB.png").exists() and (out / "f3_methods_5pct_STUB.png").exists()


def test_search_rows_come_from_committed_final_files(results, no_render):
    _write(results / "final_rl_joint.jsonl", [
        _row("rl_joint", "val", 11.0, "rl5", 1.0, budget=0.05, final=True),
        _row("rl_joint", "val", 11.0, "rl10", 1.0, budget=0.10, final=True),  # other budget
    ])  # fmt: skip
    _write(results / "final_random.jsonl", [_row("random", "val_subset", 12.0, "trial", 1.0, budget=0.05)])
    _write(results / "runs.jsonl", [_row("static", "val", 11.0, "uncommitted", 1.0, budget=0.05, final=True)])
    log = _main(_script(), results)
    assert [rid for fig, what, *_, rid in log if fig == "F3" and what == "Joint RL"] == ["rl5"]
    assert not any(rid in ("rl10", "trial", "uncommitted") for *_, rid in log)


def test_random_control_drawn_per_seed_with_its_mean(results, no_render):
    log = _main(_script(), results)
    f3 = [(what, ppl, rid) for fig, what, _, ppl, rid in log if fig == "F3"]
    assert [rid for what, _, rid in f3 if what.startswith("random weights at")] == ["rand0", "rand1", "rand2"]
    assert next(ppl for what, ppl, _ in f3 if what.startswith("random weights: mean")) == pytest.approx(41.0)


def test_two_environments_refused_unless_told(results, no_render):
    mod = _script()
    l4 = _row("rl_joint", "val", 11.0, "rl_l4", 1.0, budget=0.05, final=True)
    l4["config"]["meta"]["gpu"] = "NVIDIA L4"
    _write(results / "final_rl_joint.jsonl", [l4])
    with pytest.raises(SystemExit, match="2 evaluation environments"):
        _main(mod, results)
    assert not (results / "out").exists()
    _main(mod, results, "--allow-mixed-env")
    assert (results / "out" / "f3_methods_5pct.png").exists()


def test_best_tags_merge_one_cell_and_mark_ties():
    mod = _script()
    cheap, next_ = (0.0, 0.005), (0.0, 0.01)  # both fit the 5% and the 10% budget
    grid = {c: {"ppl": 10.0} for c in [(w, a) for w in WEIGHT_FRAC_GRID for a in ACT_FRAC_GRID]}
    grid[cheap] = {"ppl": 5.0}
    assert mod.best_tags(grid, 0.0) == {cheap: "best 5%, 10%"}
    grid[next_] = {"ppl": 5.001}  # 0.02% behind: inside a 0.1% noise spread, outside a zero one
    assert mod.best_tags(grid, 0.001) == {cheap: "best 5%*, 10%*"}
    assert mod.best_tags(grid, 0.0) == {cheap: "best 5%, 10%"}


def test_f4_exits_when_no_gap_exists(tmp_path):
    mod = _script()
    cells = [(w, a) for w in WEIGHT_FRAC_GRID for a in ACT_FRAC_GRID if w == 0 or a == 0]  # no w>0, a>0 cell
    grid = {c: _row("joint_grid", "val", 10.0, "x", 1.0, *c) for c in cells}
    with pytest.raises(SystemExit, match="F4"):
        mod.f4_accounting(grid, grid, "note", tmp_path, [])


def test_f4_matches_table_on_committed_grid():
    """The joint gaps F4 computes (on val_subset here) are the ones run_joint_grid.py --table prints."""
    path = ROOT / "results" / "final_joint_grid.jsonl"
    if not path.exists():
        pytest.skip("no committed joint grid")
    spec = importlib.util.spec_from_file_location("run_joint_grid", ROOT / "scripts" / "run_joint_grid.py")
    rjg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rjg)
    rows = load_results(path)
    text = "\n".join(rjg.table_lines(rows, "val_subset"))
    sel = grid_cells(rows, "val_subset")
    lines = [l for l in text.splitlines() if l.startswith(("  per linear", "  shared inputs once"))]
    assert len(lines) == 8
    for line in lines:
        shared, tokens = "shared" in line, int(re.search(r"(\d+) tokens", line).group(1))
        for b, part in zip((0.05, 0.10), line.split("; "), strict=True):
            j, a = (c := best_cells(sel, b, tokens, shared))["joint"], c["activation-only"]
            m = re.search(r"joint (-?[\d.]+)% lower", part)
            if m is None:  # the table says activation-only is best: F4's signed gap is not positive
                assert "activation-only is best" in part
                assert j is None or sel[j]["ppl"] >= sel[a]["ppl"]
            else:
                assert f"{100 * (sel[a]['ppl'] - sel[j]['ppl']) / sel[a]['ppl']:.2f}" == m.group(1)
