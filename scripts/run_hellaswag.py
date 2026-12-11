"""C2: zero-shot HellaSwag for the poster/report setups, each rebuilt from its committed row.

    python scripts/run_hellaswag.py                       # all setups, full validation split
    python scripts/run_hellaswag.py --limit 2000          # same first 2,000 questions for every setup
    python scripts/run_hellaswag.py --only fp16           # one setup (e.g. to time it first)

Setups: FP16; uniform W4A4; static; the best RL seed (lowest val perplexity among the committed
Option B seeds, chosen on val); the best uniform split at 5% (0.5% w + 1% a); RL v2 (1 seed).
Each quantized model is built by TorchEvaluator.build from the source row's config, so it is the
model that row scored.
Rows go to results/final_hellaswag.jsonl (append-only) with the source run_id, GPU and timing.
Resumable: a setup already scored with the same --limit in --out is skipped.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from rlmpq.config import MODELS, QWEN25_7B, TINYLLAMA, QuantConfig, get_model_spec
from rlmpq.results import RunRecord, log_result

ROOT = Path(__file__).resolve().parents[1]
RL_SEEDS = ("372b1cc3", "fe75461d", "ef2cdf6b")  # Option B (min_act_frac 0.005), 5%, val
FP16_RANGE = (0.55, 0.63)  # sanity: TinyLlama 1.1B 3T is reported near 0.59 acc_norm; outside, stop
FP16_RANGES: dict[str, tuple[float, float]] = {
    TINYLLAMA.hf_id: FP16_RANGE,
    QWEN25_7B.hf_id: (0.74, 0.84),  # Qwen2.5-7B base zero-shot HellaSwag acc_norm ~0.79
}
BUDGET = 0.05  # every quantized setup here fits the 5% budget (uniform W4A4 spends none of it)
# name -> source run_id (None: the unquantized FP16 model)
SOURCES = {
    "fp16": "9ae6c39f",
    "uniform_w4a4": "fa5b2bd1",
    "static": "6f3d7cf5",
    "rl_joint": None,  # filled with the best of RL_SEEDS
    "uniform_joint": "46cde15f",
}
# scored only when named with --only, so the default run and run_systems.py keep the five setups above
EXTRA = {"rl_anchored": "bac11966"}  # RL v2, 1 seed (preliminary)


def load_rows(results_dir: Path | None = None, step_files: list[Path] | None = None) -> dict[str, dict]:
    rows = {}
    base = ROOT / "results" if results_dir is None else results_dir
    paths = sorted(base.glob("final_*.jsonl"))
    if step_files:
        paths = [*paths, *step_files]
    for path in paths:
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["run_id"]] = r
    return rows


def b11_sources(rows: dict[str, dict], model_id: str, budget: float) -> dict[str, dict]:
    """Select the 5 B11 HellaSwag setups from committed B11.1/B11.2 + fp16 rows (val only, never test)."""
    by_model = [r for r in rows.values() if r.get("config", {}).get("model") == model_id]
    fp16_rows = [r for r in by_model if r["method"] == "fp16" and r["split"] == "val"]
    w4_rows = [r for r in by_model if r["method"] == "uniform_w4a4" and r["split"] == "val"]
    uf_rows = [
        r
        for r in by_model
        if r["method"] == "uniform_fill"
        and r["split"] == "val"
        and r.get("is_final") is True
        and abs(float(r["budget_frac"]) - budget) < 1e-9
    ]
    rl_rows = [
        r
        for r in by_model
        if r["method"] == "rl_anchored_fine"
        and r["split"] == "val"
        and r.get("is_final") is True
        and abs(float(r["budget_frac"]) - budget) < 1e-9
    ]
    rand_rows = [
        r
        for r in by_model
        if r["method"] == "random_anchored_fine"
        and r["split"] == "val"
        and r.get("is_final") is True
        and abs(float(r["budget_frac"]) - budget) < 1e-9
    ]
    out: dict[str, dict] = {}
    if fp16_rows:
        out["fp16"] = max(fp16_rows, key=lambda r: r.get("timestamp", 0.0))
    if w4_rows:
        out["uniform_w4a4"] = max(w4_rows, key=lambda r: r.get("timestamp", 0.0))
    if uf_rows:
        out["uniform_fill"] = max(uf_rows, key=lambda r: r.get("timestamp", 0.0))
    if rl_rows:
        out["rl_anchored_fine"] = min(rl_rows, key=lambda r: r["ppl"])
    if rand_rows:
        out["random_anchored_fine"] = min(rand_rows, key=lambda r: r["ppl"])
    return out


def sources(rows: dict[str, dict], extra: bool = False) -> dict[str, dict]:
    """Setup name -> its source row. The RL seed is the one with the lowest val perplexity."""
    out = {}
    for name, rid in ({**SOURCES, **EXTRA} if extra else SOURCES).items():
        if name == "rl_joint":
            rid = min(RL_SEEDS, key=lambda k: rows[k]["ppl"])
        out[name] = rows[rid]
    return out


def done(out_path: Path, limit: int | None) -> set[str]:
    if not out_path.exists():
        return set()
    rows = [json.loads(l) for l in out_path.read_text().splitlines() if l.strip()]
    return {r["config"]["meta"]["source_run_id"] for r in rows if r["config"]["meta"]["limit"] == limit}


def score_setup(name: str, src: dict, ev, limit, batch_size, score_fn) -> RunRecord:
    moved_base = False
    if name == "fp16":
        model = ev.base
        if getattr(ev, "offload_base", False):
            ev._last = None
            model.to(ev.device)
            moved_base = True
    else:
        model = ev.build(QuantConfig.from_dict(src["config"]))
    t0 = time.time()
    try:
        s = score_fn(model, ev.tok, limit=limit, batch_size=batch_size)
    finally:
        if moved_base:
            model.to("cpu")
    wall = time.time() - t0
    model_id = src["config"].get("model", TINYLLAMA.hf_id)
    fp16_range = FP16_RANGES.get(model_id, FP16_RANGE)
    if name == "fp16" and not fp16_range[0] <= s["acc_norm"] <= fp16_range[1]:
        raise SystemExit(f"FP16 acc_norm {s['acc_norm']:.4f} outside {fp16_range}: check the harness first")
    config = dict(src["config"])
    config["meta"] = {
        "source_meta": src["config"].get("meta") or {},  # describes the WikiText run, not this one
        "setup": name,
        "source_run_id": src["run_id"],
        "source_method": src["method"],
        "limit": limit,
        "hellaswag": s,
        "source_batch_size": (src["config"].get("meta") or {}).get("batch_size"),
        "batch_size": batch_size,  # of this HellaSwag run; with gpu and torch, its environment
        "eval_s": round(wall, 1),
        **ev.env,
    }
    row_budget = 0.0 if name in ("fp16", "uniform_w4a4") else float(src.get("budget_frac") or BUDGET)
    return RunRecord(
        method=src["method"],
        evaluator="torch",
        budget_frac=row_budget,  # W4A4 spends no budget
        seed=src["seed"],
        split="hellaswag",
        ppl=src["ppl"],  # the source row's WikiText-2 val perplexity, for reference
        exception_bytes=src["exception_bytes"],
        config=config,
        hellaswag_acc=s["acc_norm"],
        is_final=True,
        notes=(
            f"HellaSwag zero-shot acc_norm, {s['n_questions']} questions; ppl copied from {src['run_id']}"
            + ("; 1 seed, best of 3 RL seeds by val ppl" if name in ("rl_joint", "rl_anchored_fine") else "")
            + ("; 1 seed, best of 3 random seeds by val ppl" if name == "random_anchored_fine" else "")
            + ("; RL v2, 1 seed, preliminary" if name == "rl_anchored" else "")
        ),
    )


def main(argv=None, ev=None, score_fn=None) -> list[RunRecord]:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="tinyllama", help=f"model name or HF id ({', '.join(MODELS)})")
    p.add_argument("--budget", type=float, default=BUDGET, help="budget for B11 step-file lookup")
    p.add_argument("--device", default="cuda")
    p.add_argument("--offload-base", action="store_true", help="keep base model in host RAM (7B+)")
    p.add_argument("--step-files", nargs="*", type=Path, default=None, help="B11 step JSONLs to read")
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--limit", type=int, default=None, help="first N questions, same for every setup")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--only", nargs="*", help="score only these setup names")
    a = p.parse_args(argv)
    spec = get_model_spec(a.model)
    out_path = a.out or (
        ROOT / "results/final_hellaswag.jsonl"
        if spec.hf_id == TINYLLAMA.hf_id and not a.step_files
        else ROOT / "results/B11.3_hellaswag.jsonl"
    )
    if ev is None:
        from rlmpq.evaluator import get_evaluator

        ev = get_evaluator("torch", device=a.device, model=spec, offload_base=a.offload_base)
    if score_fn is None:
        from rlmpq.eval.hellaswag import hellaswag as score_fn
    rows = load_rows(step_files=a.step_files)
    if spec.hf_id == TINYLLAMA.hf_id and not a.step_files:
        srcs = sources(rows, extra=bool(a.only))
    else:
        srcs = b11_sources(rows, spec.hf_id, a.budget)
    skip = done(out_path, a.limit)
    written = []
    for name, src in srcs.items():
        if a.only and name not in a.only:
            continue
        if src["run_id"] in skip:
            print(f"skip {name}: already scored ({src['run_id']}, limit={a.limit})")
            continue
        rec = score_setup(name, src, ev, a.limit, a.batch_size, score_fn)
        log_result(rec, out_path)
        written.append(rec)
        h = rec.config["meta"]["hellaswag"]
        print(
            f"{name:20s} acc_norm {h['acc_norm']:.4f} +- {h['acc_norm_stderr']:.4f}  "
            f"({h['n_questions']} q, {rec.config['meta']['eval_s']:.0f} s)  {rec.run_id}"
        )
    return written


if __name__ == "__main__":
    main()
