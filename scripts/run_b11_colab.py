"""Turnkey resumable Colab runner for B11: Qwen2.5-7B generalization.

Stages (registered in docs/EXPERIMENTS.md):
  b11.1  C4 calibration + verified overlap check, BF16/W4A16/W16A4/W4A4 diagnostics, and the 2.5%
         binding-budget `uniform_fill` sweep (11 splits; results/B11.1.jsonl).
  b11.2  Matched validation search at the locked 2.5% budget (`N=300` unique evals on Colab A100):
         static, optional zero-shot TinyLlama PPO probe, 3 frozen-B8 RL seeds, and 3 matched random
         controls (results/B11.2.jsonl), anchored on the B11.1 `uniform_fill` pick.
  b11.3  Single-session held-out test scoring via scripts/score_test.py (results/B11.3.jsonl),
         refusing uncommitted validation rows, plus optional zero-shot HellaSwag (`--run-hellaswag`)
         into results/B11.3_hellaswag.jsonl.

Colab A100 example (Drive-backed work dir so disconnects resume cleanly):
  python scripts/run_b11_colab.py --stage b11.1 --evaluator torch --batch-size 4 --offload-base \\
      --work-dir /content/drive/MyDrive/rlmpq_b11
  # Commit & push results/B11.1.jsonl and calibration files, then:
  python scripts/run_b11_colab.py --stage b11.2 --budget 0.025 --evaluator torch --batch-size 4 \\
      --offload-base --work-dir /content/drive/MyDrive/rlmpq_b11
  # Commit & push results/B11.2.jsonl, then in one VM session:
  python scripts/run_b11_colab.py --stage b11.3 --budget 0.025 --evaluator torch --batch-size 4 \\
      --offload-base --run-hellaswag
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from rlmpq.calib.salience import calibration_paths
from rlmpq.config import LayerAlloc, get_model_spec
from rlmpq.eval.provenance import assert_env_matches, fp16_reference
from rlmpq.evaluator import get_evaluator
from rlmpq.results import load_results
from rlmpq.rl.env import fine_grid_around
from run_search import run_search

# Frozen B8 PPO settings (never re-tuned for Qwen2.5-7B; see docs/EXPERIMENTS.md).
FROZEN_B8_PPO: dict = {
    "learning_rate": 5e-4,
    "ent_coef": 0.01,
    "n_epochs": 6,
    "update_episodes": 2,
}
FROZEN_PACE_CAP = 1.5
SEEDS = (0, 1, 2)


def _completed_exp_ids(
    step_file: Path,
    *,
    model_id: str,
    evaluator: str,
    budget: float | None = None,
) -> dict[str, dict]:
    """Map exp_id -> latest final row matching `(model_id, evaluator[, budget])`."""
    done: dict[str, dict] = {}
    for row in load_results(step_file, allow_stub=(evaluator == "stub")):
        if row.get("is_final") is not True or row.get("evaluator") != evaluator:
            continue
        if row.get("config", {}).get("model") != model_id:
            continue
        if budget is not None and abs(float(row.get("budget_frac", -1.0)) - budget) > 1e-9:
            continue
        eid = row.get("config", {}).get("meta", {}).get("exp_id")
        if eid:
            done[eid] = row
    return done


def find_uniform_fill_anchor(
    b11_1_path: Path, budget: float, model_id: str, *, allow_stub: bool = False
) -> tuple[LayerAlloc, str]:
    """Read the B11.1 uniform_fill validation pick for `(model_id, budget)` and return `(anchor, run_id)`."""
    matches = [
        r
        for r in load_results(b11_1_path, allow_stub=allow_stub)
        if r.get("method") == "uniform_fill"
        and r.get("split") == "val"
        and r.get("is_final") is True
        and abs(float(r.get("budget_frac", -1.0)) - budget) < 1e-9
        and r.get("config", {}).get("model") == model_id
    ]
    if not matches:
        raise SystemExit(
            f"No uniform_fill val pick for budget={budget} ({model_id}) in {b11_1_path}. "
            "Run --stage b11.1 first."
        )
    row = matches[-1]
    alloc0 = row["config"]["allocs"][0]
    return LayerAlloc(float(alloc0["weight_frac"]), float(alloc0["act_frac"])), row["run_id"]


def _run_cmd(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def run_b11_1(args: argparse.Namespace) -> None:
    spec = get_model_spec(args.model)
    step_file = Path(args.results_dir) / "B11.1.jsonl"
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    cache_path = work_dir / "eval_cache_b11.jsonl"

    if args.evaluator == "torch":
        index_path, scores_path, _, salience_path = calibration_paths(spec)
        if not (Path(index_path).exists() and Path(scores_path).exists() and Path(salience_path).exists()):
            _run_cmd(
                [
                    sys.executable,
                    "scripts/run_calibration.py",
                    "--model",
                    args.model,
                    "--device",
                    args.device,
                    "--batch-size",
                    str(args.batch_size),
                ]
            )
        calib_sha = json.loads(Path(index_path).read_text())["ids_sha256"]
        overlap_marker = work_dir / f"overlap_ok_{calib_sha[:16]}.txt"
        if not overlap_marker.exists():
            _run_cmd([sys.executable, "scripts/check_calibration_overlap.py", "--model", args.model])
            overlap_marker.write_text(f"{spec.hf_id} {calib_sha}\n")

        # Resume any missing FP16 splits cleanly without tripping duplicate-split guards.
        missing_fp16_non_test = [
            s for s in ("val_subset", "val") if fp16_reference(s, model_id=spec.hf_id) is None
        ]
        missing_fp16_test = fp16_reference("test", model_id=spec.hf_id) is None
        if missing_fp16_non_test or missing_fp16_test:
            cmd = [
                sys.executable,
                "scripts/run_baselines.py",
                "--method",
                "fp16",
                "--model",
                args.model,
                "--device",
                args.device,
                "--batch-size",
                str(args.batch_size),
                "--exp-id",
                "B11.1-01",
                "--splits",
                *missing_fp16_non_test,
            ]
            if missing_fp16_test:
                cmd.append("--include-test")
            _run_cmd(cmd)

        done_diag = {
            (r["method"], r["split"])
            for r in load_results(step_file, allow_stub=False)
            if r.get("config", {}).get("model") == spec.hf_id
        }
        for exp_id, meth in (
            ("B11.1-02", "uniform_w4a16"),
            ("B11.1-03", "uniform_w16a4"),
            ("B11.1-04", "uniform_w4a4"),
        ):
            missing = [s for s in ("val_subset", "val") if (meth, s) not in done_diag]
            if not missing:
                print(f"[skip] {exp_id} ({meth}) already in {step_file}")
                continue
            cmd = [
                sys.executable,
                "scripts/run_baselines.py",
                "--method",
                meth,
                "--model",
                args.model,
                "--device",
                args.device,
                "--batch-size",
                str(args.batch_size),
                "--out",
                str(step_file),
                "--exp-id",
                exp_id,
                "--splits",
                *missing,
            ]
            if step_file.exists():
                cmd += ["--match-env", str(step_file)]
            _run_cmd(cmd)

    ev = (
        get_evaluator(
            "torch",
            device=args.device,
            batch_size=args.batch_size,
            model=spec,
            offload_base=args.offload_base,
        )
        if args.evaluator == "torch"
        else get_evaluator("stub", spec=spec)
    )
    if args.evaluator == "torch" and step_file.exists():
        assert_env_matches(ev, load_results(step_file, allow_stub=False), str(step_file))

    sweeps: list[tuple[str, float]] = [("B11.1-05", args.budget)]
    if args.include_5pct_diag and abs(args.budget - 0.05) > 1e-9:
        sweeps.append(("B11.1-06", 0.05))

    for exp_id, budget in sweeps:
        done = _completed_exp_ids(step_file, model_id=spec.hf_id, evaluator=args.evaluator, budget=budget)
        if exp_id in done:
            print(f"[skip] {exp_id} (uniform_fill budget={budget}) already in {step_file}")
            continue
        out = run_search(
            ev,
            "uniform_fill",
            budget=budget,
            seed=0,
            min_act_frac=0.005,
            runs_path=Path(args.results_dir) / f"{exp_id}.trials.jsonl",
            cache_path=cache_path,
            final_out=step_file,
            final_split="val",
            exp_id=exp_id,
            notes=f"{exp_id}: uniform_fill budget={budget}",
        )
        a0 = out.final_rec.config["allocs"][0]
        print(
            f"[done] {exp_id} uniform_fill b={budget}: val ppl={out.final_rec.ppl:.4f} "
            f"pick=(w={a0['weight_frac']}, a={a0['act_frac']}) run_id={out.final_rec.run_id}"
        )


def run_b11_2(args: argparse.Namespace) -> None:
    spec = get_model_spec(args.model)
    b11_1 = Path(args.results_dir) / "B11.1.jsonl"
    step_file = Path(args.results_dir) / "B11.2.jsonl"
    work_dir = Path(args.work_dir)
    ckpt_dir = work_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cache_path = work_dir / "eval_cache_b11.jsonl"

    anchor, anchor_run_id = find_uniform_fill_anchor(
        b11_1, args.budget, spec.hf_id, allow_stub=(args.evaluator == "stub")
    )
    fine_w, fine_a = fine_grid_around(anchor)
    min_act_fine = min(fine_a)
    print(
        f"B11.2 anchor from {anchor_run_id} (b={args.budget}): "
        f"anchor={anchor}, fine_w={fine_w}, fine_a={fine_a}, min_act={min_act_fine}"
    )

    ev = (
        get_evaluator(
            "torch",
            device=args.device,
            batch_size=args.batch_size,
            model=spec,
            offload_base=args.offload_base,
        )
        if args.evaluator == "torch"
        else get_evaluator("stub", spec=spec)
    )
    if args.evaluator == "torch":
        assert_env_matches(ev, load_results(b11_1, allow_stub=False), str(b11_1))

    done = _completed_exp_ids(step_file, model_id=spec.hf_id, evaluator=args.evaluator, budget=args.budget)

    if "B11.2-01" not in done:
        out = run_search(
            ev,
            "static",
            budget=args.budget,
            seed=0,
            runs_path=Path(args.results_dir) / "B11.2-01.trials.jsonl",
            cache_path=cache_path,
            final_out=step_file,
            final_split="val",
            exp_id="B11.2-01",
            notes="B11.2-01: static saliency",
        )
        print(f"[done] B11.2-01 static: val ppl={out.final_rec.ppl:.4f} run_id={out.final_rec.run_id}")
    else:
        print(f"[skip] B11.2-01 already in {step_file}")

    if args.zero_shot_ckpt and "B11.2-02" not in done:
        out = run_search(
            ev,
            "rl_zero_shot",
            budget=args.budget,
            seed=0,
            min_act_frac=min_act_fine if args.zero_shot_mode == "anchored_fine" else 0.005,
            pace_cap=FROZEN_PACE_CAP,
            anchor=anchor if args.zero_shot_mode == "anchored_fine" else None,
            fine_weight_fracs=fine_w if args.zero_shot_mode == "anchored_fine" else None,
            fine_act_fracs=fine_a if args.zero_shot_mode == "anchored_fine" else None,
            zero_shot_ckpt=args.zero_shot_ckpt,
            zero_shot_mode=args.zero_shot_mode,
            zero_shot_source_run_id=args.zero_shot_source_run_id,
            runs_path=Path(args.results_dir) / "B11.2-02.trials.jsonl",
            cache_path=cache_path,
            final_out=step_file,
            final_split="val",
            exp_id="B11.2-02",
            notes=f"B11.2-02: zero-shot transfer probe (1 seed) from {Path(args.zero_shot_ckpt).name}",
        )
        print(f"[done] B11.2-02 rl_zero_shot: val ppl={out.final_rec.ppl:.4f} run_id={out.final_rec.run_id}")
    elif not args.zero_shot_ckpt:
        print("[skip] B11.2-02: pass --zero-shot-ckpt <path.zip> to run TinyLlama zero-shot transfer probe")
    else:
        print(f"[skip] B11.2-02 already in {step_file}")

    for idx, seed in enumerate(SEEDS, start=3):
        exp_id = f"B11.2-{idx:02d}"
        if exp_id in done:
            print(f"[skip] {exp_id} (rl_anchored_fine seed={seed}) already in {step_file}")
            continue
        out = run_search(
            ev,
            "rl_anchored_fine",
            budget=args.budget,
            seed=seed,
            episodes=args.max_episodes,
            max_unique_evals=args.n_evals,
            min_act_frac=min_act_fine,
            pace_cap=FROZEN_PACE_CAP,
            ppo_overrides=FROZEN_B8_PPO,
            anchor=anchor,
            fine_weight_fracs=fine_w,
            fine_act_fracs=fine_a,
            checkpoint_dir=ckpt_dir,
            runs_path=Path(args.results_dir) / f"{exp_id}.trials.jsonl",
            cache_path=cache_path,
            final_out=step_file,
            final_split="val",
            exp_id=exp_id,
            notes=f"{exp_id}: frozen B8 RL anchored on {anchor_run_id}, seed {seed}",
        )
        print(
            f"[done] {exp_id} rl seed={seed}: val ppl={out.final_rec.ppl:.4f} run_id={out.final_rec.run_id}"
        )

    for idx, seed in enumerate(SEEDS, start=6):
        exp_id = f"B11.2-{idx:02d}"
        if exp_id in done:
            print(f"[skip] {exp_id} (random_anchored_fine seed={seed}) already in {step_file}")
            continue
        out = run_search(
            ev,
            "random_anchored_fine",
            budget=args.budget,
            n=args.n_evals,
            seed=seed,
            min_act_frac=min_act_fine,
            pace_cap=FROZEN_PACE_CAP,
            anchor=anchor,
            fine_weight_fracs=fine_w,
            fine_act_fracs=fine_a,
            runs_path=Path(args.results_dir) / f"{exp_id}.trials.jsonl",
            cache_path=cache_path,
            final_out=step_file,
            final_split="val",
            exp_id=exp_id,
            notes=f"{exp_id}: matched random control anchored on {anchor_run_id}, seed {seed}",
        )
        print(
            f"[done] {exp_id} random seed={seed}: val ppl={out.final_rec.ppl:.4f} "
            f"run_id={out.final_rec.run_id}"
        )


def run_b11_3(args: argparse.Namespace) -> None:
    spec = get_model_spec(args.model)
    b11_1 = Path(args.results_dir) / "B11.1.jsonl"
    b11_2 = Path(args.results_dir) / "B11.2.jsonl"
    step_file = Path(args.results_dir) / "B11.3.jsonl"
    done = _completed_exp_ids(step_file, model_id=spec.hf_id, evaluator=args.evaluator)

    _, uf_run_id = find_uniform_fill_anchor(b11_1, args.budget, spec.hf_id, allow_stub=False)
    b11_1_rows = _completed_exp_ids(b11_1, model_id=spec.hf_id, evaluator=args.evaluator)
    b11_2_rows = _completed_exp_ids(b11_2, model_id=spec.hf_id, evaluator=args.evaluator, budget=args.budget)

    plan: list[tuple[str, str | None]] = [
        ("B11.3-01", uf_run_id),
        ("B11.3-02", b11_2_rows.get("B11.2-01", {}).get("run_id")),
        ("B11.3-03", b11_2_rows.get("B11.2-02", {}).get("run_id")),
        ("B11.3-04", b11_2_rows.get("B11.2-03", {}).get("run_id")),
        ("B11.3-05", b11_2_rows.get("B11.2-04", {}).get("run_id")),
        ("B11.3-06", b11_2_rows.get("B11.2-05", {}).get("run_id")),
        ("B11.3-07", b11_2_rows.get("B11.2-06", {}).get("run_id")),
        ("B11.3-08", b11_2_rows.get("B11.2-07", {}).get("run_id")),
        ("B11.3-09", b11_2_rows.get("B11.2-08", {}).get("run_id")),
        ("B11.3-10", b11_1_rows.get("B11.1-04", {}).get("run_id")),
    ]
    for exp_id, src_id in plan:
        if exp_id in done:
            print(f"[skip] {exp_id} already in {step_file}")
            continue
        if not src_id:
            print(f"[skip] {exp_id}: source validation row not found yet")
            continue
        cmd = [
            sys.executable,
            "scripts/score_test.py",
            "--run-id",
            src_id,
            "--exp-id",
            exp_id,
            "--results-dir",
            str(args.results_dir),
            "--out",
            str(step_file),
            "--device",
            args.device,
            "--batch-size",
            str(args.batch_size),
            "--match-env",
            str(b11_1),
        ]
        if args.offload_base:
            cmd.append("--offload-base")
        _run_cmd(cmd)

    if args.run_hellaswag:
        hs_cmd = [
            sys.executable,
            "scripts/run_hellaswag.py",
            "--model",
            args.model,
            "--budget",
            str(args.budget),
            "--device",
            args.device,
            "--batch-size",
            str(args.hellaswag_batch_size),
            "--step-files",
            str(b11_1),
            str(b11_2),
            "--out",
            str(Path(args.results_dir) / "B11.3_hellaswag.jsonl"),
        ]
        if args.offload_base:
            hs_cmd.append("--offload-base")
        if args.hellaswag_limit is not None:
            hs_cmd += ["--limit", str(args.hellaswag_limit)]
        _run_cmd(hs_cmd)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", required=True, choices=["b11.1", "b11.2", "b11.3"])
    p.add_argument("--model", default="qwen2.5-7b", help="target model (default: qwen2.5-7b)")
    p.add_argument("--budget", type=float, default=0.025, help="locked binding budget (default: 0.025)")
    p.add_argument(
        "--include-5pct-diag",
        action="store_true",
        help="also run the 5%% uniform_fill diagnostic (B11.1-06); never used to select the B11.2 budget",
    )
    p.add_argument("--evaluator", default="torch", choices=["stub", "torch"])
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=4, help="batch size (4 recommended for 7B on A100/L4)")
    p.add_argument(
        "--offload-base",
        action="store_true",
        help="keep base model in host RAM (recommended for 7B+ models)",
    )
    p.add_argument("--n-evals", type=int, default=300, help="unique val_subset evals for RL and random")
    p.add_argument("--max-episodes", type=int, default=400, help="episode cap for RL (--max-unique-evals)")
    p.add_argument("--zero-shot-ckpt", default=None, help="TinyLlama PPO .zip checkpoint for B11.2-02")
    p.add_argument("--zero-shot-mode", default="anchored_fine", choices=["anchored", "anchored_fine"])
    p.add_argument("--zero-shot-source-run-id", default=None, help="source TinyLlama run_id for provenance")
    p.add_argument("--run-hellaswag", action="store_true", help="also score B11.3 zero-shot HellaSwag")
    p.add_argument("--hellaswag-limit", type=int, default=None, help="optional HellaSwag question cap")
    p.add_argument("--hellaswag-batch-size", type=int, default=8, help="HellaSwag batch size for 7B")
    p.add_argument("--work-dir", default="b11_work", help="persistent cache & checkpoint directory")
    p.add_argument("--results-dir", default="results", help="directory for B11.*.jsonl step files")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.stage == "b11.1":
        run_b11_1(args)
    elif args.stage == "b11.2":
        run_b11_2(args)
    else:
        run_b11_3(args)


if __name__ == "__main__":
    main()
