"""Turnkey resumable Colab T4 runner for B6 (early poster results at 5% budget).

Colab T4:
    python scripts/run_b6_colab.py --work-dir /content/drive/MyDrive/rlmpq_b6 --episodes 100 --seeds 0
    python scripts/run_b6_colab.py --work-dir /content/drive/MyDrive/rlmpq_b6 --seeds 0 1 2 --ablations

Local stub smoke / dry-run:
    python scripts/run_b6_colab.py --dry-run
    python scripts/run_b6_colab.py --evaluator stub --episodes 4 --work-dir /tmp/b6_stub
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

from rlmpq.eval.provenance import fp16_reference, out_path, row_env
from rlmpq.evaluator import Evaluator, get_evaluator
from rlmpq.results import latest_row, load_results

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import make_figures  # noqa: E402
import run_search  # noqa: E402

MIB = 2**20
EXPECTED_GPU = "Tesla T4"
EXPECTED_BATCH_SIZE = 8


def preflight(args: argparse.Namespace) -> None:
    """Verify fp16 references, RL imports, and environment parity before loading the model."""
    required_splits = ["val_subset", "val"] + (["test"] if args.include_test else [])
    missing = [split for split in required_splits if fp16_reference(split) is None]
    if missing:
        raise SystemExit(
            f"Missing fp16 reference row(s) in {out_path('fp16')} for {missing}. "
            "Run from the repository root after logging fp16 baselines."
        )

    try:
        import sb3_contrib  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "sb3_contrib is required for RL training; install extras with: pip install -e '.[rl]'"
        ) from exc

    if args.batch_size != EXPECTED_BATCH_SIZE:
        print(
            f"WARNING: batch_size={args.batch_size} != {EXPECTED_BATCH_SIZE} "
            "(results/final_joint_grid.jsonl used batch_size=8; make_figures.py refuses mixed environments).",
            file=sys.stderr,
        )

    if args.device.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            raise SystemExit(
                f"CUDA device {args.device!r} requested, but torch.cuda.is_available() is False."
            )
        gpu_name = torch.cuda.get_device_name(torch.device(args.device))
        if gpu_name != EXPECTED_GPU:
            print(
                f"WARNING: GPU is {gpu_name!r} != {EXPECTED_GPU!r} "
                "(results/final_joint_grid.jsonl used Tesla T4; make_figures.py refuses mixed environments).",
                file=sys.stderr,
            )
    else:
        print(
            f"WARNING: device={args.device!r} is not {EXPECTED_GPU!r} "
            "(results/final_joint_grid.jsonl used Tesla T4).",
            file=sys.stderr,
        )


def _final_dir(args: argparse.Namespace) -> Path:
    return Path("results") if args.evaluator == "torch" else Path(args.work_dir)


def _find_completed(
    final_path: Path,
    evaluator: Evaluator,
    method: str,
    budget: float,
    seed: int,
    final_split: str,
    *,
    episodes: int,
    max_unique_evals: int | None,
    expected_n: int | None = None,
    min_act_frac: float = 0.0,
) -> tuple[dict, dict] | None:
    """Return `(val_row, final_row)` if this run is already finished in `final_path`."""
    rows = load_results(final_path, allow_stub=(evaluator.name == "stub"))
    matching = [
        r
        for r in rows
        if r.get("method") == method
        and r.get("budget_frac") == budget
        and r.get("seed") == seed
        and r.get("evaluator") == evaluator.name
    ]
    if method in ("random", "rl_joint", "rl_act_only"):
        matching = [
            r
            for r in matching
            if float(((r.get("config") or {}).get("meta") or {}).get("min_act_frac", 0.0))
            == float(min_act_frac)
        ]
    if evaluator.name == "torch":
        expected_env = (evaluator.env.get("gpu"), evaluator.batch_size, evaluator.env.get("torch"))
        calib_sha = getattr(evaluator, "calibration_sha", None)
        matching = [
            r
            for r in matching
            if row_env(r) == expected_env
            and r.get("config", {}).get("meta", {}).get("calibration_ids_sha256") == calib_sha
        ]

    final_row = latest_row(matching, split=final_split, is_final=True)
    if final_row is None:
        return None

    if method.startswith("rl_"):
        done_episodes = final_row.get("config", {}).get("meta", {}).get("n_episodes", 0)
        done_unique = final_row.get("n_configs_evaluated") or 0
        reached_cap = max_unique_evals is not None and done_unique >= max_unique_evals
        if done_episodes < episodes and not reached_cap:
            return None

    if expected_n is not None and final_row.get("n_configs_evaluated") != expected_n:
        return None

    if final_split == "val":
        return final_row, final_row

    val_row = latest_row(matching, split="val", is_final=True)
    if val_row is None:
        key = final_row.get("config", {}).get("meta", {}).get("cfg_key")
        if key is not None:
            val_matches = [
                r
                for r in matching
                if r.get("split") == "val" and r.get("config", {}).get("meta", {}).get("cfg_key") == key
            ]
            val_row = latest_row(val_matches)
    if val_row is None:
        return None
    return val_row, final_row


def _run_or_resume(
    evaluator: Evaluator,
    *,
    method: str,
    budget: float,
    seed: int,
    episodes: int,
    max_unique_evals: int | None,
    top_k: int,
    n: int,
    work_dir: Path,
    final_dir: Path,
    final_split: str,
    force_test: bool,
    expected_n: int | None = None,
    min_act_frac: float = 0.0,
) -> tuple[dict, dict, int]:
    """Run `method` via `run_search.run_search`, or return cached `(val_row, final_row, n_unique)`."""
    final_path = final_dir / f"final_{method}.jsonl"
    method_min_act = 0.0 if method in ("static", "rl_weight_only") else float(min_act_frac)
    if not force_test:
        completed = _find_completed(
            final_path,
            evaluator,
            method,
            budget,
            seed,
            final_split,
            episodes=episodes,
            max_unique_evals=max_unique_evals,
            expected_n=expected_n,
            min_act_frac=method_min_act,
        )
        if completed is not None:
            val_row, final_row = completed
            n_unique = int(final_row.get("n_configs_evaluated") or 1)
            print(
                f"[resume] skipping {method} seed={seed} ({final_split} ppl={final_row['ppl']:.2f}, "
                f"run_id={final_row['run_id']})",
                flush=True,
            )
            return val_row, final_row, n_unique

    outcome = run_search.run_search(
        evaluator,
        method,
        budget,
        n=n,
        seed=seed,
        episodes=episodes,
        max_unique_evals=max_unique_evals,
        top_k=top_k,
        min_act_frac=method_min_act,
        runs_path=work_dir / "runs.jsonl",
        cache_path=work_dir / "eval_cache.jsonl",
        final_out=final_path,
        final_split=final_split,
        checkpoint_dir=work_dir / "checkpoints",
        force_test=force_test,
        notes=f"b6_colab budget={budget} min_act_frac={method_min_act}",
    )
    final_row = asdict(outcome.final_rec)
    val_row = asdict(outcome.val_rec) if outcome.val_rec is not None else final_row
    print(
        f"[done] {method} seed={seed} {final_split} ppl={final_row['ppl']:.2f} "
        f"exceptions={final_row['exception_bytes'] / MIB:.1f} MiB "
        f"n_unique={outcome.n_unique} wall={final_row['search_wall_s']:.1f}s "
        f"run_id={final_row['run_id']}",
        flush=True,
    )
    return val_row, final_row, outcome.n_unique


def print_dry_run(args: argparse.Namespace) -> None:
    """Print planned B6 steps and paths without instantiating an evaluator or running search."""
    work_dir = Path(args.work_dir)
    final_dir = _final_dir(args)
    final_split = "test" if args.include_test else "val"
    print(
        f"Dry run: evaluator={args.evaluator} budget={args.budget} episodes={args.episodes} "
        f"seeds={args.seeds} top_k={args.top_k} min_act_frac={args.min_act_frac} "
        f"batch_size={args.batch_size} device={args.device} final_split={final_split}"
    )
    print(f"  work_dir:       {work_dir}")
    print(f"  cache_path:     {work_dir / 'eval_cache.jsonl'}")
    print(f"  runs_path:      {work_dir / 'runs.jsonl'}")
    print(f"  checkpoint_dir: {work_dir / 'checkpoints'}")
    print(f"  final_dir:      {final_dir}")
    steps: list[str] = []
    if args.evaluator == "torch" and not args.skip_preflight:
        steps.append("1. Preflight: verify fp16 references, sb3_contrib import, Tesla T4 GPU, batch_size=8")
    else:
        steps.append("1. Preflight: skipped")
    steps.append(f"2. Init {args.evaluator} evaluator once + shared cache {work_dir / 'eval_cache.jsonl'}")
    steps.append(f"3. Run static (seed=0, min_act_frac=0.0) -> {final_dir / 'final_static.jsonl'}")
    for seed in args.seeds:
        steps.append(
            f"4. Run rl_joint (seed={seed}, episodes={args.episodes}, top_k={args.top_k}, "
            f"min_act_frac={args.min_act_frac}) -> {final_dir / 'final_rl_joint.jsonl'}"
        )
    for seed in args.seeds:
        steps.append(
            f"5. Run random (seed={seed}, n=matched rl_joint unique evals, top_k={args.top_k}, "
            f"min_act_frac={args.min_act_frac}) -> {final_dir / 'final_random.jsonl'}"
        )
    if args.ablations:
        for method in ("rl_weight_only", "rl_act_only"):
            method_min_act = 0.0 if method == "rl_weight_only" else args.min_act_frac
            for seed in args.seeds:
                steps.append(
                    f"5b. Run {method} (seed={seed}, episodes={args.episodes}, top_k={args.top_k}, "
                    f"min_act_frac={method_min_act}) -> {final_dir / f'final_{method}.jsonl'}"
                )
    steps.append("6. Print summary table (method, seed, val ppl, MiB, n_configs_evaluated, wall_s, run_id)")
    if not args.skip_figures and args.evaluator != "stub":
        steps.append("7. Run scripts/make_figures.py main([]) to verify env parity and write F1-F4")
    else:
        steps.append("7. Figures: skipped")
    for step in steps:
        print(f"  {step}")


def print_summary(entries: list[tuple[dict, dict]], include_test: bool) -> None:
    """Print a clean summary table for all evaluated methods and seeds."""
    header = (
        f"{'method':16} {'seed':>4} {'val_ppl':>9} {'exc_mib':>9} {'n_unique':>8} {'wall_s':>8} {'run_id':>8}"
    )
    if include_test:
        header += f" {'test_ppl':>9} {'test_id':>8}"
    print("\n" + header)
    print("-" * len(header))
    for val_row, final_row in entries:
        wall = val_row.get("search_wall_s")
        wall_str = f"{wall:.1f}" if wall is not None else "-"
        n_cfg = val_row.get("n_configs_evaluated")
        n_str = str(n_cfg) if n_cfg is not None else "-"
        line = (
            f"{val_row['method']:16} {val_row['seed']:>4} {val_row['ppl']:>9.2f} "
            f"{val_row['exception_bytes'] / MIB:>9.1f} {n_str:>8} {wall_str:>8} {val_row['run_id']:>8}"
        )
        if include_test:
            line += f" {final_row['ppl']:>9.2f} {final_row['run_id']:>8}"
        print(line)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--budget", type=float, default=0.05)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument(
        "--work-dir",
        default="results/b6_work",
        help="persistent workspace for cache, runs.jsonl, and PPO checkpoints",
    )
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--evaluator", default="torch", choices=["torch", "stub"])
    p.add_argument("--skip-preflight", action="store_true")
    p.add_argument("--skip-figures", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="print planned steps and exit")
    p.add_argument("--include-test", action="store_true", help="also evaluate top val config once on test")
    p.add_argument("--ablations", action="store_true", help="also run rl_weight_only and rl_act_only")
    p.add_argument("--force-test", action="store_true", help="override duplicate test split guard")
    p.add_argument("--scores-path", default=None, help="optional channel scores npz for TorchEvaluator")
    p.add_argument("--max-unique-evals", type=int, default=None, help="optional unique eval cap for rl_*")
    p.add_argument(
        "--min-act-frac",
        type=float,
        default=0.005,
        help="minimum per-layer activation fraction for Option B (rl_joint, random, rl_act_only)",
    )
    return p


def main(argv: list[str] | None = None) -> list[tuple[dict, dict]]:
    args = build_parser().parse_args(argv)
    if args.dry_run:
        print_dry_run(args)
        return []

    if args.evaluator == "torch" and not args.skip_preflight:
        preflight(args)

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    final_dir = _final_dir(args)
    final_split = "test" if args.include_test else "val"

    if args.evaluator == "torch":
        ev_kwargs: dict = {"device": args.device, "batch_size": args.batch_size}
        if args.scores_path is not None:
            ev_kwargs["scores_path"] = args.scores_path
        evaluator = get_evaluator("torch", **ev_kwargs)
    else:
        evaluator = get_evaluator("stub")

    common = {
        "budget": args.budget,
        "episodes": args.episodes,
        "max_unique_evals": args.max_unique_evals,
        "top_k": args.top_k,
        "work_dir": work_dir,
        "final_dir": final_dir,
        "final_split": final_split,
        "force_test": args.force_test,
    }

    summary: list[tuple[dict, dict]] = []
    val_row, final_row, _ = _run_or_resume(
        evaluator, method="static", seed=0, n=1, min_act_frac=0.0, **common
    )
    summary.append((val_row, final_row))

    n_unique_by_seed: dict[int, int] = {}
    for seed in args.seeds:
        val_row, final_row, n_unique = _run_or_resume(
            evaluator,
            method="rl_joint",
            seed=seed,
            n=args.episodes,
            min_act_frac=args.min_act_frac,
            **common,
        )
        n_unique_by_seed[seed] = n_unique
        summary.append((val_row, final_row))

    for seed in args.seeds:
        matched_n = n_unique_by_seed[seed]
        val_row, final_row, _ = _run_or_resume(
            evaluator,
            method="random",
            seed=seed,
            n=matched_n,
            expected_n=matched_n,
            min_act_frac=args.min_act_frac,
            **common,
        )
        summary.append((val_row, final_row))

    if args.ablations:
        for method in ("rl_weight_only", "rl_act_only"):
            method_min_act = 0.0 if method == "rl_weight_only" else args.min_act_frac
            for seed in args.seeds:
                matched_cap = n_unique_by_seed[seed]
                cap = (
                    min(args.max_unique_evals, matched_cap)
                    if args.max_unique_evals is not None
                    else matched_cap
                )
                ablation_common = {**common, "max_unique_evals": cap}
                val_row, final_row, _ = _run_or_resume(
                    evaluator,
                    method=method,
                    seed=seed,
                    n=args.episodes,
                    min_act_frac=method_min_act,
                    **ablation_common,
                )
                summary.append((val_row, final_row))

    print_summary(summary, include_test=args.include_test)

    if not args.skip_figures and args.evaluator != "stub":
        make_figures.main([])

    return summary


if __name__ == "__main__":
    main()
