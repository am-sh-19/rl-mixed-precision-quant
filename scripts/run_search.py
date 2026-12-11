"""Run one search method at one budget and log evaluated configs via SearchController.

python scripts/run_search.py --method static --budget 0.05 --evaluator stub
python scripts/run_search.py --method random --budget 0.10 --n 64 --seed 1 --evaluator torch
python scripts/run_search.py --method rl_joint --budget 0.05 --episodes 100 --write-final --evaluator torch
"""

from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path

from rlmpq.baselines.search import random_policy_search, random_search, static_saliency, uniform_fill_search
from rlmpq.config import QuantConfig
from rlmpq.eval.provenance import assert_env_matches, fp16_reference, out_path
from rlmpq.evaluator import Evaluator, get_evaluator
from rlmpq.results import RunRecord, load_results
from rlmpq.rl import train_ppo
from rlmpq.rl.controller import SearchController

SEARCH_METHODS = (
    "random",
    "rl_joint",
    "rl_weight_only",
    "rl_act_only",
    "rl_anchored",
    "random_anchored",
    "rl_anchored_fine",
    "random_anchored_fine",
    "uniform_fill",
)
METHODS = ("uniform_w4a4", "static", *SEARCH_METHODS)
EXP_ID = re.compile(r"[A-C]\d+\.\d+-\d{2}")  # task.step-run, registered in docs/EXPERIMENTS.md


@dataclass
class SearchOutcome:
    """Result bundle returned by `run_search`."""

    final_rec: RunRecord
    val_rec: RunRecord | None
    n_unique: int
    controller: SearchController


def preflight_torch(method: str, final_split: str, final_out: str | Path | None) -> None:
    """Fail fast before loading TinyLlama if required fp16 reference rows are missing."""
    needed = [final_split]
    if method in SEARCH_METHODS:
        for split in ("val_subset", "val"):
            if split not in needed:
                needed.append(split)
    elif final_split == "test" and final_out is not None and "val" not in needed:
        needed.append("val")

    missing = [split for split in needed if fp16_reference(split) is None]
    if missing:
        raise SystemExit(
            f"Missing fp16 reference row(s) in {out_path('fp16')} for {missing}. "
            "Run scripts/run_search.py from the repository root after logging fp16 baselines."
        )


def run_search(
    evaluator: Evaluator,
    method: str,
    budget: float = 0.05,
    *,
    n: int = 64,
    seed: int = 0,
    episodes: int = 100,
    max_unique_evals: int | None = None,
    top_k: int = 5,
    min_act_frac: float = 0.0,
    runs_path: str | Path = "results/runs.jsonl",
    cache_path: str | Path | None = None,
    final_out: str | Path | None = None,
    final_split: str = "val",
    checkpoint_dir: str | Path | None = None,
    force_test: bool = False,
    notes: str = "",
    ppo_overrides: dict | None = None,
    pace_cap: float | None = None,
    notches: int = 1,
    exp_id: str | None = None,
) -> SearchOutcome:
    """Execute one search/baseline method through `SearchController` and record final results."""
    if method in ("static", "uniform_w4a4", "rl_weight_only") and min_act_frac > 0.0:
        raise ValueError(f"{method} requires min_act_frac=0.0")
    if notches != 1 and not method.endswith("_anchored"):
        raise ValueError(f"--notches applies only to anchored methods (not _fine), not {method}")
    if exp_id is not None and not EXP_ID.fullmatch(exp_id):
        raise ValueError(f"experiment ID must look like B8.3-01 (task.step-run), got {exp_id!r}")

    controller = SearchController(
        evaluator=evaluator,
        method=method,
        budget_frac=budget,
        seed=seed,
        runs_path=runs_path,
        cache_path=cache_path,
        final_out=final_out,
    )
    if final_split == "test":
        controller.assert_can_record_test(force_test=force_test)

    is_rl = method.startswith("rl_")
    t0 = time.time()
    if method == "uniform_w4a4":
        cfg, trials = QuantConfig.uniform(budget), []
    elif method == "static":
        cfg, trials = static_saliency(controller.ev.salience(), budget), []
    elif method == "random":
        cfg, _, trials = random_search(
            controller.ev,
            budget,
            n,
            seed,
            on_eval=controller.record_trial,
            min_act_frac=min_act_frac,
        )
    elif method == "uniform_fill":
        cfg, _, trials = uniform_fill_search(
            controller.ev, budget, on_eval=controller.record_trial, min_act_frac=min_act_frac
        )
    elif method in ("random_anchored", "random_anchored_fine"):
        cfg, _, trials = random_policy_search(
            controller.ev,
            budget,
            n,
            seed,
            min_act_frac=min_act_frac,
            pace_cap=pace_cap,
            on_eval=controller.record_trial,
            notches=notches,
            mode=method.removeprefix("random_"),
        )
    elif is_rl:
        cfg, _, trials = train_ppo.train(
            controller.ev,
            budget,
            episodes=episodes,
            seed=seed,
            mode=method.removeprefix("rl_"),
            checkpoint_dir=checkpoint_dir,
            on_eval=controller.record_trial,
            max_unique_evals=max_unique_evals,
            min_act_frac=min_act_frac,
            ppo_overrides=ppo_overrides,
            pace_cap=pace_cap,
            notches=notches,
            exp_id=exp_id,
        )
        # Resumed PPO checkpoints load prior trials without calling on_eval; sync unique keys here.
        controller.unique_keys.update(c.key() for c, _ in trials)
    else:
        raise ValueError(f"Unknown method {method!r}")
    wall = time.time() - t0
    n_unique = max(len(controller.unique_keys), 1)

    if method in SEARCH_METHODS:
        # Avoid val post-selection bias when val is the reported split: pick strictly by val_subset
        # (top_k=1) for final_split="val", reserving top-k val promotion for selecting the single
        # config evaluated once on held-out test.
        effective_top_k = 1 if final_split == "val" else top_k
        selected_cfg, val_res, _ = controller.promote_top_k(trials, split="val", top_k=effective_top_k)
        # The search's own pick, on val_subset: compare settings across runs on this, never on val.
        meta = {
            **selected_cfg.meta,
            "min_act_frac": float(min_act_frac),
            "best_val_subset_ppl": float(min(r.ppl for _, r in trials)),
        }
        if is_rl:
            meta["n_episodes"] = len(trials)
            if ppo_overrides:
                meta["ppo_overrides"] = dict(ppo_overrides)
        if pace_cap is not None and (is_rl or method.startswith("random_anchored")):
            meta["pace_cap"] = float(pace_cap)
        if "anchored" in method:
            meta["notches"] = int(notches)
        selected_cfg = replace(selected_cfg, meta=meta)
    else:
        selected_cfg = cfg
        val_res = (
            controller.ev.evaluate(selected_cfg, split="val")
            if (final_split == "val" or final_out is not None)
            else None
        )

    if exp_id is not None:
        selected_cfg = replace(selected_cfg, meta={**selected_cfg.meta, "exp_id": exp_id})

    val_rec: RunRecord | None = None
    if final_split == "val":
        assert val_res is not None
        final_rec = controller.record_final(
            selected_cfg,
            val_res,
            split="val",
            n_configs_evaluated=n_unique,
            search_wall_s=wall,
            notes=notes,
            force_test=force_test,
        )
        val_rec = final_rec
    else:
        if val_res is not None and final_out is not None:
            val_rec = controller.record_final(
                selected_cfg,
                val_res,
                split="val",
                n_configs_evaluated=n_unique,
                search_wall_s=wall,
                notes=notes,
                is_final=False,
            )
        test_res = controller.ev.evaluate(selected_cfg, split="test")
        final_rec = controller.record_final(
            selected_cfg,
            test_res,
            split="test",
            n_configs_evaluated=n_unique,
            search_wall_s=wall,
            notes=notes,
            force_test=force_test,
        )

    return SearchOutcome(final_rec=final_rec, val_rec=val_rec, n_unique=n_unique, controller=controller)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--budget", type=float, default=0.05)
    p.add_argument("--evaluator", default="stub", choices=["stub", "torch"])
    p.add_argument("--device", default="cuda", help="torch evaluator only")
    p.add_argument("--n", type=int, default=64, help="configs to evaluate (random)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results/runs.jsonl")
    p.add_argument(
        "--final-split",
        default="val",
        choices=["val", "test"],
        help="split for the selected config. Use test only for final numbers.",
    )
    p.add_argument("--episodes", type=int, default=100, help="training episodes (rl_*)")
    p.add_argument("--max-unique-evals", type=int, default=None, help="stop rl_* after N unique val_subset")
    p.add_argument("--top-k", type=int, default=5, help="top unique val_subset configs promoted to val")
    p.add_argument("--min-act-frac", type=float, default=0.0, help="minimum per-layer activation fraction")
    p.add_argument("--cache", default=None, help="persistent JSONL evaluation cache path")
    p.add_argument("--final-out", default=None, help="explicit JSONL path for is_final=True row")
    p.add_argument(
        "--write-final",
        action="store_true",
        help="write final row to results/final_<method>.jsonl (refused for stub)",
    )
    p.add_argument("--checkpoint-dir", default=None, help="PPO checkpoint directory (rl_*)")
    p.add_argument("--lr", type=float, default=None, help="PPO learning rate (rl_*; default 5e-4)")
    p.add_argument("--ent-coef", type=float, default=None, help="PPO entropy bonus (rl_*; default 0.01)")
    p.add_argument("--n-epochs", type=int, default=None, help="PPO epochs per update (rl_*; default 6)")
    p.add_argument("--update-episodes", type=int, default=None, help="episodes per PPO update (default 2)")
    p.add_argument("--pace-cap", type=float, default=None, help="block spend cap, x even share (anchored: 2)")
    p.add_argument(
        "--notches", type=int, default=1, help="max grid steps each block moves from the uniform split"
    )
    p.add_argument("--batch-size", type=int, default=8, help="batch size forwarded to TorchEvaluator")
    p.add_argument("--scores-path", default=None, help="channel scores npz forwarded to TorchEvaluator")
    p.add_argument("--force-test", action="store_true", help="override duplicate test split guard")
    p.add_argument("--match-env", default=None, help="step file whose GPU, batch, versions to match")
    p.add_argument(
        "--exp-id",
        default=None,
        help="run ID in docs/EXPERIMENTS.md, e.g. B8.3-01 (--write-final: results/B8.3.jsonl)",
    )
    p.add_argument("--notes", default="", help="free-form notes stored on final RunRecord")
    return p


def main(argv: list[str] | None = None) -> None:
    p = build_parser()
    a = p.parse_args(argv)

    final_out = a.final_out
    if a.write_final:
        if a.evaluator == "stub":
            p.error("--write-final refuses evaluator='stub' so results/final_*.jsonl stays real-only")
        if final_out is None:
            final_out = (
                f"results/{a.exp_id.split('-')[0]}.jsonl" if a.exp_id else f"results/final_{a.method}.jsonl"
            )

    if a.evaluator == "torch":
        preflight_torch(a.method, a.final_split, final_out)
        ev_kwargs: dict = {"device": a.device, "batch_size": a.batch_size}
        if a.scores_path is not None:
            ev_kwargs["scores_path"] = a.scores_path
        ev = get_evaluator("torch", **ev_kwargs)
    else:
        ev = get_evaluator("stub")
    if a.match_env:  # before any evaluation, so a drifted VM spends nothing
        assert_env_matches(ev, load_results(a.match_env, allow_stub=True), a.match_env)

    outcome = run_search(
        ev,
        a.method,
        a.budget,
        n=a.n,
        seed=a.seed,
        episodes=a.episodes,
        max_unique_evals=a.max_unique_evals,
        top_k=a.top_k,
        min_act_frac=a.min_act_frac,
        runs_path=a.out,
        cache_path=a.cache,
        final_out=final_out,
        final_split=a.final_split,
        checkpoint_dir=a.checkpoint_dir,
        force_test=a.force_test,
        notes=a.notes,
        ppo_overrides={
            k: v
            for k, v in {
                "learning_rate": a.lr,
                "ent_coef": a.ent_coef,
                "n_epochs": a.n_epochs,
                "update_episodes": a.update_episodes,
            }.items()
            if v is not None
        }
        or None,
        pace_cap=a.pace_cap,
        notches=a.notches,
        exp_id=a.exp_id,
    )
    rec = outcome.final_rec
    print(
        f"{a.method} budget={a.budget} {a.final_split} ppl={rec.ppl:.2f} "
        f"exceptions={rec.exception_bytes / 2**20:.1f} MiB evaluator={ev.name}"
    )


if __name__ == "__main__":
    main()
