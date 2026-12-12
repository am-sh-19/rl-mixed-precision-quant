"""Deterministic search controller and disk-backed evaluation cache (task B5)."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from ..config import TINYLLAMA, QuantConfig
from ..evaluator import EvalResult, Evaluator, SalienceStats
from ..results import RunRecord, load_results, log_result

_TRANSIENT_ERRORS = (RuntimeError, OSError, TimeoutError)
_FATAL_ERRORS = (AssertionError, ValueError, TypeError, KeyboardInterrupt)


def _same_path(a: str | Path | None, b: str | Path | None) -> bool:
    if a is None or b is None:
        return False
    return Path(a).resolve() == Path(b).resolve()


def _config_key_from_dict(cfg_dict: dict) -> str:
    try:
        return QuantConfig.from_dict(cfg_dict).key()
    except ValueError:
        d = {k: v for k, v in cfg_dict.items() if k not in ("meta", "budget_frac")}
        return hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:12]


def _evaluator_signature(evaluator: Evaluator) -> tuple[tuple, str | None]:
    if evaluator.name == "torch":
        env = getattr(evaluator, "env", None) or {}
        env_sig = (
            env.get("gpu"),
            getattr(evaluator, "batch_size", None),
            env.get("torch"),
            env.get("transformers"),
            env.get("datasets"),
            env.get("python"),
            env.get("model_revision"),
        )
        calib_sha = getattr(evaluator, "calibration_sha", None)
        return env_sig, calib_sha
    return (None, None, None, None, None, None, None), None


def _row_signature(row: dict) -> tuple[tuple, str | None]:
    if row.get("evaluator") == "torch":
        meta = row.get("config", {}).get("meta", {})
        env_sig = (
            meta.get("gpu"),
            meta.get("batch_size"),
            meta.get("torch"),
            meta.get("transformers"),
            meta.get("datasets"),
            meta.get("python"),
            meta.get("model_revision"),
        )
        calib_sha = meta.get("calibration_ids_sha256")
        return env_sig, calib_sha
    return (None, None, None, None, None, None, None), None


# Settings of the run that wrote a row, not of the evaluation: a cache hit must not copy them to another run.
_RUN_META_KEYS = (
    "method",
    "seed",
    "n_episodes",
    "min_act_frac",
    "pace_cap",
    "ppo_overrides",
    "notches",
    "anchor_radius",  # earlier name of notches, in rows from before the rename
    "anchor",
    "fine_weight_fracs",
    "fine_act_fracs",
    "zero_shot_checkpoint",
    "zero_shot_mode",
    "zero_shot_source_run_id",
    "exp_id",
    "best_val_subset_ppl",
)


def _result_from_row(row: dict) -> EvalResult:
    meta = row.get("config", {}).get("meta", {})
    extra = {k: v for k, v in meta.items() if k not in _RUN_META_KEYS}
    return EvalResult(
        ppl=float(row["ppl"]),
        exception_bytes=float(row["exception_bytes"]),
        latency_ms=row.get("latency_ms"),
        peak_mem_bytes=row.get("peak_mem_bytes"),
        extra=extra,
    )


def build_record(
    method: str,
    ev_name: str,
    budget_frac: float,
    seed: int,
    cfg: QuantConfig,
    res: EvalResult,
    split: str,
    **kw,
) -> RunRecord:
    """Build a RunRecord, merging `res.extra` into `config['meta']` without mutating `cfg.meta`."""
    config = cfg.to_dict()
    config["meta"] = {**config["meta"], **res.extra}
    return RunRecord(
        method=method,
        evaluator=ev_name,
        budget_frac=budget_frac,
        seed=seed,
        split=split,
        ppl=res.ppl,
        exception_bytes=res.exception_bytes,
        latency_ms=res.latency_ms,
        peak_mem_bytes=res.peak_mem_bytes,
        config=config,
        **kw,
    )


class CachedEvaluator:
    """Evaluator wrapper with disk-backed JSONL caching and transient-error retries."""

    def __init__(
        self,
        evaluator: Evaluator,
        cache_path: str | Path | None = None,
        max_retries: int = 2,
        method: str = "cache",
        seed: int = 0,
    ) -> None:
        self.evaluator = evaluator
        self.name: str = evaluator.name
        self.spec = getattr(evaluator, "spec", TINYLLAMA)
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.max_retries = max_retries
        self.method = method
        self.seed = seed

        self.cache_hits: int = 0
        self.fresh_evals: int = 0
        self.seen_val_subset_keys: set[str] = set()

        self._env_sig, self._calib_sha = _evaluator_signature(evaluator)
        self._cache: dict[tuple, EvalResult] = {}
        self._disk_records: set[tuple[str, str, str, float, int]] = set()
        self._load_cache()

    def _cache_key(self, cfg_key: str, split: str) -> tuple:
        return (cfg_key, split, self.name, self._env_sig, self._calib_sha)

    def _load_cache(self) -> None:
        if self.cache_path is None:
            return
        rows = load_results(self.cache_path, allow_stub=True)
        for row in rows:
            cfg_dict = row.get("config")
            split = row.get("split")
            ev_name = row.get("evaluator")
            if not isinstance(cfg_dict, dict) or not split or not ev_name:
                continue
            cfg_key = _config_key_from_dict(cfg_dict)
            env_sig, calib_sha = _row_signature(row)
            key = (cfg_key, split, ev_name, env_sig, calib_sha)
            self._cache[key] = _result_from_row(row)
            if ev_name == self.name and env_sig == self._env_sig and calib_sha == self._calib_sha:
                self._disk_records.add(
                    (
                        cfg_key,
                        split,
                        str(row.get("method", "")),
                        float(row.get("budget_frac", 0.0)),
                        int(row.get("seed") or 0),
                    )
                )

    def has_disk_record(self, cfg_key: str, split: str, method: str, budget_frac: float, seed: int) -> bool:
        return (cfg_key, split, method, float(budget_frac), int(seed)) in self._disk_records

    def salience(self) -> SalienceStats:
        return self.evaluator.salience()

    def _evaluate_with_retry(self, cfg: QuantConfig, split: str) -> EvalResult:
        for attempt in range(self.max_retries + 1):
            try:
                return self.evaluator.evaluate(cfg, split=split)
            except _FATAL_ERRORS:
                raise
            except _TRANSIENT_ERRORS:
                if attempt >= self.max_retries:
                    raise
                time.sleep(0.5 * (2**attempt))
        raise RuntimeError("unreachable")  # pragma: no cover

    def evaluate(self, cfg: QuantConfig, split: str = "val_subset") -> EvalResult:
        cfg_key = cfg.key()
        key = self._cache_key(cfg_key, split)
        if key in self._cache:
            self.cache_hits += 1
            if split == "val_subset":
                self.seen_val_subset_keys.add(cfg_key)
            return self._cache[key]

        res = self._evaluate_with_retry(cfg, split)
        self.fresh_evals += 1
        self._cache[key] = res
        if split == "val_subset":
            self.seen_val_subset_keys.add(cfg_key)

        if self.cache_path is not None:
            method = self.method if self.method != "cache" else cfg.meta.get("method", self.method)
            seed = self.seed if self.method != "cache" else int(cfg.meta.get("seed") or self.seed)
            rec = build_record(
                method=method,
                ev_name=self.name,
                budget_frac=cfg.budget_frac,
                seed=seed,
                cfg=cfg,
                res=res,
                split=split,
                is_final=False,
            )
            log_result(rec, self.cache_path)
            self._disk_records.add((cfg_key, split, method, float(cfg.budget_frac), seed))
        return res


class SearchController:
    """Coordinates search evaluation caching, trial streaming, promotion, and final logging."""

    def __init__(
        self,
        evaluator: Evaluator,
        method: str,
        budget_frac: float,
        seed: int = 0,
        runs_path: str | Path = "results/runs.jsonl",
        cache_path: str | Path | None = None,
        final_out: str | Path | None = None,
        max_retries: int = 2,
    ) -> None:
        self.method = method
        self.budget_frac = budget_frac
        self.seed = seed
        self.runs_path = Path(runs_path)
        self.cache_path = Path(cache_path) if cache_path is not None else None
        self.final_out = Path(final_out) if final_out is not None else None
        self.spec = getattr(evaluator, "spec", TINYLLAMA)
        self.ev = CachedEvaluator(
            evaluator,
            cache_path=self.cache_path,
            max_retries=max_retries,
            method=method,
            seed=seed,
        )
        self.trials: list[tuple[QuantConfig, EvalResult]] = []
        self.unique_keys: set[str] = set()

    def _stream_trial_row(self, cfg: QuantConfig, res: EvalResult, split: str) -> RunRecord:
        rec = build_record(
            method=self.method,
            ev_name=self.ev.name,
            budget_frac=self.budget_frac,
            seed=self.seed,
            cfg=cfg,
            res=res,
            split=split,
            is_final=False,
        )
        same_file = _same_path(self.runs_path, self.cache_path)
        already_in_same_file = same_file and self.ev.has_disk_record(
            cfg.key(), split, self.method, self.budget_frac, self.seed
        )
        if not already_in_same_file:
            log_result(rec, self.runs_path)
            if same_file:
                self.ev._disk_records.add(
                    (cfg.key(), split, self.method, float(self.budget_frac), int(self.seed))
                )
        return rec

    def record_trial(self, cfg: QuantConfig, res: EvalResult, split: str = "val_subset") -> RunRecord:
        self.trials.append((cfg, res))
        self.unique_keys.add(cfg.key())
        return self._stream_trial_row(cfg, res, split)

    def promote_top_k(
        self,
        trials: list[tuple[QuantConfig, EvalResult]],
        split: str = "val",
        top_k: int = 5,
    ) -> tuple[QuantConfig, EvalResult, list[tuple[QuantConfig, EvalResult]]]:
        if not trials:
            raise ValueError("trials must not be empty")
        best_by_key: dict[str, tuple[QuantConfig, EvalResult]] = {}
        for cfg, res in trials:
            key = cfg.key()
            if key not in best_by_key or res.ppl < best_by_key[key][1].ppl:
                best_by_key[key] = (cfg, res)
        ranked = sorted(best_by_key.values(), key=lambda t: t[1].ppl)
        candidates = ranked[: min(top_k, len(ranked))]

        promoted: list[tuple[QuantConfig, EvalResult]] = []
        for cfg, _ in candidates:
            res = self.ev.evaluate(cfg, split=split)
            promoted.append((cfg, res))
            self._stream_trial_row(cfg, res, split)

        best_cfg, best_res = min(promoted, key=lambda t: t[1].ppl)
        return best_cfg, best_res, promoted

    def _has_test_row(self, path: Path) -> bool:
        for row in load_results(path, allow_stub=True):
            row_model = row.get("config", {}).get("model")
            if row_model is not None and row_model != self.spec.hf_id:
                continue
            if (
                row.get("is_final") is True
                and row.get("split") == "test"
                and row.get("method") == self.method
                and row.get("budget_frac") == self.budget_frac
                and row.get("seed") == self.seed
            ):
                return True
        return False

    def assert_can_record_test(self, force_test: bool = False) -> None:
        """Fail fast before running search or held-out test eval if a final test row already exists for this
        (method, budget, seed) in the run log, the output file, or any other JSONL beside either of them
        (e.g. every results/*.jsonl), so a new step or output file cannot score test a second time."""
        if force_test:
            return
        paths = [self.runs_path] + ([self.final_out] if self.final_out is not None else [])
        for folder in {p.parent for p in paths}:
            paths += sorted(folder.glob("*.jsonl"))
        seen: set[Path] = set()
        for path in paths:
            key = path.resolve()
            if key in seen or not path.exists():
                continue
            seen.add(key)
            if self._has_test_row(path):
                raise RuntimeError(
                    f"test split already recorded in {path} for "
                    f"({self.method}, {self.budget_frac}, {self.seed}); pass force_test=True to override"
                )

    def record_final(
        self,
        cfg: QuantConfig,
        res: EvalResult,
        split: str,
        n_configs_evaluated: int,
        search_wall_s: float,
        notes: str = "",
        force_test: bool = False,
        is_final: bool = True,
    ) -> RunRecord:
        if split == "test" and is_final:
            self.assert_can_record_test(force_test=force_test)

        rec = build_record(
            method=self.method,
            ev_name=self.ev.name,
            budget_frac=self.budget_frac,
            seed=self.seed,
            cfg=cfg,
            res=res,
            split=split,
            n_configs_evaluated=n_configs_evaluated,
            search_wall_s=search_wall_s,
            is_final=is_final,
            notes=notes,
        )
        log_result(rec, self.runs_path)
        if self.final_out is not None and not _same_path(self.final_out, self.runs_path):
            log_result(rec, self.final_out)
        return rec
