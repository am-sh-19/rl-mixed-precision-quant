"""PPO training loop (owner: B, task B4). Use sb3-contrib MaskablePPO with env.action_masks."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from pathlib import Path

from ..config import QuantConfig
from ..evaluator import EvalResult, Evaluator
from .env import AllocationEnv


def ppo_hyperparams(episodes: int, n_layers: int = 22, update_episodes: int = 2) -> dict:
    """Return MaskablePPO hyperparameters sized for `episodes` x `n_layers`-step episodes,
    with one policy update every `update_episodes` episodes."""
    batch_size = n_layers
    n_steps = n_layers * (update_episodes if episodes >= update_episodes else 1)
    return {
        "n_steps": n_steps,
        "batch_size": batch_size,
        "n_epochs": 6,
        "gamma": 1.0,
        "gae_lambda": 0.95,
        "ent_coef": 0.01,
        "learning_rate": 5e-4,
        "verbose": 0,
    }


def hyperparams(episodes: int, n_layers: int, overrides: dict | None = None) -> dict:
    """`ppo_hyperparams` with `overrides` applied (unknown keys raise, so a typo cannot pass silently)."""
    over = dict(overrides or {})
    hp = ppo_hyperparams(episodes, n_layers, int(over.pop("update_episodes", 2)))
    unknown = set(over) - set(hp)
    if unknown:
        raise ValueError(f"unknown PPO hyperparameters: {sorted(unknown)}")
    return hp | over


def _checkpoint_paths(
    checkpoint_dir: str | Path,
    evaluator_name: str,
    mode: str,
    budget_frac: float,
    seed: int,
    min_act_frac: float = 0.0,
    notches: int = 1,
    exp_id: str | None = None,
) -> tuple[Path, Path]:
    """Checkpoint files for one run. With an experiment ID the name is the ID, so runs that differ only in
    settings the name does not encode (pace cap, PPO settings) never resume each other."""
    if exp_id is not None:
        stem = f"ppo_{exp_id}"
    else:
        ma_tag = f"_ma{int(round(min_act_frac * 10000))}" if min_act_frac > 0.0 else ""
        n_tag = f"_n{notches}" if notches != 1 else ""
        stem = f"ppo_{evaluator_name}_{mode}_b{int(round(budget_frac * 100))}{ma_tag}{n_tag}_s{seed}"
    ckpt_dir = Path(checkpoint_dir)
    return ckpt_dir / f"{stem}.zip", ckpt_dir / f"{stem}_state.json"


def _save_state(
    state_path: Path,
    episodes_done: int,
    unique_keys: set[str],
    best_cfg: QuantConfig | None,
    trials: list[tuple[QuantConfig, EvalResult]],
) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "episodes_done": episodes_done,
        "unique_keys": sorted(unique_keys),
        "best_cfg": best_cfg.to_dict() if best_cfg is not None else None,
        "trials": [
            {
                "key": cfg.key(),
                "ppl": res.ppl,
                "exception_bytes": res.exception_bytes,
                "latency_ms": res.latency_ms,
                "peak_mem_bytes": res.peak_mem_bytes,
                "config": cfg.to_dict(),
            }
            for cfg, res in trials
        ],
    }
    tmp = state_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(state_path)


def _load_state(
    state_path: Path,
) -> tuple[int, set[str], QuantConfig | None, EvalResult | None, list[tuple[QuantConfig, EvalResult]]]:
    data = json.loads(state_path.read_text())
    episodes_done = int(data.get("episodes_done", 0))
    unique_keys = set(data.get("unique_keys", []))
    trials: list[tuple[QuantConfig, EvalResult]] = []
    for item in data.get("trials", []):
        cfg = QuantConfig.from_dict(item["config"])
        res = EvalResult(
            ppl=float(item["ppl"]),
            exception_bytes=float(item["exception_bytes"]),
            latency_ms=item.get("latency_ms"),
            peak_mem_bytes=item.get("peak_mem_bytes"),
        )
        trials.append((cfg, res))
    if trials:
        best_cfg, best_res = min(trials, key=lambda t: t[1].ppl)
    else:
        best_cfg = QuantConfig.from_dict(data["best_cfg"]) if data.get("best_cfg") else None
        best_res = None
    return episodes_done, unique_keys, best_cfg, best_res, trials


def _resolve_rl_classes(ppo_cls, masker_cls):
    if ppo_cls is not None and masker_cls is not None:
        return ppo_cls, masker_cls
    try:
        if ppo_cls is None:
            from sb3_contrib import MaskablePPO

            ppo_cls = MaskablePPO
        if masker_cls is None:
            from sb3_contrib.common.wrappers import ActionMasker

            masker_cls = ActionMasker
    except ImportError as exc:
        raise ImportError("Install RL extras: pip install -e '.[rl]'") from exc
    return ppo_cls, masker_cls


def _make_stop_callback(should_stop: Callable[[], bool]):
    try:
        from stable_baselines3.common.callbacks import BaseCallback as _BaseCallback
    except ImportError:

        class _BaseCallback:
            def __init__(self, verbose: int = 0) -> None:
                self.verbose = verbose

    class _StopCallback(_BaseCallback):
        def _on_step(self) -> bool:
            return not should_stop()

        if not hasattr(_BaseCallback, "on_step"):

            def on_step(self) -> bool:
                return self._on_step()

    return _StopCallback()


def train(
    evaluator: Evaluator,
    budget_frac: float,
    episodes: int = 100,
    seed: int = 0,
    mode: str = "joint",
    latency_weight: float = 0.0,
    checkpoint_dir: str | Path | None = None,
    checkpoint_every: int = 20,
    on_eval: Callable[[QuantConfig, EvalResult], None] | None = None,
    max_unique_evals: int | None = None,
    min_act_frac: float = 0.0,
    reward_scale: float | None = None,
    ppo_overrides: dict | None = None,
    pace_cap: float | None = None,
    notches: int = 1,
    exp_id: str | None = None,
    ppo_cls=None,
    masker_cls=None,
) -> tuple[QuantConfig, EvalResult, list[tuple[QuantConfig, EvalResult]]]:
    """Train MaskablePPO over `AllocationEnv` and return `(best_cfg, best_res, trials)`.

    `ppo_overrides` replaces entries of `ppo_hyperparams` (e.g. learning_rate, ent_coef, n_epochs);
    its `update_episodes` key sets how many episodes go into each policy update."""
    if episodes < 1:
        raise ValueError(f"episodes must be >= 1, got {episodes}")
    effective_reward_scale = (10.0 if min_act_frac > 0.0 else 1.0) if reward_scale is None else reward_scale

    episodes_done = 0
    unique_keys: set[str] = set()
    trials: list[tuple[QuantConfig, EvalResult]] = []
    best_cfg: QuantConfig | None = None
    best_res: EvalResult | None = None
    ckpt_zip: Path | None = None
    ckpt_state: Path | None = None
    has_checkpoint = False

    if checkpoint_dir is not None:
        ckpt_zip, ckpt_state = _checkpoint_paths(
            checkpoint_dir,
            evaluator.name,
            mode,
            budget_frac,
            seed,
            min_act_frac=min_act_frac,
            notches=notches,
            exp_id=exp_id,
        )
        if ckpt_state.exists():
            episodes_done, unique_keys, best_cfg, best_res, trials = _load_state(ckpt_state)
            has_checkpoint = ckpt_zip.exists()
            if best_cfg is not None and (
                episodes_done >= episodes
                or (max_unique_evals is not None and len(unique_keys) >= max_unique_evals)
            ):
                best_res = evaluator.evaluate(best_cfg, split="val_subset")
                return best_cfg, best_res, trials
            if episodes_done > 0 and not has_checkpoint:
                raise FileNotFoundError(
                    f"Checkpoint state {ckpt_state} records {episodes_done} episodes, "
                    f"but policy archive {ckpt_zip} is missing"
                )

    ppo_cls, masker_cls = _resolve_rl_classes(ppo_cls, masker_cls)
    model_ref: list = []

    def _save_checkpoint() -> None:
        if ckpt_zip is None or ckpt_state is None or not model_ref:
            return
        ckpt_zip.parent.mkdir(parents=True, exist_ok=True)
        tmp_zip = ckpt_zip.with_name(f"{ckpt_zip.stem}.tmp.zip")
        model_ref[0].save(str(tmp_zip))
        tmp_zip.replace(ckpt_zip)
        _save_state(ckpt_state, episodes_done, unique_keys, best_cfg, trials)

    def _on_episode_eval(cfg: QuantConfig, res: EvalResult) -> None:
        nonlocal episodes_done, best_cfg, best_res
        trials.append((cfg, res))
        unique_keys.add(cfg.key())
        episodes_done += 1
        if best_res is None or res.ppl < best_res.ppl:
            best_cfg = cfg
            best_res = res
        if on_eval is not None:
            on_eval(cfg, res)
        if checkpoint_every > 0 and episodes_done % checkpoint_every == 0:
            _save_checkpoint()

    env = AllocationEnv(
        evaluator,
        budget_frac,
        latency_weight=latency_weight,
        mode=mode,
        on_eval=_on_episode_eval,
        min_act_frac=min_act_frac,
        reward_scale=effective_reward_scale,
        pace_cap=pace_cap,
        notches=notches,
    )
    masked_env = masker_cls(env, lambda e: e.action_masks())
    remaining_episodes = max(1, episodes - episodes_done)
    n_layers = env.spec.n_layers

    if has_checkpoint and ckpt_zip is not None:
        model = ppo_cls.load(str(ckpt_zip), env=masked_env)
        resumed = True
    else:
        model = ppo_cls(
            "MlpPolicy",
            masked_env,
            seed=seed,
            **hyperparams(remaining_episodes, n_layers, ppo_overrides),
        )
        resumed = False
    model_ref.append(model)

    def _should_stop() -> bool:
        if episodes_done >= episodes:
            return True
        return max_unique_evals is not None and len(unique_keys) >= max_unique_evals

    cb = _make_stop_callback(_should_stop)
    learn_kwargs: dict = {"total_timesteps": remaining_episodes * n_layers, "callback": cb}
    sig = inspect.signature(model.learn)
    if "reset_num_timesteps" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        learn_kwargs["reset_num_timesteps"] = not resumed

    model.learn(**learn_kwargs)
    _save_checkpoint()

    if best_cfg is None or best_res is None:
        raise RuntimeError("PPO training completed zero episodes")
    return best_cfg, best_res, trials
