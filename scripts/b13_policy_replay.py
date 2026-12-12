"""B13.1: recover the RL v3 policy's per-layer choice probabilities by replaying its training from its log.

python scripts/b13_policy_replay.py --exp-id B13.1-04 --source B10.1-01 --device cuda

PPO is retrained with the source run's seed and settings, but every evaluation is answered from the committed
trial log (and the uniform anchor's reference score from B9.3-02), so no model is loaded and no perplexity is
computed. On the GPU, each configuration the original run scored for the first time is followed by the same
random draws its evaluation made (a random probe per quantized linear in its memory check), because those
draws share the random stream PPO samples actions from. The replay is exact only if the policy proposes the
logged configurations in the logged order: it stops at the first difference and records how far it matched.
The policy's probability for each of the 9 options is recorded at every layer of the first episode and of the
episode that produced the run's pick (its best quick-subset configuration). One row per run goes to
results/<step>.jsonl. Nothing here touches validation or test.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from rlmpq.calib.salience import SALIENCE_PATH
from rlmpq.config import TINYLLAMA, QuantConfig
from rlmpq.eval.provenance import environment
from rlmpq.evaluator import EvalResult, SalienceStats
from rlmpq.memory import REF_TOKENS
from rlmpq.results import load_results
from rlmpq.rl import train_ppo
from run_search import EXP_ID


class Diverged(Exception):
    pass


class LogEvaluator:
    """Answers each evaluation with the score logged for that configuration, in the logged order."""

    name, spec = "torch", TINYLLAMA

    def __init__(self, log: list[dict], reference: dict[str, dict], probe_device: str | None = None):
        self.seq = [QuantConfig.from_dict(r["config"]).key() for r in log]
        self.by_key = {QuantConfig.from_dict(r["config"]).key(): r for r in log}
        self.reference = reference
        self.episode, self.ref_done = 0, False
        self.probe_device, self.seen = probe_device, set()

    def salience(self) -> SalienceStats:
        return SalienceStats.load(SALIENCE_PATH)

    def evaluate(self, cfg: QuantConfig, split: str = "val_subset") -> EvalResult:
        k = cfg.key()
        if split != "val_subset":
            raise Diverged(f"asked for split {split!r}")
        if not self.ref_done:  # the environment scores the uniform anchor once, before the first episode
            self.ref_done = True
            r = self.reference[k]
        else:
            if self.episode >= len(self.seq) or self.seq[self.episode] != k:
                want = self.seq[self.episode] if self.episode < len(self.seq) else "end of log"
                raise Diverged(f"episode {self.episode}: proposed {k}, log has {want}")
            r = self.by_key[k]
            self.episode += 1
            if self.probe_device is not None and k not in self.seen:
                self._probe()
            self.seen.add(k)
        return EvalResult(ppl=r["ppl"], exception_bytes=r["exception_bytes"])

    def _probe(self) -> None:
        """The random draws the original evaluation made for a configuration it had not scored before:
        `stored_exception_bytes` checks each quantized linear's activation storage on a REF_TOKENS-token
        random fp16 probe (QuantLinear.activation_exception_bytes), on the GPU's default random stream, which
        PPO also samples from. Repeats came from the cache and drew nothing."""
        import torch

        for _ in range(self.spec.n_layers):
            for lin in self.spec.linears:
                torch.randn(1, REF_TOKENS, lin.in_features, device=self.probe_device, dtype=torch.float16)


def retrain(
    ev: LogEvaluator,
    budget_frac: float,
    seed: int,
    *,
    max_unique_evals: int,
    min_act_frac: float,
    pace_cap: float,
    record: tuple[int, ...],
    device: str,
) -> tuple[str | None, dict[int, list]]:
    """Retrain RL v3 against the log: (where it diverged, or None; {episode: per-layer probabilities})."""
    import sb3_contrib
    import torch

    probs: dict[int, list] = {e: [] for e in record}
    current: list = []

    def on_eval(cfg, res):
        if ev.episode - 1 in probs:
            probs[ev.episode - 1] = list(current)
        current.clear()

    class Recording(sb3_contrib.MaskablePPO):
        """MaskablePPO that records the policy's option probabilities before each sampled action. Computing
        them draws no random numbers, so training follows the same path as without recording."""

        def __init__(self, *a, **kw):
            super().__init__(*a, device=device, **kw)
            orig = self.policy.forward

            def forward(obs, deterministic=False, action_masks=None):
                with torch.no_grad():
                    d = self.policy.get_distribution(obs, action_masks=action_masks)
                    current.append(d.distribution.probs[0].cpu().numpy().astype(float).tolist())
                return orig(obs, deterministic=deterministic, action_masks=action_masks)

            self.policy.forward = forward

    try:
        train_ppo.train(
            ev,
            budget_frac,
            episodes=len(ev.seq) + 100,
            seed=seed,
            mode="anchored_fine",
            on_eval=on_eval,
            max_unique_evals=max_unique_evals,
            min_act_frac=min_act_frac,
            pace_cap=pace_cap,
            ppo_cls=Recording,
        )
    except Diverged as e:
        return str(e), probs
    return None, probs


def replay(source: str, results: Path = Path("results"), device: str = "cuda") -> dict:
    rows = load_results(results / "B10.1.jsonl")
    src = next(r for r in rows if r["config"]["meta"].get("exp_id") == source)
    meta = src["config"]["meta"]
    log = [r for r in load_results(results / f"{source}.trials.jsonl") if r["split"] == "val_subset"]
    ref = {
        QuantConfig.from_dict(r["config"]).key(): r
        for r in load_results(results / "B9.3-02.trials.jsonl")
        if r["split"] == "val_subset"
    }
    pick_key = QuantConfig.from_dict(src["config"]).key()
    pick_ep = next(i for i, r in enumerate(log) if QuantConfig.from_dict(r["config"]).key() == pick_key)
    ev = LogEvaluator(log, ref, probe_device=device if device.startswith("cuda") else None)
    t0 = time.time()
    error, probs = retrain(
        ev,
        src["budget_frac"],
        src["seed"],
        max_unique_evals=src["n_configs_evaluated"],
        min_act_frac=meta["min_act_frac"],
        pace_cap=meta["pace_cap"],
        record=(0, pick_ep),
        device=device,
    )
    matched = ev.episode
    exact = error is None and matched == len(log)
    steps = probs[pick_ep] if exact else []
    chosen = [[a.weight_frac, a.act_frac] for a in QuantConfig.from_dict(src["config"]).allocs]
    return {
        "source_exp_id": source,
        "source_run_id": src["run_id"],
        "seed": src["seed"],
        "device": device,
        "episodes_logged": len(log),
        "episodes_matched": matched,
        "exact": exact,
        "diverged": error,
        "pick_episode": pick_ep,
        "pick_config": chosen,
        "first_episode_probs": probs[0] if len(probs[0]) == TINYLLAMA.n_layers else [],
        "pick_episode_probs": steps,
        "wall_s": time.time() - t0,
        **environment(),
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--exp-id", required=True)
    p.add_argument("--source", required=True, help="B10.1 RL run, e.g. B10.1-01")
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    if not EXP_ID.fullmatch(a.exp_id):
        raise SystemExit(f"experiment ID must look like B13.1-01, got {a.exp_id!r}")
    row = {"exp_id": a.exp_id, **replay(a.source, device=a.device)}
    out = Path(f"results/{a.exp_id.split('-')[0]}.jsonl")
    with out.open("a") as f:
        f.write(json.dumps(row) + "\n")
    print(
        f"{a.exp_id} {a.source}: matched {row['episodes_matched']} of {row['episodes_logged']} episodes"
        f"{' (exact)' if row['exact'] else ''}; {row['diverged'] or ''} -> {out}"
    )
    if row["exact"]:
        top = [int(np.argmax(p)) for p in row["pick_episode_probs"]]
        print("policy's most likely option per layer in the pick episode:", top)


if __name__ == "__main__":
    main()
