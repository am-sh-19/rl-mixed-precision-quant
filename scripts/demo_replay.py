"""Step-by-step replay of the B10/B12 allocations, block by block, as one self-contained HTML page.

python scripts/demo_replay.py                     # writes docs/demo/replay.html from committed rows only

Every number comes from committed rows; nothing is evaluated. Replayed: the uniform split (B9.3-02), the
RL v3 picks (B10.1-01 to -03), the random-search seed 0 pick (B10.1-04) and the exact proxy allocation
(B12.4-01). The RL environment (mode anchored_fine, pace cap 1.5 as in B10.1) is stepped through each
allocation's own choices. At each block the page shows what the policy saw (its 7-number state), which of
the 9 choices were allowed and why the others were blocked, and each choice's measured block error (B12.4
table) and cost. The exact allocation's rule is shown as error + price x bytes: the price is the budget's
shadow price, found by bisection; the test checks how many blocks its per-block minimum leaves different
from the integer solver's picks. The RL policy's own action probabilities are not shown: no checkpoint is
committed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from b12_knapsack import knapsack_config
from rlmpq.calib.salience import calibration_paths
from rlmpq.config import QWEN25_7B, TINYLLAMA, LayerAlloc, ModelSpec, QuantConfig
from rlmpq.eval.perplexity import VAL_SUBSET_WINDOWS
from rlmpq.evaluator import SalienceStats
from rlmpq.memory import budget_bytes
from rlmpq.results import load_results
from rlmpq.rl.env import AllocationEnv

TEMPLATE = Path(__file__).with_name("demo_replay_template.html")
OUT = Path("docs/demo/replay.html")
PACE_CAP = 1.5  # B10.1 and B11.2 runs (config meta pace_cap)
MIB = 2**20

# Per model: (key, label, kind, validation run_id) for each replayed allocation; test rows link back through
# meta.selected_from. Trial logs give the search curves. TinyLlama alone has per-layer errors (B12.4) and
# per-window losses (B10.4, B12.4); Qwen2.5-7B has per-window losses (B14.1) but no per-layer errors.
MODELS = [
    {
        "key": "tinyllama",
        "label": "TinyLlama 1.1B",
        "spec": TINYLLAMA,
        "budget": 0.05,
        "uniform": "a2e85e4a",
        "episodes": [
            ("uniform", "Uniform split", "uniform", "a2e85e4a"),
            ("exact", "Exact allocation (block-error proxy)", "exact", "7f706046"),
            ("rl0", "RL policy, seed 0", "rl", "84d445b5"),
            ("rl1", "RL policy, seed 1", "rl", "49c7fb35"),
            ("rl2", "RL policy, seed 2", "rl", "df7cd96b"),
            ("rand0", "Random search, seed 0", "random", "1462a9f5"),
            ("rand1", "Random search, seed 1", "random", "7dd16251"),
            ("rand2", "Random search, seed 2", "random", "f65d68f4"),
        ],
        "training": {"rl0": "B10.1-01", "rl1": "B10.1-02", "rl2": "B10.1-03", "rand0": "B10.1-04"},
        "err_table": "B12.4_table.json",
        "policy_probs": True,
        "window_files": ("B10.4.jsonl", "B12.4_windows.jsonl"),
    },
    {
        "key": "qwen",
        "label": "Qwen2.5-7B",
        "spec": QWEN25_7B,
        "budget": 0.025,
        "uniform": "b43bf105",
        "episodes": [
            ("uniform", "Uniform split", "uniform", "b43bf105"),
            ("rl0", "RL policy, seed 0", "rl", "a626a5ab"),
            ("rl1", "RL policy, seed 1", "rl", "35e12811"),
            ("rl2", "RL policy, seed 2", "rl", "2787c8d6"),
            ("rand0", "Random search, seed 0", "random", "5f70f960"),
            ("rand1", "Random search, seed 1", "random", "97d056d5"),
            ("rand2", "Random search, seed 2", "random", "bf9312f5"),
        ],
        "training": {"rl0": "B11.2-03", "rl1": "B11.2-04", "rl2": "B11.2-05", "rand0": "B11.2-06"},
        "err_table": None,
        "policy_probs": False,
        "window_files": ("B14.1.jsonl",),
    },
]


class _Salience:
    """The evaluator part the environment's state needs: the model and its committed salience."""

    def __init__(self, spec: ModelSpec):
        self.spec = spec

    def salience(self) -> SalienceStats:
        return SalienceStats.load(calibration_paths(self.spec)[3])


def rows_by_id(results: Path) -> dict[str, dict]:
    out = {}
    for f in sorted(results.glob("*.jsonl")):
        if f.name.endswith(".trials.jsonl") or "_proxy" in f.name:
            continue
        for r in load_results(f, allow_stub=True):
            if "run_id" in r and r.get("evaluator") != "stub":  # skips non-run rows such as B13.1's
                out.setdefault(r["run_id"], r)
    return out


def shadow_price(err: np.ndarray, costs: np.ndarray, pick: list[int], budget: float) -> tuple[float, int]:
    """The price per byte at which every block's cheapest-in-(error + price x bytes) choice is closest to the
    solver's picks (bisection on the budget it spends), and how many blocks still differ."""

    def choose(lam):
        return (err + lam * costs[None, :]).argmin(axis=1)

    lo, hi = 0.0, 1.0
    while costs[choose(hi)].sum() > budget:
        hi *= 2
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if costs[choose(mid)].sum() > budget else (lo, mid)
    best = min((lo, hi), key=lambda lam: int((choose(lam) != np.array(pick)).sum()))
    return best, int((choose(best) != np.array(pick)).sum())


def make_env(m: dict, meta: dict) -> AllocationEnv:
    """The training environment as the model's RL runs used it (anchor and grid from the run's own meta)."""
    custom = {}
    if m["spec"] is not TINYLLAMA:
        custom = {
            "anchor": LayerAlloc(**meta["anchor"]),
            "fine_weight_fracs": tuple(meta["fine_weight_fracs"]),
            "fine_act_fracs": tuple(meta["fine_act_fracs"]),
        }
    return AllocationEnv(
        _Salience(m["spec"]),
        m["budget"],
        mode="anchored_fine",
        ref_ppl=1.0,
        min_act_frac=meta["min_act_frac"],
        pace_cap=PACE_CAP,
        **custom,
    )


def replay(env: AllocationEnv, cfg: QuantConfig, err: np.ndarray | None) -> list[dict]:
    obs, _ = env.reset()
    steps = []
    for l, a in enumerate(cfg.allocs):
        k = env.actions.index((a.weight_frac, a.act_frac))
        avail, pace = env._available_budget(), env._pace_limit()
        mask = env.action_masks()
        opts = []
        for i, (w, act) in enumerate(env.actions):
            blocked = None
            if env.costs[i] > avail + 1e-6:
                blocked = "would leave too little for the layers after it"
            elif env.costs[i] > pace + 1e-6:
                blocked = "over the spending cap"
            assert (blocked is None) == bool(mask[i])
            opts.append(
                {
                    "w": w,
                    "a": act,
                    "mib": env.costs[i] / MIB,
                    "err": None if err is None else float(err[l, i]),
                    "blocked": blocked,
                }
            )
        steps.append(
            {
                "state": [float(x) for x in obs],
                "avail_mib": avail / MIB,
                "pace_mib": pace / MIB,
                "chosen": k,
                "allowed": bool(mask[k]),
                "options": opts,
            }
        )
        if l < len(cfg.allocs) - 1:  # the last step scores the model: nothing to show, so it is not taken
            obs, *_ = env.step(k)
    return steps


def build_model(m: dict, rows: dict, tests: dict, results: Path) -> dict:
    spec, uni = m["spec"], m["uniform"]
    budget = budget_bytes(spec, m["budget"])
    env = make_env(m, {"min_act_frac": 0.015, **rows[m["episodes"][-1][3]]["config"]["meta"]})
    err = lam = mismatched = None
    if m["err_table"]:
        table = json.loads((results / m["err_table"]).read_text())
        assert [tuple(a) for a in table["actions"]] == list(env.actions)
        err = np.array(table["separable"])
        exact_cfg, pick = knapsack_config(err, m["budget"])
        lam, mismatched = shadow_price(err, env.costs, pick, budget)

    windows = {
        r["config"]["meta"]["selected_from"]: r
        for f in m["window_files"]
        for r in load_results(results / f)
        if "window_nll" in r
    }
    tpw = {r["config"]["meta"]["n_tokens"] // r["config"]["meta"]["n_windows"] for r in windows.values()}
    assert len(tpw) <= 1
    tpw = tpw.pop() if tpw else None

    logged = {}  # quick-slice scores the searches logged
    for f in results.glob("B*.trials.jsonl"):
        for r in load_results(f):
            if r["split"] == "val_subset" and r["config"]["model"] == spec.hf_id:
                logged.setdefault(QuantConfig.from_dict(r["config"]).key(), r["ppl"])

    def quick(rid: str) -> float:
        """Perplexity on the 64 quick-slice windows: from committed per-window losses where they exist (and
        checked against the search's own log), else the search's log."""
        known = logged.get(QuantConfig.from_dict(rows[rid]["config"]).key())
        if rid not in windows:
            return known
        w = np.asarray(windows[rid]["window_nll"][:VAL_SUBSET_WINDOWS])
        q = math.exp(w.sum() / (len(w) * tpw))
        assert known is None or abs(q / known - 1) < 1e-6, (rid, q, known)
        return q

    policy = {
        r["source_run_id"]: r
        for r in (load_results(results / "B13.1.jsonl", allow_stub=True) if m["policy_probs"] else [])
        if r["exact"]
    }
    episodes = []
    for key, label, kind, rid in m["episodes"]:
        row = rows[rid]
        cfg = QuantConfig.from_dict(row["config"])
        g = row["config"]["meta"]
        if "fine_act_fracs" in g:  # the run's own grid is the one replayed
            assert [(w, a) for w in g["fine_weight_fracs"] for a in g["fine_act_fracs"]] == list(env.actions)
        if kind == "exact":
            assert cfg.key() == exact_cfg.key(), "committed B12.4-01 allocation differs from the solver's"
        steps = replay(env, cfg, err)
        if kind in ("rl", "random"):
            assert all(s["allowed"] for s in steps), f"{rid}: a choice the environment blocks"
        if rid in policy:  # B13.1: the policy's own probabilities, from an exact replay of its training
            pol = policy[rid]
            assert pol["pick_config"] == [[a.weight_frac, a.act_frac] for a in cfg.allocs]
            for s, p, p0 in zip(steps, pol["pick_episode_probs"], pol["first_episode_probs"], strict=True):
                assert p[s["chosen"]] > 0 and all(
                    p[i] == 0 for i, o in enumerate(s["options"]) if o["blocked"]
                )
                for o, x, x0 in zip(s["options"], p, p0, strict=True):
                    o["p"], o["p0"] = x, x0
        episodes.append(
            {
                "key": key,
                "label": label,
                "kind": kind,
                "run_id": rid,
                "exp_id": row["config"]["meta"].get("exp_id"),
                "test_run_id": tests[rid]["run_id"],
                "test_exp_id": tests[rid]["config"]["meta"].get("exp_id"),
                "quick": quick(rid),
                "val": row["ppl"],
                "test": tests[rid]["ppl"],
                "mib": row["exception_bytes"] / MIB,
                "evals": row["n_configs_evaluated"],
                "steps": steps,
                "policy_exp_id": policy[rid]["exp_id"] if rid in policy else None,
                "pick_episode": policy[rid]["pick_episode"] if rid in policy else None,
            }
        )

    def ref(method: str) -> dict:
        r = [
            r
            for r in rows.values()
            if r["method"] == method and r["split"] == "test" and r["config"]["model"] == spec.hf_id
        ]
        return {"ppl": r[0]["ppl"], "run_id": r[0]["run_id"]}

    # The page follows one run per search method: the seed with the best full-validation score, the same
    # rule each search uses to pick its own result. Seed-to-seed variation and intervals are in the report.
    training, shown = {}, []
    for e in episodes:
        if e["kind"] in ("rl", "random"):
            same = [x for x in episodes if x["kind"] == e["kind"]]
            if e is not min(same, key=lambda x: x["val"]):
                continue
            exp = m["training"][e["key"]]
            trials = [r for r in load_results(results / f"{exp}.trials.jsonl") if r["split"] == "val_subset"]
            e["key"] = "rl" if e["kind"] == "rl" else "rand"
            e["label"] += f" (best of {len(same)} seeds on validation)"
            training[e["key"]] = [r["ppl"] for r in trials]
        shown.append(e)
    return {
        "key": m["key"],
        "label": m["label"],
        "n_layers": spec.n_layers,
        "budget_frac": m["budget"],
        "budget_mib": budget / MIB,
        "half": "BF16" if spec.dtype == "bfloat16" else "FP16",
        "uniform_evals": rows[uni]["n_configs_evaluated"],
        "price_per_mib": None if lam is None else lam * MIB,
        "price_mismatched_blocks": mismatched,
        "pace_cap": PACE_CAP,
        "uniform_quick": quick(uni),
        "fp16_test": ref("fp16"),
        "w4a4_test": ref("uniform_w4a4"),
        "episodes": shown,
        "training": training,
    }


def build(results: Path = Path("results")) -> dict:
    rows = rows_by_id(results)
    tests = {
        r["config"]["meta"]["selected_from"]: r
        for r in rows.values()
        if r["split"] == "test" and "selected_from" in r["config"]["meta"]
    }
    return {"models": [build_model(m, rows, tests, results) for m in MODELS]}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default=str(OUT))
    a = p.parse_args(argv)
    data = build()
    html = TEMPLATE.read_text().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)
    for m in data["models"]:
        rule = (
            f"; price rule matches the solver on {m['n_layers'] - m['price_mismatched_blocks']} layers"
            if m["price_mismatched_blocks"] is not None
            else ""
        )
        print(f"{out}: {m['label']}, {len(m['episodes'])} allocations{rule}")


if __name__ == "__main__":
    main()
