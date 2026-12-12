"""One JSON line per evaluated config (search runs here; committed results: results/final_*.jsonl)."""

from __future__ import annotations

import json
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

DEFAULT_PATH = Path("results/runs.jsonl")


@dataclass
class RunRecord:
    method: str  # fp16 | uniform_w4a4 | static | random | rl_joint | rl_weight_only | rl_act_only
    evaluator: str  # stub | torch. Figures drop stub rows by default.
    budget_frac: float
    seed: int
    split: str  # val_subset | val | test
    ppl: float
    exception_bytes: float
    config: dict  # QuantConfig.to_dict()
    latency_ms: float | None = None
    tokens_per_s: float | None = None
    peak_mem_bytes: int | None = None
    hellaswag_acc: float | None = None
    n_configs_evaluated: int | None = None  # search cost
    search_wall_s: float | None = None  # search cost
    is_final: bool = False  # the config the method selected
    notes: str = ""
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    timestamp: float = field(default_factory=time.time)
    git_sha: str = field(default_factory=lambda: _git_sha())


def _git_sha() -> str:
    """Short HEAD sha, with "-dirty" if tracked code differs from it (results/ is excluded: appending
    rows must not mark the run that wrote them as dirty)."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        return sha + ("-dirty" if git_dirty(".", ":!results", untracked=False) else "")
    except Exception:
        return "unknown"


def git_dirty(*pathspec: str, untracked: bool = True) -> str:
    """`git status --porcelain` for `pathspec`: empty when it matches the last commit. Raises without git."""
    flags = [] if untracked else ["--untracked-files=no"]
    cmd = ["git", "status", "--porcelain", *flags, "--", *pathspec]
    return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True).strip()


def latest_row(rows: list[dict], **match) -> dict | None:
    """The latest row whose fields equal `match` (e.g. method=..., split=...), or None. Result files are
    append-only, so a re-run supersedes an older row; on equal timestamps the row later in `rows` wins."""
    best = None
    for r in rows:
        if all(r.get(k) == v for k, v in match.items()) and (
            best is None or r["timestamp"] >= best["timestamp"]
        ):
            best = r
    return best


def log_result(rec: RunRecord, path: str | Path = DEFAULT_PATH) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(asdict(rec)) + "\n")


def load_results(path: str | Path = DEFAULT_PATH, allow_stub: bool = False) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return rows if allow_stub else [r for r in rows if r.get("evaluator") != "stub"]  # proxy rows have none
