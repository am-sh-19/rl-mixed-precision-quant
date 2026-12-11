"""Calibration statistics (owner: A, task A6). 128 fixed 512-token C4 sequences.

Produces:
1. Per-channel scores per linear, mean|x| * ||W[:, c]|| (AWQ-style), for picking which input
   channels the weight path protects (feeds quant.channels.select_channels).
2. Activation-outlier evidence per linear (how concentrated and how peaked the activations are).
3. Per-layer summaries -> evaluator.SalienceStats, saved to results/salience_tinyllama.json, which
   B uses for the RL state and the static baseline (decision B-3 fixes the exact definition).

Calibration data shares no verbatim 32-token run with the WikiText eval splits
(scripts/check_calibration_overlap.py; the same text reformatted would not be caught). Its recipe, not its
text, is committed:
the chosen C4 document indices and offsets plus a hash of the token ids (results/calib_c4_index.json).
Calibration windows carry no BOS (documents tokenized without special tokens), like WikiText
eval windows 2..N.

torch is imported lazily so the window-selection logic is testable without it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..config import TINYLLAMA, ModelSpec, model_slug
from ..eval.perplexity import ids_sha256

if TYPE_CHECKING:  # evaluator will import calib (TorchEvaluator, A5): import it only for typing here
    from ..evaluator import SalienceStats

N_SEQS, SEQ_LEN, SEED, POOL_DOCS = 128, 512, 0, 5000
INDEX_PATH = "results/calib_c4_index.json"
SCORES_PATH = "results/channel_scores_tinyllama.npz"
OUTLIERS_PATH = "results/act_outliers_tinyllama.json"
SALIENCE_PATH = "results/salience_tinyllama.json"


def calibration_paths(spec: ModelSpec = TINYLLAMA) -> tuple[str, str, str, str]:
    """Return `(index_path, scores_path, outliers_path, salience_path)` for `spec`."""
    if spec.hf_id == TINYLLAMA.hf_id:
        return INDEX_PATH, SCORES_PATH, OUTLIERS_PATH, SALIENCE_PATH
    slug = model_slug(spec)
    return (
        f"results/calib_c4_index_{slug}.json",
        f"results/channel_scores_{slug}.npz",
        f"results/act_outliers_{slug}.json",
        f"results/salience_{slug}.json",
    )


def sample_calibration_windows(
    docs: list[list[int]], n_seqs: int, seq_len: int, seed: int
) -> tuple[np.ndarray, list[dict]]:
    """Pick `n_seqs` documents (without replacement) and a random `seq_len` window from each.

    `docs` are token-id lists in stream order. Documents shorter than `seq_len` are skipped. Returns
    int32 ids [n_seqs, seq_len] and the index [{doc, start}] that reproduces them from the stream.
    """
    eligible = [i for i, d in enumerate(docs) if len(d) >= seq_len]
    if len(eligible) < n_seqs:
        raise ValueError(f"only {len(eligible)} documents have >= {seq_len} tokens, need {n_seqs}")
    rng = np.random.default_rng(seed)
    index, rows = [], []
    for pick in rng.choice(len(eligible), size=n_seqs, replace=False):
        doc = eligible[int(pick)]
        start = int(rng.integers(0, len(docs[doc]) - seq_len + 1))
        rows.append(docs[doc][start : start + seq_len])
        index.append({"doc": doc, "start": start})
    return np.asarray(rows, dtype=np.int32), index


def c4_calibration_batches(
    tokenizer, n_seqs: int = N_SEQS, seq_len: int = SEQ_LEN, seed: int = SEED, pool_docs: int = POOL_DOCS
) -> tuple[np.ndarray, dict]:
    """Stream the first `pool_docs` C4 (en, train) documents and draw the calibration windows.

    Returns (ids [n_seqs, seq_len], meta). meta is the committed recipe: parameters, the index
    that reproduces the windows from the stream, and the hash of the ids.
    """
    from datasets import load_dataset

    stream = load_dataset("allenai/c4", "en", split="train", streaming=True)
    docs = [tokenizer(ex["text"], add_special_tokens=False)["input_ids"] for ex in islice(stream, pool_docs)]
    ids, index = sample_calibration_windows(docs, n_seqs, seq_len, seed)
    meta = {
        "dataset": "allenai/c4 en train (streamed)",
        "pool_docs": pool_docs,
        "n_seqs": n_seqs,
        "seq_len": seq_len,
        "seed": seed,
        "tokenizer": getattr(tokenizer, "name_or_path", None),
        "ids_sha256": ids_sha256(ids),
        "index": index,
    }
    return ids, meta


@dataclass
class CalibrationResult:
    channel_scores: dict[str, np.ndarray]  # layer key -> [in_features], mean|x| * ||W[:, c]||
    act_mean_abs: dict[str, np.ndarray]  # layer key -> [in_features], mean|x| per input channel
    outliers: dict[str, dict]  # layer key -> concentration / peakedness statistics
    stats: SalienceStats


def layer_index(key: str) -> int:
    return int(re.search(r"layers\.(\d+)\.", key).group(1))


def top_share(v: np.ndarray, frac: float = 0.01) -> float:
    """Share of the total mass held by the top `frac` (default 1%) of entries (v >= 0)."""
    k = max(1, round(frac * v.size))
    return float(np.sort(v)[-k:].sum() / max(v.sum(), 1e-30))


def collect(
    model, ids: np.ndarray, batch_size: int = 8, block_linears: frozenset[str] | None = None
) -> CalibrationResult:
    """Run the calibration windows through an FP16 model, hooking every block-linear input.

    The model is not modified. For each block linear: per-input-channel mean|x| (and the
    AWQ-style score), the top-1% channel share, max/median over channels, and the mean per-token
    max/mean ratio (what a per-token 4-bit scale pays for the largest activation).
    """
    import torch

    from ..evaluator import SalienceStats
    from ..quant.apply import BLOCK_LINEARS
    from ..quant.channels import weight_norm_scores

    target_linears = BLOCK_LINEARS if block_linears is None else block_linears
    acc: dict[str, dict] = {}
    hooks = []

    def make_hook(key):
        def hook(module, inputs):
            x = inputs[0].detach().float().abs()  # [B, T, in]
            a = acc[key]
            a["sum"] += x.sum((0, 1))
            a["tokens"] += x.shape[0] * x.shape[1]
            a["ratio"] += (x.amax(-1) / x.mean(-1).clamp_min(1e-12)).sum()

        return hook

    for key, module in model.named_modules():
        if key.rsplit(".", 1)[-1] in target_linears and isinstance(module, torch.nn.Linear):
            device = module.weight.device
            acc[key] = {
                "sum": torch.zeros(module.in_features, device=device),
                "tokens": 0,
                "ratio": torch.zeros((), device=device),
                "wnorm": weight_norm_scores(module.weight),
            }
            hooks.append(module.register_forward_pre_hook(make_hook(key)))
    device = next(model.parameters()).device
    model.eval()
    try:
        with torch.no_grad():
            for i in range(0, len(ids), batch_size):
                model(torch.as_tensor(ids[i : i + batch_size], dtype=torch.long, device=device))
    finally:
        for h in hooks:
            h.remove()

    scores, mean_abs, outliers = {}, {}, {}
    for key, a in acc.items():
        m = (a["sum"] / a["tokens"]).cpu().numpy()
        s = (a["sum"] / a["tokens"] * a["wnorm"]).cpu().numpy()
        mean_abs[key], scores[key] = m, s
        outliers[key] = {
            "act_top1pct_share": top_share(m),
            "act_max_over_median": float(m.max() / max(np.median(m), 1e-30)),
            "token_max_over_mean": float(a["ratio"].item() / a["tokens"]),
            "score_top1pct_share": top_share(s),
        }
    n_layers = 1 + max(layer_index(k) for k in acc)
    weight = np.zeros(n_layers)
    act = np.zeros(n_layers)
    for layer in range(n_layers):
        keys = [k for k in acc if layer_index(k) == layer]
        weight[layer] = np.mean([outliers[k]["score_top1pct_share"] for k in keys])
        act[layer] = np.mean([outliers[k]["token_max_over_mean"] for k in keys])
    stats = SalienceStats(
        weight=list(weight / weight.mean()),
        act=list(act / act.mean()),
        source=f"c4_{len(ids)}x{ids.shape[1]}",
    )
    return CalibrationResult(scores, mean_abs, outliers, stats)


def save_calibration(
    result: CalibrationResult, meta: dict, root: str = ".", spec: ModelSpec = TINYLLAMA
) -> None:
    root_p = Path(root)
    (root_p / "results").mkdir(parents=True, exist_ok=True)
    index_path, scores_path, outliers_path, salience_path = calibration_paths(spec)
    arrays = {f"score:{k}": v for k, v in result.channel_scores.items()}
    arrays.update({f"actmean:{k}": v for k, v in result.act_mean_abs.items()})
    np.savez_compressed(root_p / scores_path, **arrays)
    (root_p / index_path).write_text(json.dumps(meta, indent=1))
    (root_p / outliers_path).write_text(json.dumps(result.outliers, indent=1, sort_keys=True))
    result.stats.save(root_p / salience_path)


def load_channel_scores(path: str = SCORES_PATH, kind: str = "score") -> dict[str, np.ndarray]:
    """Layer key (e.g. model.layers.3.self_attn.q_proj) -> per-input-channel vector.

    kind "score": mean|x| * ||W[:, c]|| (the sweep's `awq` score); kind "actmean": mean|x| alone, the
    pure activation-magnitude criterion (the sweep's `act_only`)."""
    prefix = f"{kind}:"
    with np.load(path) as z:
        return {k.removeprefix(prefix): z[k] for k in z.files if k.startswith(prefix)}
