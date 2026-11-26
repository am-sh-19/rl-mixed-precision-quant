"""Calibration statistics (owner: A, task A6). 128 fixed 512-token C4 sequences.

Produces two things:
1. Per-channel scores per linear (e.g. mean |x| * ||W[:, c]||, AWQ-style) for picking which
   channels the weight path protects.
2. Per-layer summaries -> evaluator.SalienceStats, saved to results/salience_tinyllama.json,
   which B uses for the RL state and the static baseline.
"""

from ..evaluator import SalienceStats


def c4_calibration_batches(tokenizer, n_seqs: int = 128, seq_len: int = 512, seed: int = 0):
    raise NotImplementedError("A6: fixed seed, saved token ids so all three of us use identical data")


def collect(model, batches) -> tuple[dict, SalienceStats]:
    raise NotImplementedError("A6")
