"""WikiText-2 perplexity (owner: A, task A1). Non-overlapping 512-token windows.

Splits (proposal sec. 3):
  val_subset: fixed small slice of the validation split, the RL reward. Size is DECISION A-4
              (it sets how many configs we can afford: time one eval on Colab first).
  val:        full validation split, for promoting top configs.
  test:       held out. Only final selected configs, once each.

Protocol (fixed so every method sees identical tokens):
  * wikitext-2-raw-v1, rows joined with "\\n\\n", tokenized once as a single stream (BOS only
    at the very start, the same convention as GPTQ/AWQ-style evaluation).
  * Cut into non-overlapping `seq_len` windows; a trailing partial window is dropped.
  * ppl = exp(total NLL / total predicted tokens). Each window predicts seq_len - 1 tokens
    (the first token has no context), and the sum is over tokens, not a mean of window means.

torch / datasets are imported lazily so the windowing logic is testable without them.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

SEQ_LEN = 512
# DECISION A-4 (provisional): number of leading validation windows used as the RL reward.
# Revisit after timing one eval on the Colab GPU (see scripts/run_baselines.py output).
VAL_SUBSET_WINDOWS = 64

_HF_SPLIT = {"val_subset": "validation", "val": "validation", "test": "test"}


def make_windows(ids: list[int], seq_len: int = SEQ_LEN) -> list[list[int]]:
    """Non-overlapping windows of exactly `seq_len` tokens; the trailing remainder is dropped."""
    return [ids[i : i + seq_len] for i in range(0, len(ids) - seq_len + 1, seq_len)]


def select_windows(windows: list[list[int]], split: str) -> list[list[int]]:
    return windows[:VAL_SUBSET_WINDOWS] if split == "val_subset" else windows


def ppl_from_nll(nll_sum: float, n_tokens: int) -> float:
    """Token-weighted perplexity: exp(sum of token NLLs / number of predicted tokens)."""
    if n_tokens <= 0:
        raise ValueError("no tokens to score")
    return math.exp(nll_sum / n_tokens)


_ID_CACHE: dict[tuple, list[int]] = {}  # the search loop calls wikitext2_ppl hundreds of times


def load_token_ids(tokenizer, split: str) -> list[int]:
    """Token ids of one HF split, tokenized once per (tokenizer, split); val_subset shares val's."""
    hf_split = _HF_SPLIT[split]
    key = (getattr(tokenizer, "name_or_path", None) or id(tokenizer), hf_split)
    if key not in _ID_CACHE:
        from datasets import load_dataset

        rows = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=hf_split)["text"]
        _ID_CACHE[key] = tokenizer("\n\n".join(rows))["input_ids"]
    return _ID_CACHE[key]


def ids_sha256(ids) -> str:
    """Hash of token ids (list of lists or array) as int32: proves two evaluations scored the same tokens."""
    return hashlib.sha256(np.ascontiguousarray(ids, dtype=np.int32).tobytes()).hexdigest()


@dataclass(frozen=True)
class PplResult:
    """ppl plus the fields needed to audit that two evaluations scored identical tokens."""

    ppl: float
    n_windows: int
    n_tokens: int  # predicted tokens: n_windows * (seq_len - 1)
    token_sha256: str  # hash of the windowed token ids, so matched evaluation is checkable
    # summed NLL of each window, in window order (only with keep_windows): paired comparisons resample
    # these. The total above is summed separately, exactly as before, so ppl does not move in the last bits.
    window_nll: tuple[float, ...] = ()


def wikitext2_eval(
    model,
    tokenizer,
    split: str = "val_subset",
    seq_len: int = SEQ_LEN,
    batch_size: int = 8,
    keep_windows: bool = False,
) -> PplResult:
    """Perplexity on `split`; with keep_windows, also each window's summed loss (a second reduction)."""
    # Imported here, not at module top: TorchEvaluator (A5) will import this module, and
    # evaluator.py importing perplexity.py while perplexity.py imports evaluator.py is circular.
    from ..evaluator import SPLITS

    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    import torch
    import torch.nn.functional as F

    windows = select_windows(make_windows(load_token_ids(tokenizer, split), seq_len), split)
    token_sha256 = ids_sha256(windows)
    device = next(model.parameters()).device
    nll_sum, n_tokens, window_nll = 0.0, 0, []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            x = torch.tensor(windows[i : i + batch_size], device=device)
            logits = model(x).logits[:, :-1].float()  # fp32 for the log-softmax
            flat, target = logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1)
            nll_sum += F.cross_entropy(flat, target, reduction="sum").item()
            if keep_windows:
                per_token = F.cross_entropy(flat, target, reduction="none")
                window_nll += per_token.view(x.size(0), -1).sum(dim=1).tolist()
            n_tokens += x[:, 1:].numel()
    return PplResult(ppl_from_nll(nll_sum, n_tokens), len(windows), n_tokens, token_sha256, tuple(window_nll))


def wikitext2_ppl(
    model, tokenizer, split: str = "val_subset", seq_len: int = SEQ_LEN, batch_size: int = 8
) -> float:
    return wikitext2_eval(model, tokenizer, split, seq_len, batch_size).ppl
