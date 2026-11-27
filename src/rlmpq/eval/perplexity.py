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

import math

SEQ_LEN = 512
# DECISION A-4 (provisional): number of leading validation windows used as the RL reward.
# Revisit after timing one eval on the Colab GPU (see scripts/run_fp16_baseline.py output).
VAL_SUBSET_WINDOWS = 64

_HF_SPLIT = {"val_subset": "validation", "val": "validation", "test": "test"}


def make_windows(ids: list[int], seq_len: int = SEQ_LEN) -> list[list[int]]:
    """Non-overlapping windows of exactly `seq_len` tokens; the trailing remainder is dropped."""
    return [ids[i : i + seq_len] for i in range(0, len(ids) - seq_len + 1, seq_len)]


def select_windows(windows: list[list[int]], split: str) -> list[list[int]]:
    if split not in _HF_SPLIT:
        raise ValueError(f"unknown split {split!r}; expected one of {tuple(_HF_SPLIT)}")
    return windows[:VAL_SUBSET_WINDOWS] if split == "val_subset" else windows


def ppl_from_nll(nll_sum: float, n_tokens: int) -> float:
    """Token-weighted perplexity: exp(sum of token NLLs / number of predicted tokens)."""
    if n_tokens <= 0:
        raise ValueError("no tokens to score")
    return math.exp(nll_sum / n_tokens)


def load_token_ids(tokenizer, split: str) -> list[int]:
    from datasets import load_dataset

    rows = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=_HF_SPLIT[split])["text"]
    return tokenizer("\n\n".join(rows))["input_ids"]


def wikitext2_ppl(
    model, tokenizer, split: str = "val_subset", seq_len: int = SEQ_LEN, batch_size: int = 8
) -> float:
    import torch
    import torch.nn.functional as F

    windows = select_windows(make_windows(load_token_ids(tokenizer, split), seq_len), split)
    device = next(model.parameters()).device
    nll_sum, n_tokens = 0.0, 0
    model.eval()
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            x = torch.tensor(windows[i : i + batch_size], device=device)
            logits = model(x).logits[:, :-1].float()  # fp32 for the log-softmax
            nll_sum += F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), x[:, 1:].reshape(-1), reduction="sum"
            ).item()
            n_tokens += x[:, 1:].numel()
    return ppl_from_nll(nll_sum, n_tokens)
