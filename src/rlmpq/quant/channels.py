"""Which input channels the FP16 weight path protects (owner: A, task A3).

Scores are per input channel of one linear; higher = protect first. A3 ships data-free scores
(weight column norm, plus a seeded random control). A6 will add AWQ-style activation-aware scores
(mean|x| * ||W[:, c]||) behind the same interface: any function from a weight to a score tensor.
"""

import zlib
from collections.abc import Callable

import torch


def select_channels(scores: torch.Tensor, frac: float) -> torch.Tensor:
    """Indices (sorted, int64) of the top round(frac * in_features) channels by score. Ties: lower index."""
    k = round(frac * scores.numel())  # same rounding as memory.layer_exception_bytes
    top = torch.argsort(scores, descending=True, stable=True)[:k]
    return top.sort().values


def weight_norm_scores(weight: torch.Tensor, key: str = "") -> torch.Tensor:
    """Data-free: L2 norm of each input channel's weight column, [in_features]. `key` is unused."""
    return weight.detach().float().norm(dim=0)


def table_scores(table: dict) -> Callable[[torch.Tensor, str], torch.Tensor]:
    """Scores looked up per linear from a table keyed like model.layers.3.self_attn.q_proj.

    Used with the A6 calibration scores (calib.salience.load_channel_scores)."""

    def scores(weight: torch.Tensor, key: str) -> torch.Tensor:
        s = torch.as_tensor(table[key], dtype=torch.float32, device=weight.device)
        if s.shape != (weight.shape[1],):
            raise ValueError(f"{key}: {tuple(s.shape)} scores for {weight.shape[1]} input channels")
        return s

    return scores


def random_scores(weight: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Control with a SHARED pattern: the same scores for every linear of the same width.

    Kept so the committed `weight_path_random` rows stay reproducible. Prefer random_layer_scores:
    this protects identical channel indices in every layer, a correlated, high-variance baseline."""
    g = torch.Generator().manual_seed(seed)
    return torch.rand(weight.shape[1], generator=g).to(weight.device)


def random_layer_scores(weight: torch.Tensor, seed: int, key: str) -> torch.Tensor:
    """Control: seeded random scores, independent for every linear (the seed is mixed with its key)."""
    g = torch.Generator().manual_seed(seed + zlib.crc32(key.encode()))
    return torch.rand(weight.shape[1], generator=g).to(weight.device)
