"""Which input channels the FP16 weight path protects (owner: A, task A3).

Scores are per input channel of one linear; higher = protect first. A3 ships data-free scores
(weight column norm, plus a seeded random control). A6 will add AWQ-style activation-aware scores
(mean|x| * ||W[:, c]||) behind the same interface: any function from a weight to a score tensor.
"""

from collections.abc import Callable

import torch


def n_protected(frac: float, in_features: int) -> int:
    """Number of protected channels. Same rounding as memory.layer_exception_bytes."""
    return round(frac * in_features)


def select_channels(scores: torch.Tensor, frac: float) -> torch.Tensor:
    """Indices (sorted, int64) of the top round(frac * in_features) channels by score. Ties: lower index."""
    k = n_protected(frac, scores.numel())
    top = torch.argsort(scores, descending=True, stable=True)[:k]
    return top.sort().values


def weight_norm_scores(weight: torch.Tensor, key: str = "") -> torch.Tensor:
    """Data-free: L2 norm of each input channel's weight column, [in_features]. `key` is unused."""
    return weight.detach().float().norm(dim=0)


def table_scores(table: dict) -> Callable[[torch.Tensor, str], torch.Tensor]:
    """Scores looked up per linear from a table keyed like model.layers.3.self_attn.q_proj.

    Used with the A6 calibration scores (calib.salience.load_channel_scores)."""

    def scores(weight: torch.Tensor, key: str) -> torch.Tensor:
        return torch.as_tensor(table[key], dtype=torch.float32, device=weight.device)

    return scores


def random_scores(weight: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Control: seeded random scores, so 'salient vs random' isolates what the score is worth."""
    g = torch.Generator().manual_seed(seed)
    return torch.rand(weight.shape[1], generator=g).to(weight.device)
