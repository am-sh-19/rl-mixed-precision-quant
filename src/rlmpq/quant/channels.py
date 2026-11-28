"""Which input channels the FP16 weight path protects (owner: A, task A3).

Scores are per input channel of one linear; higher = protect first. A3 ships data-free scores
(weight column norm, plus a seeded random control). A6 will add AWQ-style activation-aware scores
(mean|x| * ||W[:, c]||) behind the same interface: any function from a weight to a score tensor.
"""

import torch


def n_protected(frac: float, in_features: int) -> int:
    """Number of protected channels. Same rounding as memory.layer_exception_bytes."""
    return round(frac * in_features)


def select_channels(scores: torch.Tensor, frac: float) -> torch.Tensor:
    """Indices (sorted, int64) of the top round(frac * in_features) channels by score. Ties: lower index."""
    k = n_protected(frac, scores.numel())
    top = torch.argsort(scores, descending=True, stable=True)[:k]
    return top.sort().values


def weight_norm_scores(weight: torch.Tensor) -> torch.Tensor:
    """Data-free: L2 norm of each input channel's weight column, [in_features]."""
    return weight.detach().float().norm(dim=0)


def random_scores(weight: torch.Tensor, seed: int = 0) -> torch.Tensor:
    """Control: seeded random scores, so 'salient vs random' isolates what the score is worth."""
    g = torch.Generator().manual_seed(seed)
    return torch.rand(weight.shape[1], generator=g).to(weight.device)
