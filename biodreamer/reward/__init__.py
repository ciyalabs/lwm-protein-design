"""Reward head: grounds the latent in experimental measurement.

The head supplies the scalar signal that downstream search and planning optimise. Its
two targets have different data problems and therefore different losses; see losses.py
for why fitness is ranked and stability is weighted.
"""

from .head import Adapter, RewardConfig, RewardHead, masked_pool
from .losses import (
    pairwise_ranking_loss,
    ranking_pairs,
    standardise_per_assay,
    weighted_smooth_l1,
)

__all__ = [
    "Adapter",
    "RewardConfig",
    "RewardHead",
    "masked_pool",
    "pairwise_ranking_loss",
    "ranking_pairs",
    "standardise_per_assay",
    "weighted_smooth_l1",
]
