"""Reward head over a frozen protein encoder.

    Z_t (L x 1280)  ->  adapter (per residue)  ->  Z_t (L x 128)
                                                      |
                                                    pool          <- the only pooling
                                                      |
                                                    trunk
                                                   /      \
                                           stability     fitness

Pooling happens here and nowhere else. The world model and the inverse-dynamics head
both read the per-residue latent, because a pooled latent has no position to predict
and the inverse task cannot be formulated on it. Only the reward head needs a single
vector per protein, so only the reward head pools.

The latent width of 128 comes from an out-of-fold sweep: it already matches the
accuracy of the unprojected backbone dimension, and a fourfold wider latent adds very
little. It also keeps the cached latents an order of magnitude smaller.

The backbone is frozen. Only the adapter, trunk and heads train, which is what makes
training from a cached latent possible: the encoder never runs during an epoch.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class RewardConfig:
    """Shape and capacity settings for the reward head."""

    backbone_dim: int = 1280  # Hidden size of the supported 650M backbones.
    latent_dim: int = 128     # Chosen by an out-of-fold width sweep.
    trunk_dim: int = 256
    dropout: float = 0.1
    pool: str = "mean"
    # Either adapt each residue and then pool, which is the representation the world
    # model shares, or pool the backbone output first and adapt the single vector. The
    # second makes the cache orders of magnitude smaller and is only legitimate if it
    # costs no accuracy.
    pool_first: bool = False
    # Subtract a learned, non-negative multiple of the mutation count from the fitness
    # score. The head ranks variants well at fixed depth but makes little use of depth
    # itself, while a predictor reading depth alone is also informative, so the two are
    # complementary. Making the combination part of the model rather than a post-hoc
    # blend means the weight is fitted on the training split like every other parameter.
    depth_aware: bool = False
    # Fitness is roughly multiplicative in independent deleterious mutations, so log
    # fitness is roughly linear in their count, and `linear` is the natural prior for a
    # score that is already on a log scale in most assays. `log` is a gentler
    # extrapolation, intended as a sensitivity check rather than a tunable alternative.
    depth_transform: str = "linear"
    # One depth weight per assay instead of a single shared weight. Assays differ in how
    # fast fitness falls with depth, but a per-assay weight is identified from that one
    # assay's order-1-versus-order-2 contrast and therefore from much less data. Note
    # that a per-assay affine output would have no effect on a per-assay rank metric,
    # which is invariant under any increasing per-assay rescaling; reweighting two
    # components is not the same as rescaling one.
    n_assays: int = 0  # 0 means a single shared depth weight.


class Adapter(nn.Module):
    """Per-residue projection from the frozen backbone into the model's latent space.

    Applied independently at every position: it must not mix residues, because the
    per-residue structure is what the downstream heads read. A LayerNorm is applied
    first, because frozen backbone activations are not normalised for downstream use and
    their scale varies by orders of magnitude between layers and checkpoints.
    """

    def __init__(self, cfg: RewardConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(cfg.backbone_dim),
            nn.Linear(cfg.backbone_dim, cfg.latent_dim),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """(B, L, backbone_dim) -> (B, L, latent_dim)."""
        if z.ndim != 3:
            raise ValueError(f"expected (B, L, d), got {tuple(z.shape)}")
        return self.net(z)


def masked_pool(z: torch.Tensor, mask: torch.Tensor | None, how: str = "mean") -> torch.Tensor:
    """Mean-pool (B, L, d) to (B, d), ignoring padded positions.

    Masking matters whenever sequence lengths differ: a batch mixing a short domain with
    a long one is mostly padding for the short entry, and an unmasked mean would divide
    its signal by the padding ratio.
    """
    if mask is None:
        return z.mean(dim=1) if how == "mean" else z.max(dim=1).values
    m = mask.unsqueeze(-1).to(z.dtype)
    if how == "mean":
        return (z * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
    return z.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(dim=1).values


class RewardHead(nn.Module):
    """Shared trunk over the pooled latent, with one scalar head per target.

    Two heads rather than four: there is training data for stability and for fitness, and
    a head with no data behind it consumes capacity without contributing a signal.
    """

    def __init__(self, cfg: RewardConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or RewardConfig()
        self.adapter = Adapter(self.cfg)
        self.trunk = nn.Sequential(
            nn.Linear(self.cfg.latent_dim, self.cfg.trunk_dim),
            nn.GELU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(self.cfg.trunk_dim, self.cfg.trunk_dim),
            nn.GELU(),
        )
        self.stability = nn.Linear(self.cfg.trunk_dim, 1)
        self.fitness = nn.Linear(self.cfg.trunk_dim, 1)
        # One scalar, passed through softplus so that the penalty cannot invert. Fitness
        # decreasing with mutation count is imposed as a prior rather than learned from
        # scratch. Training sees only orders 1 and 2, so the weight is identified from a
        # one-versus-two contrast and then extrapolated to much higher orders, which is the
        # weakest assumption in this design.
        self.depth_beta = nn.Parameter(torch.zeros(max(self.cfg.n_assays, 1)))
        if self.cfg.depth_transform not in ("linear", "log"):
            raise ValueError(
                f"depth_transform must be 'linear' or 'log', got "
                f"{self.cfg.depth_transform!r}"
            )

    def latents(self, z: torch.Tensor) -> torch.Tensor:
        """Return the per-residue latent the world model consumes, without pooling."""
        return self.adapter(z)

    def depth_penalty(
        self, order: torch.Tensor, assay: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Non-negative penalty per variant, from its mutation count."""
        d = order.to(self.depth_beta.dtype)
        if (d <= 0).any():
            raise ValueError("mutation order must be >= 1")
        if self.cfg.depth_transform == "log":
            d = torch.log(d)
        beta = F.softplus(self.depth_beta)
        if self.cfg.n_assays:
            if assay is None:
                raise ValueError("n_assays > 0 requires `assay` per variant")
            return beta[assay] * d
        return beta.squeeze(-1) * d

    def forward(
        self,
        z: torch.Tensor,
        mask: torch.Tensor | None = None,
        order: torch.Tensor | None = None,
        assay: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Map (B, L, backbone_dim) to scalar predictions, also returning the latent.

        ``order`` is the mutation count per variant and is required when ``depth_aware`` is
        set. It is known for any candidate at inference time, so using it does not leak the
        target. ``assay`` is needed only when a per-assay depth weight is configured.
        """
        if self.cfg.pool_first:
            # z may already be (B, d) when it came from a pooled cache.
            pooled_backbone = z if z.ndim == 2 else masked_pool(z, mask, self.cfg.pool)
            pooled = self.adapter.net(pooled_backbone)
            per_residue = None
        else:
            per_residue = self.adapter(z)
            pooled = masked_pool(per_residue, mask, self.cfg.pool)
        h = self.trunk(pooled)
        fitness = self.fitness(h).squeeze(-1)
        sequence_only = fitness
        if self.cfg.depth_aware:
            if order is None:
                raise ValueError("depth_aware=True requires `order` per variant")
            fitness = fitness - self.depth_penalty(order, assay)
        return {
            "stability": self.stability(h).squeeze(-1),
            "fitness": fitness,
            # The score before the depth penalty, kept so that the two components remain
            # separable for diagnostics such as within-order comparisons.
            "fitness_sequence_only": sequence_only,
            "latent": per_residue,
            "pooled": pooled,
        }

    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
