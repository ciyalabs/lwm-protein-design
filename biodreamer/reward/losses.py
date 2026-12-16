"""Losses for the reward head: one per target, because the data differ.

Fitness uses a pairwise ranking loss with uninformative censored pairs dropped. Raw
deep mutational scanning scores are not comparable across assays, since they differ in
units, dynamic range and organism, so regressing them jointly is not meaningful however
the values are rescaled. Ranking within an assay avoids the problem, and it matches the
per-assay rank metric the head is evaluated on.

Ranking also handles censoring. Some assays carry a detection limit at which a large
share of variants share one exact value. A pair of two censored variants carries no
ordering information and would teach a false tie-break, while a pair of one censored and
one live variant carries the real signal that one of them is dead. Censored points are
therefore kept and used only for the comparisons they can support.

Stability uses an inverse-variance weighted SmoothL1 loss. The published values are
clipped to a range, but almost nothing reaches a clip, so there is nothing to censor.
What varies is measurement precision, and weighting by it uses every point in proportion
to its reliability. SmoothL1 rather than squared error, because the distribution has a
long destabilising tail that squared error would let dominate the gradient.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def weighted_smooth_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    ci95: torch.Tensor | None = None,
    beta: float = 0.5,
    ci_floor: float = 0.1,
) -> torch.Tensor:
    """SmoothL1 on stability, with each point weighted by its measurement precision.

    ``ci95`` is the published 95% confidence interval width in kcal/mol. The weight is
    1 / max(ci95, ci_floor)^2, that is inverse variance with a floor so that a few
    implausibly precise measurements cannot dominate the batch. Weights are normalised to
    mean 1, so ``beta`` and the learning rate keep their meaning whether or not confidence
    intervals are supplied.

    With ``ci95=None`` every point is weighted equally, which is the correct behaviour for
    a dataset that does not publish error bars.
    """
    if pred.shape != target.shape:
        raise ValueError(f"pred {tuple(pred.shape)} and target {tuple(target.shape)} differ")
    per_point = F.smooth_l1_loss(pred, target, beta=beta, reduction="none")
    if ci95 is None:
        return per_point.mean()
    if ci95.shape != target.shape:
        raise ValueError(f"ci95 {tuple(ci95.shape)} does not match target")
    w = 1.0 / torch.clamp(ci95, min=ci_floor) ** 2
    w = w / w.mean().clamp(min=1e-12)
    return (per_point * w).mean()


def _subsample(
    i: torch.Tensor, j: torch.Tensor, k: int | None,
    generator: torch.Generator | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if k is None or i.numel() <= k:
        return i, j
    sel = torch.randperm(i.numel(), device=i.device, generator=generator)[:k]
    return i[sel], j[sel]


def ranking_pairs(
    target: torch.Tensor,
    assay: torch.Tensor,
    censored: torch.Tensor | None = None,
    max_pairs: int | None = 4096,
    generator: torch.Generator | None = None,
    order: torch.Tensor | None = None,
    equal_order_frac: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return index pairs (i, j) of comparable variants, with target[i] > target[j].

    A pair is comparable when both members come from the same assay, their targets differ,
    and they are not both censored. Returns two index tensors, empty when nothing in the
    batch is comparable, which the caller must handle.

    ``max_pairs`` subsamples uniformly. A batch of n variants from one assay has O(n^2)
    pairs, which is far more comparisons per step than the extra signal justifies.

    ``equal_order_frac`` reserves that share of the budget for pairs of equal mutation
    order. Uniform sampling otherwise offers the head a shortcut: training uses low-order
    variants and fitness falls with mutation count in every assay, so most uniformly drawn
    pairs differ in order and their correct answer is "the shallower one". A head that
    learns only that generalises poorly. Equal-order pairs carry no depth information at
    all, so the only way to rank them is to read the substitutions.

    With ``equal_order_frac = 1.0`` and no equal-order pairs present the result is empty
    and the loss contributes no gradient, so callers that stratify should check the pair
    count rather than assume it.
    """
    if target.ndim != 1:
        raise ValueError(f"target must be 1-D, got {tuple(target.shape)}")
    if assay.shape != target.shape:
        raise ValueError("assay must have one entry per target")
    n = target.numel()
    if n < 2:
        empty = torch.empty(0, dtype=torch.long, device=target.device)
        return empty, empty

    same = assay[:, None] == assay[None, :]
    greater = target[:, None] > target[None, :]
    ok = same & greater
    if censored is not None:
        if censored.shape != target.shape:
            raise ValueError("censored must have one entry per target")
        # Drop only pairs in which both members are at the detection limit. A censored
        # point still orders correctly against a live one.
        both = censored[:, None] & censored[None, :]
        ok = ok & ~both

    if order is None or equal_order_frac <= 0.0:
        return _subsample(*torch.nonzero(ok, as_tuple=True), max_pairs, generator)

    if order.shape != target.shape:
        raise ValueError("order must have one entry per target")
    if not 0.0 <= equal_order_frac <= 1.0:
        raise ValueError(f"equal_order_frac must be in [0, 1], got {equal_order_frac}")

    eq = order[:, None] == order[None, :]
    i_eq, j_eq = torch.nonzero(ok & eq, as_tuple=True)
    if equal_order_frac >= 1.0:
        return _subsample(i_eq, j_eq, max_pairs, generator)

    k_eq = None if max_pairs is None else int(round(max_pairs * equal_order_frac))
    i_eq, j_eq = _subsample(i_eq, j_eq, k_eq, generator)
    k_any = None if max_pairs is None else max(max_pairs - i_eq.numel(), 0)
    i_any, j_any = _subsample(*torch.nonzero(ok, as_tuple=True), k_any, generator)
    return torch.cat([i_eq, i_any]), torch.cat([j_eq, j_any])


def pairwise_ranking_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    assay: torch.Tensor,
    censored: torch.Tensor | None = None,
    max_pairs: int | None = 4096,
    generator: torch.Generator | None = None,
    order: torch.Tensor | None = None,
    equal_order_frac: float = 0.0,
) -> torch.Tensor:
    """RankNet loss over comparable pairs: -log sigmoid(pred_i - pred_j).

    Scale-free and invariant to monotone transformations of the target, so per-assay
    standardisation is not needed for this loss; only the ordering is read. Returns a zero
    that still carries a gradient path when no pair is comparable, so a degenerate batch
    does not break the optimisation step.
    """
    i, j = ranking_pairs(
        target, assay, censored, max_pairs, generator, order, equal_order_frac
    )
    if i.numel() == 0:
        return pred.sum() * 0.0
    return F.softplus(-(pred[i] - pred[j])).mean()


def standardise_per_assay(
    value: torch.Tensor, assay: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Standardise targets to zero mean and unit variance within each assay.

    The ranking loss does not need this, since it reads order alone. It is provided for
    diagnostics that pool across assays, where raw scores would let an assay with a wide
    dynamic range dominate any aggregate.
    """
    out = torch.empty_like(value, dtype=torch.float32)
    for a in torch.unique(assay):
        m = assay == a
        v = value[m].float()
        out[m] = (v - v.mean()) / v.std().clamp(min=eps) if v.numel() > 1 else 0.0
    return out
