"""Diagnostics for representation collapse in the latent world model.

Latent prediction without a masked-language-modelling anchor is prone to collapse on
protein data, and this model has no exponential-moving-average target, so the health
of the representation is measured rather than assumed.

The diagnostics are written on the representation rather than on the objective. A
collapsed model has a low prediction loss, because predicting a constant is easy when
the target is nearly constant, so a training loss moving in the right direction is
consistent with total collapse.
"""

from __future__ import annotations

import numpy as np
import torch


def effective_rank(h: np.ndarray) -> float:
    """Return exp(entropy of the normalised eigenspectrum) of the sample covariance.

    This is the participation ratio of variance across directions. Hard rank counts
    non-zero eigenvalues and so reports d for a latent whose variance sits almost
    entirely in two directions; effective rank reports about 2.
    """
    x = h - h.mean(0, keepdims=True)
    s = np.linalg.svd(x, compute_uv=False)
    ev = s**2
    tot = ev.sum()
    if tot <= 0:
        return 0.0
    p = ev / tot
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


@torch.no_grad()
def diagnostics(model, z: torch.Tensor, src, dst, pos, aa, limit: int = 4096) -> dict:
    """Collapse diagnostics for a pooled state table, logged once per epoch."""
    model.eval()
    n = min(limit, len(src))
    h = model.encode(z)
    h_t, h_next = h[src[:n]], h[dst[:n]]
    pred = model.step(h_t, pos[:n], aa[:n])

    # An SVD of the full state table is O(n d^2) and n can reach tens of thousands. A
    # fixed-size sample has an eigenspectrum of the same shape, which keeps this cheap
    # enough to run every epoch.
    hn = h[:limit].detach().cpu().numpy()
    er = effective_rank(hn)
    ratio = er / hn.shape[1]
    # The input's effective rank, which bounds what the adapter can preserve. Every
    # variant of one protein is a near-identical sequence, so the frozen encoder places
    # them in a small subspace around the wild type and the input rank is far below
    # d_model. A latent cannot span more directions than its input has, so a ratio
    # against d_model is uninformative here; the ratio against the input is not.
    zr = effective_rank(z[:limit].detach().cpu().numpy())

    lp, la = model.inverse_logits(h_t, h_next)
    pos_acc = (lp.argmax(-1) == pos[:n]).double().mean().item()
    aa_acc = (la.argmax(-1) == aa[:n]).double().mean().item()

    # Control: a predictor that ignores the action and returns the current state. If it
    # scores as well, the dynamics head has learned nothing.
    err = (pred - h_next).pow(2).sum(-1)
    null = (h_t - h_next).pow(2).sum(-1)
    scale = h_next.var(0).sum().clamp(min=1e-12)

    model.train()
    return {
        "latent_effective_rank": er,
        "latent_effective_rank_ratio": ratio,
        "input_effective_rank": zr,
        "rank_preserved_vs_input": er / max(zr, 1e-9),
        "latent_dim": float(hn.shape[1]),
        "sigreg_stat": float(model.sigreg(h[:limit]).item()),
        "inverse_position_top1": pos_acc,
        "inverse_aa_top1": aa_acc,
        "one_step_mse": float(err.mean().item()),
        "identity_baseline_mse": float(null.mean().item()),
        # Below 1 the dynamics head beats the no-change control; at or above 1 it does not.
        "one_step_vs_identity": float((err.mean() / null.mean().clamp(min=1e-12)).item()),
        "one_step_normalised": float((err.mean() / scale).item()),
        "latent_std": float(h.std().item()),
    }


@torch.no_grad()
def residue_diagnostics(model, z_src: torch.Tensor, z_dst: torch.Tensor,
                        pos: torch.Tensor, aa: torch.Tensor,
                        row_limit: int = 20000) -> dict:
    """Collapse diagnostics for the per-residue state.

    ``diagnostics`` takes a pooled state table and index arrays into it. A per-residue
    state table runs to tens of gigabytes per assay and lives on disk, so this function
    takes the two batches of states the caller has already gathered.

    Ranks are measured on rows, (B * L, d), for both the latent and the input, which is
    the same object the regulariser is applied to. Measuring a per-state pooled vector
    instead would re-pool the state and reintroduce the rank loss that the per-residue
    format exists to avoid.
    """
    model.eval()
    h_t = model.encode(z_src)
    h_next = model.encode(z_dst)
    pred = model.step(h_t, pos, aa)

    rows = model.rows(h_next)
    in_rows = z_dst.reshape(-1, z_dst.shape[-1])
    if len(rows) > row_limit:
        # The SVD is O(n d^2) and n = B * L can reach tens of thousands for a long sequence;
        # a fixed sample keeps the eigenspectrum's shape at a bounded cost.
        sel = torch.randperm(len(rows), device=rows.device)[:row_limit]
        rows, in_rows = rows[sel], in_rows[sel]
    hn = rows.float().cpu().numpy()
    zr = effective_rank(in_rows.float().cpu().numpy())
    er = effective_rank(hn)

    lp, la = model.inverse_logits(h_t, h_next)
    pos_acc = (lp.argmax(-1) == pos).double().mean().item()
    aa_acc = (la.argmax(-1) == aa).double().mean().item()

    err = (pred - h_next).pow(2).flatten(1).sum(-1)
    null = (h_t - h_next).pow(2).flatten(1).sum(-1)
    scale = h_next.flatten(1).var(0).sum().clamp(min=1e-12)

    model.train()
    return {
        "latent_effective_rank": er,
        "latent_effective_rank_ratio": er / hn.shape[1],
        "input_effective_rank": zr,
        # Effective rank of the latent rows relative to that of the input rows.
        "rank_preserved_vs_input": er / max(zr, 1e-9),
        "latent_dim": float(hn.shape[1]),
        "sigreg_stat": float(model.sigreg(rows).item()),
        "inverse_position_top1": pos_acc,
        "inverse_aa_top1": aa_acc,
        "one_step_mse": float(err.mean().item()),
        "identity_baseline_mse": float(null.mean().item()),
        "one_step_vs_identity": float((err.mean() / null.mean().clamp(min=1e-12)).item()),
        "one_step_normalised": float((err.mean() / scale).item()),
        "latent_std": float(h_next.std().item()),
    }
