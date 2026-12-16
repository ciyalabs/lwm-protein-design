"""One-step accuracy and multi-step rollout error growth for the latent dynamics.

These measurements ask whether the dynamics head is useful: can it predict where a
mutation lands in latent space, and does that prediction survive being applied
repeatedly to its own output?

Results are reported relative to an identity baseline that predicts no change. A
variant differs from its parent at one residue out of hundreds, so the next state is
very close to the current one and "predict no change" is a strong predictor under any
absolute error measure. Below 1 the dynamics head beats that baseline; at or above 1
it does not, whatever the raw mean squared error looks like.

Reward error is measured through the predicted latent against the true latent, since
that difference is what a planner consumes. A model can be mediocre in latent space
and accurate in reward space when its errors are orthogonal to the reward head's
sensitive directions, and the reverse is equally possible.

A k-step chain is a path in the transition graph: variants v_0 -> ... -> v_k where
each step adds one substitution and every intermediate variant is measured. The model
is rolled forward from encode(v_0) through the k actions without being re-anchored,
and compared against encode(v_k). Re-anchoring at each step would measure one-step
error k times over.

Chains are drawn from the evaluated assay's own transition graph. The model is
per-protein, since its adapter and position embedding are fitted to one protein's
states, so it cannot be rolled out on a protein it was not trained on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Chain:
    """Paths of equal length k through the transition graph."""

    start: np.ndarray      # (n,) state index of v_0
    end: np.ndarray        # (n,) state index of v_k
    actions: np.ndarray    # (n, k, 2) columns are (position, amino-acid index)

    @property
    def k(self) -> int:
        return self.actions.shape[1]

    def __len__(self) -> int:
        return len(self.start)


def build_chains(tr, k: int, max_chains: int = 2000, seed: int = 0) -> Chain:
    """Sample up to ``max_chains`` paths of exactly k steps from a transition graph.

    Walks forward from a random start, choosing one outgoing edge at a time. Every
    intermediate variant is a measured one, because an edge exists only where both
    endpoints were encoded, so a k-step chain is k real mutations rather than an
    extrapolation through unobserved states.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    rng = np.random.default_rng(seed)
    out: dict[int, list[int]] = {}
    for i, (s, d) in enumerate(zip(tr.src, tr.dst)):
        out.setdefault(int(s), []).append(i)
    if not out:
        return Chain(np.zeros(0, np.int64), np.zeros(0, np.int64),
                     np.zeros((0, k, 2), np.int64))

    starts = np.array(sorted(out))
    rng.shuffle(starts)
    chains, acts = [], []
    # Try each start once. A walk that cannot reach k steps is dropped rather than
    # padded, so every returned chain is exactly k real mutations.
    for s0 in starts:
        node, path = int(s0), []
        for _ in range(k):
            edges = out.get(node)
            if not edges:
                break
            e = edges[rng.integers(len(edges))]
            path.append((int(tr.position[e]), int(tr.aa[e])))
            node = int(tr.dst[e])
        if len(path) == k:
            chains.append((int(s0), node))
            acts.append(path)
        if len(chains) >= max_chains:
            break
    if not chains:
        return Chain(np.zeros(0, np.int64), np.zeros(0, np.int64),
                     np.zeros((0, k, 2), np.int64))
    return Chain(
        np.array([c[0] for c in chains], np.int64),
        np.array([c[1] for c in chains], np.int64),
        np.array(acts, np.int64),
    )


@torch.no_grad()
def one_step(model, z_src: torch.Tensor, z_dst: torch.Tensor,
             pos: torch.Tensor, aa: torch.Tensor,
             y_true: torch.Tensor | None = None) -> dict:
    """Return one-step latent error against the encoder, and reward error through it."""
    model.eval()
    h_t = model.encode(z_src)
    h_next = model.encode(z_dst)
    pred = model.step(h_t, pos, aa)

    flat = (lambda x: x.flatten(1)) if h_next.ndim == 3 else (lambda x: x)
    err = (flat(pred) - flat(h_next)).pow(2).sum(-1)
    null = (flat(h_t) - flat(h_next)).pow(2).sum(-1)

    r_pred = model.predict_reward(pred)
    r_true = model.predict_reward(h_next)
    r_null = model.predict_reward(h_t)

    out = {
        "n": int(len(err)),
        "latent_mse": float(err.mean()),
        "identity_latent_mse": float(null.mean()),
        "latent_vs_identity": float(err.mean() / null.mean().clamp(min=1e-12)),
        # The quantity a planner consumes: reward through the predicted latent.
        "reward_mae_through_predicted": float((r_pred - r_true).abs().mean()),
        "reward_mae_identity": float((r_null - r_true).abs().mean()),
        "reward_vs_identity": float(
            (r_pred - r_true).abs().mean() / (r_null - r_true).abs().mean().clamp(min=1e-12)
        ),
        "reward_corr_predicted_vs_true": _corr(r_pred, r_true),
    }
    if y_true is not None:
        # Compared against the measured fitness as well as the head's own output, since a
        # head that is wrong about the assay can still be self-consistent.
        out["reward_mae_vs_measured_through_predicted"] = float((r_pred - y_true).abs().mean())
        out["reward_mae_vs_measured_through_true"] = float((r_true - y_true).abs().mean())
        out["reward_corr_vs_measured_through_predicted"] = _corr(r_pred, y_true)
        out["reward_corr_vs_measured_through_true"] = _corr(r_true, y_true)
    model.train()
    return out


def _corr(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.flatten().double()
    b = b.flatten().double()
    a = a - a.mean()
    b = b - b.mean()
    den = (a.norm() * b.norm()).clamp(min=1e-12)
    return float((a @ b) / den)


@torch.no_grad()
def rollout(model, gather, chain: Chain, device) -> dict:
    """Roll k steps from encode(v_0) without re-anchoring, then compare with encode(v_k).

    ``gather(rows)`` returns the encoder states for the given state indices, so this
    works the same way on an in-memory table and on a disk-backed memmap.
    """
    model.eval()
    z0 = gather(chain.start)
    zk = gather(chain.end)
    h = model.encode(z0)
    h_true_k = model.encode(zk)
    h0 = h.clone()

    for step in range(chain.k):
        pos = torch.as_tensor(chain.actions[:, step, 0], device=device)
        aa = torch.as_tensor(chain.actions[:, step, 1], device=device)
        h = model.step(h, pos, aa)          # fed its own output, never re-anchored

    flat = (lambda x: x.flatten(1)) if h.ndim == 3 else (lambda x: x)
    err = (flat(h) - flat(h_true_k)).pow(2).sum(-1)
    null = (flat(h0) - flat(h_true_k)).pow(2).sum(-1)

    r_roll = model.predict_reward(h)
    r_true = model.predict_reward(h_true_k)
    r_null = model.predict_reward(h0)
    model.train()
    return {
        "k": chain.k,
        "n_chains": len(chain),
        "latent_mse": float(err.mean()),
        "identity_latent_mse": float(null.mean()),
        "latent_vs_identity": float(err.mean() / null.mean().clamp(min=1e-12)),
        "reward_mae": float((r_roll - r_true).abs().mean()),
        "reward_mae_identity": float((r_null - r_true).abs().mean()),
        "reward_vs_identity": float(
            (r_roll - r_true).abs().mean() / (r_null - r_true).abs().mean().clamp(min=1e-12)
        ),
        "reward_corr": _corr(r_roll, r_true),
    }
