"""Latent world model over a frozen sequence encoder.

The model has four parts:

  adapter        trainable map from the frozen encoder state into the latent space
                 the dynamics operate in. The encoder itself is never trained, so
                 the adapter is the only component that shapes the representation.
  dynamics       deterministic predictor of the next latent, h_next = f(h, action).
                 Its target is the adapter's own encoding of the true next state,
                 taken under stop-gradient; there is no moving-average target.
  inverse head   recovers the action from a pair of latents, as a factorised
                 cross-entropy over position and amino acid. The action space is
                 length x 20, so two softmaxes are cheaper than a contrastive
                 objective over the batch.
  SIGReg         pushes the latent distribution towards an isotropic Gaussian.
                 Without a moving-average target this is the only term in the
                 objective that opposes representation collapse.

Two variants are provided. WorldModelB operates on a mean-pooled encoder state.
ResidueWorldModelB operates on per-residue rows, which carry more usable
directions than the pooled state. Collapse diagnostics are in collapse.py.
"""

from __future__ import annotations

import torch
from torch import nn


class SIGReg(nn.Module):
    """Isotropic-Gaussian regularisation via random one-dimensional projections.

    The latent batch is projected onto ``n_proj`` random unit directions, and each
    projection is compared against a standard normal with the Epps-Pulley statistic:
    the squared L2 distance between the empirical and target characteristic
    functions, integrated against a Gaussian weight. Sketching the test along random
    directions keeps it tractable at batch size. A latent that has collapsed
    concentrates its projections, which raises the statistic on every direction at
    once.

    The returned value is also useful as a diagnostic; collapse.py logs it over
    training.
    """

    def __init__(self, n_proj: int = 64, n_freq: int = 16, seed: int = 0) -> None:
        super().__init__()
        self.n_proj = n_proj
        g = torch.Generator().manual_seed(seed)
        # frequencies on a fixed grid; the Gaussian weight is folded into the mean
        self.register_buffer("t", torch.linspace(0.1, 3.0, n_freq))
        self.register_buffer("_g_seed", torch.tensor(seed))
        self._gen = g

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        n, d = h.shape
        # Drawn on CPU from the seeded generator and then moved to the latent's
        # device. A CUDA generator would make the directions device-dependent, so the
        # same run on CPU and GPU would report different values for the same latent.
        w = torch.randn(d, self.n_proj, generator=self._gen, dtype=h.dtype).to(h.device)
        w = w / w.norm(dim=0, keepdim=True).clamp(min=1e-12)
        # Centre globally and divide by one shared scale, never per direction.
        # Standardising each projection to unit variance would destroy the test: a
        # latent whose variance lies in a single direction projects to a scaled
        # Gaussian on every direction, and after per-direction rescaling it is
        # indistinguishable from an isotropic one, so the statistic would read near
        # zero for a fully collapsed latent. For isotropic h with per-element variance
        # s^2 and unit w, w^T h has variance s^2, so the shared scale is what makes
        # the comparison target N(0, 1).
        hc = h - h.mean(0, keepdim=True)
        p = (hc @ w) / (hc.std() + 1e-6)
        # empirical characteristic function at each frequency, against exp(-t^2/2)
        tp = self.t.view(1, 1, -1) * p.unsqueeze(-1)  # (n, n_proj, n_freq)
        re = tp.cos().mean(0) - torch.exp(-0.5 * self.t.pow(2)).view(1, -1)
        im = tp.sin().mean(0)
        weight = torch.exp(-0.5 * self.t.pow(2)).view(1, -1)
        return ((re.pow(2) + im.pow(2)) * weight).sum(-1).mean()


class WorldModelB(nn.Module):
    """Frozen encoder state -> latent -> deterministic one-step dynamics."""

    def __init__(self, d_in: int = 1280, d_model: int = 256, length: int = 256,
                 n_aa: int = 20, d_action: int = 64, hidden: int = 512,
                 seed: int = 0) -> None:
        super().__init__()
        self.d_model = d_model
        self.adapter = nn.Sequential(
            nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, d_model)
        )
        self.pos_emb = nn.Embedding(length, d_action)
        self.aa_emb = nn.Embedding(n_aa, d_action)
        self.dynamics = nn.Sequential(
            nn.Linear(d_model + 2 * d_action, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, d_model),
        )
        # The inverse head reads the latent pair, so the difference between the two
        # states is available to it directly.
        self.inverse = nn.Sequential(
            nn.Linear(2 * d_model, hidden), nn.GELU()
        )
        self.inv_pos = nn.Linear(hidden, length)
        self.inv_aa = nn.Linear(hidden, n_aa)
        # The reward is read off the latent, which gives the warm-up phase a term
        # that shapes the representation before the dynamics loss is switched on.
        self.reward = nn.Sequential(
            nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )
        self.sigreg = SIGReg(seed=seed)

    def encode(self, z: torch.Tensor) -> torch.Tensor:
        return self.adapter(z)

    def step(self, h: torch.Tensor, pos: torch.Tensor, aa: torch.Tensor) -> torch.Tensor:
        """One deterministic transition in latent space. Residual: the action EDITS."""
        a = torch.cat([self.pos_emb(pos), self.aa_emb(aa)], dim=-1)
        return h + self.dynamics(torch.cat([h, a], dim=-1))

    def inverse_logits(self, h_t: torch.Tensor, h_next: torch.Tensor):
        g = self.inverse(torch.cat([h_t, h_next - h_t], dim=-1))
        return self.inv_pos(g), self.inv_aa(g)

    def predict_reward(self, h: torch.Tensor) -> torch.Tensor:
        return self.reward(h).squeeze(-1)


def dynamics_weight(epoch: int, warmup: int, ramp: int) -> float:
    """Return the dynamics-loss weight for an epoch: 0 during warm-up, then a ramp to 1.

    The dynamics loss is computed against a target produced by the same adapter that
    it trains, so a model that optimises it from the first step can reduce it by
    making the target less informative. Holding the weight at zero during warm-up and
    then ramping it in lets the inverse and reward heads shape the latent first.
    """
    if epoch < warmup:
        return 0.0
    if epoch >= warmup + ramp:
        return 1.0
    return (epoch - warmup + 1) / (ramp + 1)


class ResidueWorldModelB(nn.Module):
    """Latent world model over the per-residue encoder state.

    WorldModelB operates on the mean-pooled encoder state, which carries far fewer
    usable directions than the per-residue rows it is pooled from. This variant keeps
    the rows, and its differences from the pooled model follow from that shape:

    adapter      applied per row, so a state is (L, d_model) rather than (d_model,).
    dynamics     an action is one substitution at one position, so the update for a
                 row is conditioned on that row's offset from the mutated site as
                 well as on the action. The offset is bucketed and clamped rather
                 than exact, because a substitution shifts distant rows too and
                 shifts them similarly.
    inverse      the position is read per row as one scalar logit per residue, which
                 the per-residue state makes available and the pooled state does not.
                 The amino acid is a property of the edit as a whole and is read from
                 the mean-pooled difference.
    SIGReg       applied to rows, treating (B * L, d_model) as the sample, so that
                 the regulariser and the rank diagnostics read the same object.
    """

    def __init__(self, d_in: int = 1280, d_model: int = 256, length: int = 1024,
                 n_aa: int = 20, d_action: int = 64, hidden: int = 512,
                 max_offset: int = 64, latent_norm: bool = False,
                 adapter_mode: str = "free", recon: bool = False,
                 seed: int = 0) -> None:
        super().__init__()
        self.d_model = d_model
        self.length = length
        self.max_offset = max_offset
        # latent_norm adds a LayerNorm at the end of the adapter. It is off by
        # default. The inverse and token heads are cross-entropies over logits read
        # linearly off the latent, so scaling the latent up sharpens both softmaxes
        # and lowers both losses without the model learning anything. SIGReg cannot
        # oppose this, because it divides by the batch standard deviation before its
        # normality test and is therefore scale-invariant. A LayerNorm removes the
        # scale direction while leaving the distributional shape that SIGReg governs.
        # adapter_mode selects how much freedom the adapter has. Rank loss in this
        # model occurs inside the adapter's Linear layers during training rather than
        # at initialisation, so the alternatives constrain those layers:
        #
        #   free    Linear -> GELU -> Linear, unconstrained. The default.
        #   orth    a single Linear carrying an orthogonal parametrisation, with no
        #           hidden layer. A semi-orthogonal map cannot lower the effective
        #           rank of its input's covariance: W Cov(z) W^T has the same spectrum
        #           restricted to W's row space, and the bias moves the mean without
        #           touching the covariance. The hidden layer and GELU are dropped
        #           because an optimiser under a low-rank target can route around the
        #           orthogonality constraint by saturating the nonlinearity. All
        #           nonlinear capacity remains in the dynamics, inverse and reward
        #           heads.
        #   frozen  the free adapter held at its initial values. A control: it bounds
        #           how much preservation is attributable to the adapter's training.
        if adapter_mode not in {"free", "orth", "frozen"}:
            raise ValueError(f"adapter_mode must be free|orth|frozen, got {adapter_mode!r}")
        self.adapter_mode = adapter_mode
        ln = [nn.LayerNorm(d_model)] if latent_norm else []
        if adapter_mode == "orth":
            from torch.nn.utils.parametrizations import orthogonal  # noqa: PLC0415
            self.adapter = nn.Sequential(nn.Linear(d_in, d_model), *ln)
            orthogonal(self.adapter[0])
        else:
            self.adapter = nn.Sequential(
                nn.Linear(d_in, hidden), nn.GELU(), nn.Linear(hidden, d_model), *ln,
            )
            if adapter_mode == "frozen":
                for q in self.adapter.parameters():
                    q.requires_grad_(False)
        # Optional input-reconstruction head, off by default. The other terms in the
        # objective need very few directions: the inverse position task is solved
        # almost immediately, the reward is one-dimensional, and the token head is
        # shared across rows. Linear reconstruction of the encoder row from the latent
        # is the one term whose optimum is the input's principal subspace, so it asks
        # the latent to span its input.
        self.decode = nn.Linear(d_model, d_in) if recon else None
        self.pos_emb = nn.Embedding(length, d_action)
        self.aa_emb = nn.Embedding(n_aa, d_action)
        # 2 * max_offset + 1 signed buckets, plus one shared bucket for offsets
        # beyond max_offset in either direction.
        self.off_emb = nn.Embedding(2 * max_offset + 2, d_action)
        self.dynamics = nn.Sequential(
            nn.Linear(d_model + 3 * d_action, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, d_model),
        )
        self.inverse = nn.Sequential(
            nn.Linear(2 * d_model, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )
        self.inv_aa = nn.Sequential(
            nn.Linear(2 * d_model, hidden), nn.GELU(), nn.Linear(hidden, n_aa)
        )
        self.reward = nn.Sequential(
            nn.Linear(d_model, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )
        # Masked-token readout: predicting the residue identity at every position asks
        # for L x 20 bits and cannot be satisfied by a low-rank latent.
        self.token = nn.Linear(d_model, n_aa)
        self.sigreg = SIGReg(seed=seed)

    def token_logits(self, h: torch.Tensor) -> torch.Tensor:
        """`(B, L, d_model)` -> `(B, L, n_aa)`, one residue prediction per row."""
        return self.token(h)

    def encode(self, z: torch.Tensor) -> torch.Tensor:
        """`(B, L, d_in)` -> `(B, L, d_model)`."""
        if z.ndim != 3:
            raise ValueError(f"expected (B, L, d_in), got {tuple(z.shape)}")
        return self.adapter(z)

    def _offset_bucket(self, length: int, pos: torch.Tensor) -> torch.Tensor:
        """Signed, clamped row offset from the mutated site -> embedding index."""
        rows = torch.arange(length, device=pos.device).view(1, -1)
        off = rows - pos.view(-1, 1)
        far = off.abs() > self.max_offset
        idx = off.clamp(-self.max_offset, self.max_offset) + self.max_offset
        return idx.masked_fill(far, 2 * self.max_offset + 1)

    def step(self, h: torch.Tensor, pos: torch.Tensor, aa: torch.Tensor) -> torch.Tensor:
        """One deterministic transition. Residual, per row: the action EDITS the state."""
        b, length, _ = h.shape
        a = torch.cat([self.pos_emb(pos), self.aa_emb(aa)], dim=-1)  # (B, 2*d_action)
        a = a.unsqueeze(1).expand(b, length, a.shape[-1])
        o = self.off_emb(self._offset_bucket(length, pos))           # (B, L, d_action)
        return h + self.dynamics(torch.cat([h, a, o], dim=-1))

    def inverse_logits(self, h_t: torch.Tensor, h_next: torch.Tensor):
        pair = torch.cat([h_t, h_next - h_t], dim=-1)        # (B, L, 2*d_model)
        pos_logits = self.inverse(pair).squeeze(-1)          # (B, L) -- one per residue
        aa_logits = self.inv_aa(pair.mean(1))                # (B, n_aa)
        return pos_logits, aa_logits

    def predict_reward(self, h: torch.Tensor) -> torch.Tensor:
        return self.reward(h.mean(1)).squeeze(-1)

    def reconstruct(self, h: torch.Tensor) -> torch.Tensor:
        """`(B, L, d_model)` -> `(B, L, d_in)`. Raises if the decoder is off."""
        if self.decode is None:
            raise ValueError("model was built without recon=True")
        return self.decode(h)

    def rows(self, h: torch.Tensor) -> torch.Tensor:
        """`(B, L, d)` -> `(B * L, d)`, the sample SIGReg and the rank gate both use."""
        return h.reshape(-1, h.shape[-1])

    def contrastive(self, h_t: torch.Tensor, h_next: torch.Tensor,
                    pos: torch.Tensor, aa: torch.Tensor,
                    temperature: float = 0.1) -> torch.Tensor:
        """Action-contrastive objective over the actions present in the batch.

        Each row predicts its own next state under its own action and must match it
        better than the predictions made under every other action in the batch. This
        is an InfoNCE over the batch's actions with the true action as the positive:

            logits[i, j] = -|| step(h_t[i], a_j) - h_next[i] ||^2 / temperature

        with the diagonal as the target. A collapsed latent cannot satisfy it: if
        different actions produce nearly the same prediction, every logit in a row is
        nearly equal and the loss stays at log(B). Separating B actions requires
        enough directions to tell them apart.

        The cost is B times the dynamics head per batch, so it is computed over a
        subsample of the batch of size ``n_neg`` rather than the whole batch.
        """
        b = h_t.shape[0]
        n = min(b, 32)
        idx = torch.randperm(b, device=h_t.device)[:n]
        ht, hn = h_t[idx], h_next[idx]
        # predictions of every one of the n states under every one of the n actions
        preds = torch.stack([
            self.step(ht, pos[idx][j].expand(n), aa[idx][j].expand(n))
            for j in range(n)
        ], dim=1)                                        # (n, n_actions, L, d)
        d2 = (preds - hn.unsqueeze(1)).pow(2).flatten(2).sum(-1)   # (n, n_actions)
        logits = -d2 / max(temperature, 1e-6)
        target = torch.arange(n, device=h_t.device)
        return nn.functional.cross_entropy(logits, target)
