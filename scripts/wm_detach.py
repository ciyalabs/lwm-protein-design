"""E5: is the cost of the inverse-dynamics head carried by its encoder gradient?

Two earlier explanations for that cost do not survive measurement. The pooled latent
never encodes the mutated position, so nothing is crowded out of it, and making the
inverse task learnable does not remove the cost either.

This experiment separates what remains by training the inverse head on latents
detached at both ends, so that its gradient never reaches the encoder, and asking
whether precision recovers.

Both outcomes are informative:

    precision recovers    the cost travels through the encoder gradient, that is, the
                          inverse head reshapes the representation. A shared-optimiser
                          explanation is then ruled out, since AdamW is per-parameter
                          and a head that merely receives gradient cannot perturb the
                          encoder's own update.
    precision still lost  the cost does not travel through the encoder gradient,
                          leaving only shared-optimiser or capacity explanations.

The detached per-position arm doubles as a harness check: with both ends detached the
encoder gradient is identical to the reward-only arm's, so the two should agree to
within the float noise their differing random-number consumption produces. The extra
head changes the order of initialisation draws, so they are not expected to match to
the last digit.

Writes results/wm_detach{BD_TAG}.json.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))

import wm_perpos as P                                     # noqa: E402
import wm_thesis as W                                     # noqa: E402
from biodreamer.eval.potts import PottsLandscape          # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TAG = os.environ.get("BD_TAG", "")
OUT_JSON = ROOT / "results" / f"wm_detach{TAG}.json"
DEV = W.DEV
L, R = W.N_SITES, W.N_RES
DIMS = tuple(int(x) for x in os.environ.get("BD_DIMS", "64,128").split(","))
_sl = os.environ.get("BD_SEED_LIST")
SEEDS = [int(x) for x in _sl.split(",")] if _sl else list(range(5))
N_TRAIN = int(os.environ.get("BD_NTRAIN", "4000"))
N_TEST = int(os.environ.get("BD_NTEST", "20000"))
TOPK = 100

# (name, lam_inv, pp_inv, detach_src, detach_tgt)
#   detach_src=1 means the inverse head's gradient cannot reach the encoder via Za
#   detach_tgt=1 is what the earlier arms did to Zb
ARMS = [
    ("direct", 0.0, 0, 0, 1),
    ("inv", 1.0, 0, 0, 1),            # Pooled inverse head, gradient reaches the encoder.
    ("inv-pp", 1.0, 1, 0, 1),         # Per-position inverse head, gradient reaches the encoder.
    ("inv-detach", 1.0, 0, 1, 1),     # pooled head, no encoder gradient
    ("inv-pp-detach", 1.0, 1, 1, 1),  # per-position head, no encoder gradient
]
_wa = os.environ.get("BD_ARMS")
if _wa:
    ARMS = [a for a in ARMS if a[0] in _wa.split(",")]


def fit(d, seed, lam_inv, pp_inv, detach_src, detach_tgt,
        Str, ytr, Sa, Sb, pos, res) -> P.System:
    """Train one arm. The same procedure as wm_perpos.fit, with one extra flag.

    Kept separate rather than editing wm_perpos.py, whose arms serve as a reproduction
    check and must keep producing identical numbers.
    """
    torch.manual_seed(seed)
    m = P.System(d, pp_inv=bool(pp_inv)).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    n, bs = len(ytr), 256
    for _ in range(W.EPOCHS):
        idx = torch.randperm(n, device=DEV)
        for k in range(0, n, bs):
            b = idx[k:k + bs]
            opt.zero_grad()
            Z = m.enc(Str[b])
            loss = nn.functional.mse_loss(m.reward(m.pool(Z)).squeeze(-1), ytr[b])
            if lam_inv:
                jb = idx[k:k + bs] % len(pos)
                Za_raw, Zb_raw = m.enc(Sa[jb]), m.enc(Sb[jb])
                Za = Za_raw.detach() if detach_src else Za_raw
                Zb = Zb_raw.detach() if detach_tgt else Zb_raw
                if pp_inv:
                    pl, rl = m.inverse_pp(Za, Zb)
                else:
                    o = m.inv(torch.cat([Za.mean(1), Zb.mean(1)], -1))
                    pl, rl = o[:, :L], o[:, L:]
                loss = loss + lam_inv * (
                    nn.functional.cross_entropy(pl, pos[jb])
                    + nn.functional.cross_entropy(rl, res[jb]))
            loss.backward()
            opt.step()
    return m.eval()


def run_cell(d: int, seed: int) -> list[dict]:
    pl = PottsLandscape.random(n_sites=L, n_residues=R, coupling_strength=1.0, seed=seed)
    alpha = list(pl.alphabet)
    rng = np.random.default_rng(seed)
    S = rng.integers(0, R, size=(N_TRAIN + N_TEST, L))
    y = pl.fitness_many(["".join(alpha[i] for i in r) for r in S])
    tr, te = slice(0, N_TRAIN), slice(N_TRAIN, None)
    Sa = S[tr].copy()
    pos = rng.integers(0, L, size=N_TRAIN)
    res = rng.integers(0, R, size=N_TRAIN)
    Sb = Sa.copy()
    Sb[np.arange(N_TRAIN), pos] = res

    # Held-out transitions, built the same way as in wm_inv_probe.
    h = min(4096, N_TEST)
    base = S[te][:h].copy()
    hpos = rng.integers(0, L, size=h)
    hres = rng.integers(0, R, size=h)
    hnext = base.copy()
    hnext[np.arange(h), hpos] = hres

    t = lambda a: torch.tensor(a, device=DEV)                               # noqa: E731
    Str, Ste = t(S[tr]), t(S[te])
    mu, sd = y[tr].mean(), (y[tr].std() or 1.0)
    ytr = torch.tensor((y[tr] - mu) / sd, dtype=torch.float32, device=DEV)

    rows = []
    for arm, li, pp, ds, dt in ARMS:
        m = fit(d, seed, li, pp, ds, dt, Str, ytr, t(Sa), t(Sb), t(pos), t(res))
        with torch.no_grad():
            p = torch.cat([m.predict_reward(Ste[k:k + 4096]).cpu()
                           for k in range(0, len(Ste), 4096)]).numpy()
        ap, ar, _ = P.inverse_accuracy(m, bool(pp), base, hnext, hpos, hres)
        k = min(TOPK, len(y[te]))
        top = set(np.argsort(-y[te])[:k].tolist())
        row = {"d": d, "seed": seed, "arm": arm, "lam_inv": li, "pp_inv": pp,
               "detach_src": ds, "detach_tgt": dt,
               "precision_at_k": len([i for i in np.argsort(-p)[:k] if i in top]) / k,
               "spearman": float(spearmanr(p, y[te]).statistic),
               "inv_acc_pos": ap, "inv_acc_res": ar,
               "inv_chance_pos": 1.0 / L, "inv_chance_res": 1.0 / R,
               "n_params": sum(q.numel() for q in m.parameters())}
        rows.append(row)
        print(f"  d={d:4d} seed={seed} {arm:14} p@{TOPK}={row['precision_at_k']:.3f} "
              f"inv_acc={ap:.4f}/{ar:.4f} rho={row['spearman']:+.3f}", flush=True)
    return rows


def main() -> None:
    print(f"  E5 detach both ends: Potts L={L}, N_train={N_TRAIN}, "
          f"epochs={W.EPOCHS}, dev={DEV}")
    rows = []
    for d in DIMS:
        for seed in SEEDS:
            rows.extend(run_cell(d, seed))
    OUT_JSON.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"wrote {OUT_JSON.relative_to(ROOT)}  ({len(rows)} rows)")


if __name__ == "__main__":
    main()
