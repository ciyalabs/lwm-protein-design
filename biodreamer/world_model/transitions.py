"""Single-mutation transitions (z_t, action, z_next) built from a DMS assay.

A world model needs (state, action, next state). A deep mutational scanning assay
gives measured variants, so a transition exists wherever two measured variants differ
by exactly one substitution and one variant's mutation set is a subset of the other's.
For example A24G -> A24G:L56P is the action "substitute P at position 56".

State representation. ``state="pooled"`` uses the mean-pooled encoder output, which is
what the reward model consumes. ``state="residue"`` uses the full per-residue latent
of shape (L, d), read from a cache on disk.

The per-residue cache stores the full tensor rather than a reconstruction. Two cheaper
alternatives are rejected by this module rather than offered as options:

1. Wild-type rows with the mutated rows substituted in. The cosine similarity to the
   true state looks excellent, but only because both vectors are dominated by the wild
   type. Measured against the displacement that distinguishes one variant from
   another, such a reconstruction keeps a small fraction of it and points in a
   different direction.

2. A window of fixed radius around each mutation. A substitution's effect on the
   pooled vector is a diffuse, chain-wide shift rather than a local one, so a window
   recovers only part of the displacement on a long sequence. It looks adequate on a
   short sequence only because the window already covers most of the chain.

A model trained on either shortcut would fit a shadow of the transition while
cosine-based diagnostics reported success.

Coverage. The transition structure depends only on the assay's mutant strings, so
``transition_index`` computes it without any cache. This matters because a cache built
for another purpose typically excludes most low-order variants, which are precisely
the parents of transitions, and reading transitions out of such a cache loses most of
them. Encoding exactly the variants the index names closes that gap by construction.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from biodreamer.protein_dreamer.cache import sequence_hash
from biodreamer.reward.data import detection_limits, load_assay

CACHE = Path("data/processed/pooled_cache")
RESIDUE_CACHE = Path("data/processed/residue_cache")
BACKBONE = "westlake-repl_SaProt_650M_AF2"
AA = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {a: i for i, a in enumerate(AA)}


@dataclass
class Transitions:
    """One assay's transitions, as index arrays into `z`."""

    z: np.ndarray  # pooled: (n_variants, d). residue: (n_variants, L, d), may be a memmap
    src: np.ndarray  # (n_trans,) index of z_t
    dst: np.ndarray  # (n_trans,) index of z_{t+1}
    position: np.ndarray  # (n_trans,) 0-based residue index of the action
    aa: np.ndarray  # (n_trans,) amino-acid index of the action
    score: np.ndarray  # (n_variants,) measured fitness, for the reward term
    assay: str
    length: int
    coverage: float  # share of the assay's VARIANTS that had an exact cached state
    state: str = "pooled"  # "pooled" or "residue"
    # Share of the assay's formable transitions that survived the cache filter. This is
    # not the same quantity as `coverage` above: a cache scoped to transition endpoints
    # stores few of the assay's variants, giving a low variant-level coverage, while
    # losing no transitions at all. Reading the variant-level number as if it were the
    # transition-level one makes a complete cache look starved.
    transition_coverage: float = float("nan")
    # (n_states, L) amino-acid index per residue, for the masked-token loss. Carried
    # here rather than re-derived in the training loop so that the row order cannot
    # drift from `z`.
    tokens: np.ndarray | None = None
    # Global variant indices, so that (used[src[i]], used[dst[i]]) names an edge in a
    # way that is comparable across builds. Two builds of the same assay with different
    # transition caps have different local index spaces, and comparing those directly
    # would match unrelated edges.
    used: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.src)

    @property
    def per_residue(self) -> bool:
        return self.z.ndim == 3


def _parse(mut: str) -> tuple[int, int]:
    """'A24G' -> (23, index of G). Positions are 1-based in the assay files."""
    return int(mut[1:-1]) - 1, AA_INDEX[mut[-1]]


def transition_index(assay: str, present: set[str] | None = None,
                     max_transitions: int | None = None, seed: int = 0):
    """Return the transition structure of an assay from its mutant strings alone.

    No encoder cache is needed. ``present`` filters to variants whose state is available,
    and passing None asks what the assay could yield if every needed variant were encoded.
    An encoding step can call this with None to decide what to encode, which gives the
    resulting cache full coverage by construction.

    Returns (used, src, dst, pos, aa, coverage), where src and dst index ``used``.
    """
    a = load_assay(assay, detection_limits())
    index = {}
    for i, (m, s) in enumerate(zip(a.mutant, a.sequence)):
        if present is not None and sequence_hash(s) not in present:
            continue
        index[frozenset(str(m).split(":"))] = i
    coverage = len(index) / max(len(a.mutant), 1)

    src, dst, pos, aa = [], [], [], []
    for muts, j in index.items():
        if not muts:
            continue
        for added in muts:
            parent = index.get(muts - {added})
            if parent is None:
                continue
            p_, c = _parse(added)
            src.append(parent)
            dst.append(j)
            pos.append(p_)
            aa.append(c)

    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    pos = np.asarray(pos, dtype=np.int64)
    aa = np.asarray(aa, dtype=np.int64)
    if max_transitions is not None and len(src) > max_transitions:
        keep = np.random.default_rng(seed).choice(
            len(src), size=max_transitions, replace=False
        )
        src, dst, pos, aa = src[keep], dst[keep], pos[keep], aa[keep]

    # Only the variants a transition touches need a state. Everything downstream,
    # including the encode, is scoped to these.
    used = np.unique(np.concatenate([src, dst])) if len(src) else np.zeros(0, np.int64)
    remap = np.full(len(a.mutant), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    return used, remap[src], remap[dst], pos, aa, coverage


def build(assay: str, max_transitions: int | None = None, seed: int = 0,
          state: str = "pooled", mmap: bool = True) -> Transitions:
    """Build transitions with their endpoint states loaded.

    ``state="residue"`` returns z of shape (n_used, L, d), memory-mapped by default: a
    per-residue state table for a large assay runs to tens of gigabytes and will not fit
    in memory.
    """
    if state not in ("pooled", "residue"):
        raise ValueError(f"state must be 'pooled' or 'residue', got {state!r}")
    a = load_assay(assay, detection_limits())

    tokens = None
    if state == "pooled":
        z = np.load(CACHE / f"{BACKBONE}__{assay}.npz")
        row = {k: i for i, k in enumerate(z["keys"])}
        emb = z["emb"]
        used, src, dst, pos, aa, coverage = transition_index(
            assay, set(row), max_transitions, seed
        )
        states = np.stack(
            [emb[row[sequence_hash(s)]] for s in a.sequence[used]]
        ).astype(np.float32)
    else:
        keys_path = RESIDUE_CACHE / f"{BACKBONE}__{assay}.keys.npy"
        data_path = RESIDUE_CACHE / f"{BACKBONE}__{assay}.npy"
        if not keys_path.exists() or not data_path.exists():
            raise FileNotFoundError(
                f"{data_path} missing -- run\n"
                f"  python -I scripts/encode_residue_states.py --assay {assay}"
            )
        keys = np.load(keys_path)
        row = {k: i for i, k in enumerate(keys)}
        used, src, dst, pos, aa, coverage = transition_index(
            assay, set(row), max_transitions, seed
        )
        full = np.load(data_path, mmap_mode="r" if mmap else None)
        # The cache rows are usually already in transition_index order, but a transition cap
        # or a partial encode can reorder them, so look each row up rather than assuming the
        # two orderings agree.
        want = np.array([row[sequence_hash(s)] for s in a.sequence[used]])
        states = full[want] if not mmap else _MmapRows(full, want)
        tokens = np.array(
            [[AA_INDEX.get(c, 0) for c in str(s)] for s in a.sequence[used]], np.int64
        )

    # How many transitions this assay could form if every variant were cached. Cheap
    # enough to compute rather than assume, even for a million variants.
    _, src_all, _, _, _, _ = transition_index(assay, present=None)
    n_formable = len(src_all) if max_transitions is None else min(
        len(src_all), max_transitions
    )

    return Transitions(
        z=states,
        src=src,
        dst=dst,
        position=pos,
        aa=aa,
        score=a.score[used].astype(np.float32),
        assay=assay,
        length=len(str(a.sequence[0])),
        coverage=coverage,
        state=state,
        transition_coverage=len(src) / max(n_formable, 1),
        tokens=tokens,
        used=used,
    )


class _MmapRows:
    """A reordered view of a memmap that reads only the rows asked for.

    ``full[want]`` on a memmap is fancy indexing, which materialises every selected row at
    once and can exhaust memory. This keeps the mapping lazy, so a batch of n states costs
    n row reads.
    """

    def __init__(self, full: np.ndarray, want: np.ndarray) -> None:
        self._full = full
        self._want = want
        self.ndim = full.ndim
        self.shape = (len(want),) + full.shape[1:]
        self.dtype = full.dtype

    def __len__(self) -> int:
        return len(self._want)

    def __getitem__(self, key):
        idx = self._want[key]
        if np.isscalar(idx):
            return self._full[idx]
        # Sort before reading so the memmap is touched in file order, then restore order.
        order = np.argsort(idx)
        out = np.empty((len(idx),) + self._full.shape[1:], self._full.dtype)
        out[order] = self._full[idx[order]]
        return out


def split(n: int, seed: int = 0, frac_val: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Transition-level train/validation split."""
    perm = np.random.default_rng(seed).permutation(n)
    cut = int(n * (1.0 - frac_val))
    return perm[:cut], perm[cut:]
