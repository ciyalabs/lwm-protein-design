"""Training splits for the reward head.

Three concerns are handled here, each of which fails silently if it is got wrong.

Instance separation. splits/heldout.yaml bans the ProteinGym assays that contain the
landscapes used for evaluation. A ``benchmark`` instance may train on them, which
keeps its numbers comparable with published work; a ``planning`` instance may not, and
it is the only instance permitted to produce an evaluation result. The assay list is
derived from the registry here rather than written by hand, and the leakage checks
verify it independently.

Generalisation protocol. Training uses a capped number of single and double mutants
per assay and testing uses unseen variants of order three and above. This is the
setting reported in the comparable literature, which is what makes the resulting
figures comparable at all.

Censoring. Some assays carry a detection limit, at which many variants share one exact
value. The mask of censored variants is read from a committed audit file rather than
recomputed here, so that the loss and the audit cannot drift apart.
"""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PG_ZIP = Path("data/raw/proteingym/DMS_ProteinGym_substitutions.zip")
REGISTRY = Path("splits/heldout.yaml")
BUDGET = Path("data/processed/encoding_budget.json")
AUDIT = Path("data/processed/censoring_audit.json")

H1_TRAIN_CAP = 300  # Training cap for the generalisation protocol.
H1_TEST_MIN_ORDER = 3


def banned_assays() -> set[str]:
    return set(yaml.safe_load(REGISTRY.read_text())["banned_proteingym_assays"])


def assays_for(instance: str) -> list[str]:
    """Return the assays an instance may train on, derived from the leakage registry.

    ``benchmark`` may use everything, including the banned list, and may never produce an
    evaluation result. ``planning`` excludes the banned list and is the only instance
    permitted to produce one. Any other name is rejected rather than guessed at.
    """
    if not BUDGET.exists():
        raise FileNotFoundError(f"{BUDGET} missing -- run scripts/encoding_budget.py")
    budget = json.loads(BUDGET.read_text())
    # Every assay with order >= 3 variants, including the banned ones. The assay list
    # in the budget file is already filtered for leakage, so using it for both instances
    # would make them identical and the separation between them a no-op.
    pool = {a["assay"] for a in budget["assays"] if a["max_order"] >= H1_TEST_MIN_ORDER}
    if instance == "benchmark":
        return sorted(pool)
    if instance == "planning":
        return sorted(pool - banned_assays())
    raise ValueError(
        f"unknown instance {instance!r}; the leakage registry defines exactly "
        "'benchmark' and 'planning'"
    )


def detection_limits() -> dict[str, float]:
    """Return the detection-limit value for each assay that has one."""
    if not AUDIT.exists():
        raise FileNotFoundError(f"{AUDIT} missing -- run scripts/censoring_audit.py")
    audit = json.loads(AUDIT.read_text())["fitness_assays"]
    return {a: r["modal_value"] for a, r in audit.items() if r.get("detection_limit")}


@dataclass
class Assay:
    """One assay's variants, with the order and censoring the losses need."""

    name: str
    sequence: np.ndarray  # mutated protein sequences
    score: np.ndarray
    order: np.ndarray
    censored: np.ndarray
    # Colon-separated substitution strings such as "A23V:K56E". Kept because the
    # additive baseline needs one coefficient per observed substitution and cannot
    # recover them from the mutated sequence without the wild type.
    mutant: np.ndarray

    def __len__(self) -> int:
        return len(self.score)


def load_assay(name: str, limits: dict[str, float] | None = None) -> Assay:
    """Read one ProteinGym assay and mark its censored variants."""
    with zipfile.ZipFile(PG_ZIP) as z:
        df = pd.read_csv(
            io.BytesIO(z.read(f"DMS_ProteinGym_substitutions/{name}.csv")),
            usecols=["mutant", "mutated_sequence", "DMS_score"],
        )
    score = pd.to_numeric(df["DMS_score"], errors="coerce")
    ok = score.notna() & df["mutated_sequence"].notna()
    df, score = df[ok], score[ok].to_numpy(float)
    order = (df["mutant"].astype(str).str.count(":") + 1).to_numpy()

    limits = detection_limits() if limits is None else limits
    limit = limits.get(name)
    cens = (
        np.isclose(score, limit, rtol=0, atol=1e-6)
        if limit is not None
        else np.zeros(len(score), bool)
    )
    return Assay(
        name=name,
        sequence=df["mutated_sequence"].astype(str).str.upper().to_numpy(),
        score=score,
        order=order,
        censored=cens,
        mutant=df["mutant"].astype(str).to_numpy(),
    )


def h1_split(
    order: np.ndarray, cap: int = H1_TRAIN_CAP, seed: int = 0,
    eligible: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Split an assay: up to ``cap`` variants of order <= 2 to train, order >= 3 to test.

    The training variants are sampled rather than taken from the head of the file, because
    assay files are often ordered by position and the first rows would all come from the
    N-terminus.

    ``eligible`` is a boolean mask of variants that can actually be used, in practice
    those with a cached embedding. An embedding cache is typically built for one draw, so
    a different seed would otherwise sample variants that were never encoded.

    The mask is applied only as a fallback. The draw is taken first from the whole
    order <= 2 pool, and the mask is consulted only if that draw asks for a variant that
    does not exist, in which case the draw is retaken from the eligible pool alone. The
    ordering matters: masking up front changes the split wherever more order <= 2 variants
    happen to be cached than the original draw used, which moves the resulting scores.
    """
    low = np.flatnonzero(order <= 2)
    high = np.flatnonzero(order >= H1_TEST_MIN_ORDER)
    if len(low) > cap:
        drawn = np.random.default_rng(seed).choice(low, size=cap, replace=False)
        if eligible is not None and not eligible[drawn].all():
            pool = low[eligible[low]]
            drawn = (np.random.default_rng(seed).choice(pool, size=cap, replace=False)
                     if len(pool) > cap else pool)
        low = drawn
    elif eligible is not None:
        low = low[eligible[low]]
    return np.sort(low), high


# The five multi-mutant ProteinGym datasets used by the fine-tuning literature, with
# its protocol: n training sequences drawn at random from the whole dataset, 5,000
# more for test, averaged over three seeds. Two of them top out at order 2 and are
# therefore absent from assays_for, which filters on max_order >= 3; they are listed
# here because the published protocol uses them.
LITERATURE_MULTIMUTANT = [
    "CAPSD_AAV2S_Sinai_2021",
    "GFP_AEQVI_Sarkisyan_2016",
    "GRB2_HUMAN_Faure_2021",
    "HIS7_YEAST_Pokusaeva_2019",
    "PABP_YEAST_Melamed_2013",
]
LITERATURE_TRAIN_SIZES = (24, 32, 48, 128, 512)
LITERATURE_TEST_N = 5000
LITERATURE_SEEDS = (0, 1, 2)


def literature_split(
    n_variants: int, seed: int, train_n: int = max(LITERATURE_TRAIN_SIZES)
) -> tuple[np.ndarray, np.ndarray]:
    """One permutation per (dataset, seed): the first ``train_n`` to train, 5,000 to test.

    The training sets are nested by design. Drawing an independent sample for each
    training size would make two rows differ in both sample size and sample identity, so
    a change across the row could be either. Nesting leaves the size as the only
    difference.

    The test block is taken after the largest training size rather than after ``train_n``,
    so every training size is scored on the same 5,000 variants. Otherwise the test set
    would shift with the training size and the comparison would be against a moving
    target.

    It also bounds the encoding cost: only max(train_n) + 5000 sequences per dataset and
    seed are ever needed, rather than the whole corpus.
    """
    if train_n > n_variants - LITERATURE_TEST_N:
        raise ValueError(
            f"{n_variants} variants cannot supply {train_n} train + "
            f"{LITERATURE_TEST_N} test"
        )
    perm = np.random.default_rng(1000 + seed).permutation(n_variants)
    hi = max(LITERATURE_TRAIN_SIZES)
    return perm[:train_n], perm[hi : hi + LITERATURE_TEST_N]


def load_instance(
    instance: str, assays: list[str] | None = None, seed: int = 0
) -> dict[str, tuple[Assay, np.ndarray, np.ndarray]]:
    """Load every assay an instance may train on, with its train and test indices."""
    names = assays if assays is not None else assays_for(instance)
    if instance == "planning":
        overlap = set(names) & banned_assays()
        if overlap:
            raise RuntimeError(
                f"planning instance would train on held-out assays {sorted(overlap)}"
            )
    limits = detection_limits()
    out = {}
    for n in names:
        a = load_assay(n, limits)
        tr, te = h1_split(a.order, seed=seed)
        if len(tr) and len(te):
            out[n] = (a, tr, te)
    return out
