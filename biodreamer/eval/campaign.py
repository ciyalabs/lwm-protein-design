"""Join a held-out landscape to the features a surrogate model can read.

A Landscape carries genotypes and measured fitness. A surrogate needs protein
sequences, a frozen embedding, a zero-shot prior and, for a structure kernel, a
ProteinMPNN site matrix keyed to the same protein. This module connects the two.

Every landscape is described the same way: a parent protein plus the positions its
library varies. That is the only description that applies to all of them, and some
cases need care:

  GB1    the parent is the 448-residue ProteinGym construct, not the 56-residue
         domain distributed with the landscape. They are different proteins with
         different embeddings, and the construct is the one the structure, the MPNN
         matrix and the published prior exist for.
  TEV    ships both a complete-sequence column and a FASTA whose length disagrees
         with it, so splicing into the FASTA would be wrong. Its parent is taken
         from the row at mutation distance zero.

``load_campaign`` verifies the join rather than trusting the configuration. A wrong
site list or a wrong parent does not crash: it yields a dense, healthy-looking array
of the wrong genotypes' embeddings, and every number computed from it is void while
looking fine. Each check in this module guards against one such failure.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from biodreamer.eval.landscape import (
    KNOWN_WILD_TYPES,
    PARENT_FASTA,
    VARIABLE_POSITIONS,
    Landscape,
    read_fasta,
)

SSMULA = Path("data/raw/ssmula/extracted/data")
POOLED = Path("data/processed/pooled_cache")
PRIORS = Path("data/processed/phase6_priors.npz")

# The embedding backbone the cached features were produced with.
EMBED_BACKBONE = "westlake-repl_SaProt_650M_AF2"
# The zero-shot prior used as the surrogate's mean, and the substitute used for
# landscapes the primary prior does not cover.
PRIOR_REGISTERED = "MSA_Transformer_ensemble"
PRIOR_SUBSTITUTE = "saprot"

# How closely a landscape's fitness must agree with an independent published
# column. The floor is per source, because the two cases are not the same claim:
# where one source redistributes the other's numbers, anything short of identity
# means the join is wrong; where the two are independent measurements of the same
# library, perfect agreement is not available and demanding it would reject a
# correct join. The thresholds only need to separate a correct site list from a
# wrong one, which they do by a wide margin.
MIN_JOIN_RHO = 0.999


@dataclass(frozen=True)
class Source:
    """How to build one landscape's proteins, and where its features are stored."""

    csv: str                      # Path relative to the landscape data root.
    parent: str                   # "fasta", "proteingym:<assay>" or "column"
    positions: tuple[int, ...] | None   # None means read from VARIABLE_POSITIONS.
    mpnn: str                     # Key in mpnn_matrix.npz and wt_structures/<key>.pdb.
    group: str                    # Group within the pooled embedding cache.
    verify_against: str | None = None   # A ProteinGym assay used to cross-check fitness.
    min_join_rho: float = MIN_JOIN_RHO  # See the note on MIN_JOIN_RHO.
    depth_filter: bool = False    # Keep only variants with at least the median read count.


SOURCES = {
    "GB1": Source(
        csv="GB1/fitness_landscape/GB1.csv",
        parent="proteingym:SPG1_STRSG_Wu_2016",
        positions=(265, 266, 267, 280),
        mpnn="SPG1_STRSG_Wu_2016",
        group="SPG1_STRSG_Wu_2016",
        verify_against="SPG1_STRSG_Wu_2016",
    ),
    "ParD3": Source(
        csv="ParD3/fitness_landscape/ParD3.csv",
        parent="fasta",
        positions=None,            # Variable positions of the three-site library.
        mpnn="F7YBW8_MESOW_Aakre_2015",   # The same protein as the landscape parent.
        group="ParD3",
        verify_against="F7YBW8_MESOW_Aakre_2015",
        min_join_rho=0.95,
    ),
    "TrpB4": Source(
        csv="TrpB/fitness_landscape/TrpB4.csv",
        parent="fasta",
        positions=None,            # (183, 184, 227, 228)
        mpnn="TrpB4",
        group="TrpB4",
    ),
    "TEV": Source(
        csv="TEV/fitness_landscape/TEV.csv",
        parent="column",
        positions=(143, 145, 164, 167),
        mpnn="TEV",
        group="TEV",
        depth_filter=True,
    ),
}


@dataclass(frozen=True)
class Campaign:
    """One held-out landscape with everything a surrogate needs in order to score it.

    Features are indexed by position within ``feat_rows`` rather than by landscape row:
    emb[k] describes landscape.variants[feat_rows[k]]. The indirection matters. A
    landscape's wild type is the reference point for every gain and margin but often has
    no cached embedding, because assay files store only mutants. Padding its row with
    zeros would place a fabricated feature vector a few substitutions from everything the
    search looks at, so no row exists for it and callers cannot read one by accident.
    """

    name: str
    landscape: Landscape
    parent: str                 # The full wild-type protein the library varies.
    sites: tuple[int, ...]      # 1-based positions within `parent`.
    mpnn_key: str
    feat_rows: np.ndarray       # (m,) landscape row for each feature row.
    emb: np.ndarray             # (m, 1280)
    priors: dict[str, np.ndarray]   # Prior name -> (m,) zero-shot score.
    mutant: np.ndarray          # (m,) substitution strings against `parent`.
    join_rho: float | None      # Agreement with an independent fitness column, where one exists.
    dropped: int                # Landscape variants with no cached embedding.

    def __len__(self) -> int:
        return self.landscape.n

    def feature_index(self) -> np.ndarray:
        """Map a landscape row to its feature row, or -1 where there is none."""
        out = np.full(self.landscape.n, -1, dtype=np.int64)
        out[self.feat_rows] = np.arange(len(self.feat_rows))
        return out

    def training_rows(self) -> np.ndarray:
        """Feature rows of the complete single-mutant scan.

        The wild type is bought with one oracle read and used as the reference point rather
        than as a training example, so a campaign spends 1 + len(training_rows()) reads
        before it proposes anything, and every baseline pays the same.
        """
        order = self.landscape.order()[self.feat_rows]
        return np.flatnonzero(order == 1)


def _mutant_string(genotype: str, parent: str, sites: tuple[int, ...]) -> str:
    """ProteinGym-style substitution string for one genotype against the parent."""
    return ":".join(
        f"{parent[p - 1]}{p}{a}"
        for p, a in zip(sites, genotype)
        if a != parent[p - 1]
    )


def _resolve_parent(name: str, src: Source) -> tuple[str, tuple[int, ...], Landscape, list[str]]:
    """(parent, positions, landscape, one full sequence per landscape variant)."""
    path = SSMULA / src.csv
    wt_expected = KNOWN_WILD_TYPES[name][0]

    if src.parent == "column":
        import pandas as pd  # noqa: PLC0415

        df = pd.read_csv(path)
        df.columns = [str(c).replace("﻿", "").strip() for c in df.columns]
        seqs = df["Complete Sequence"].astype(str).str.strip().str.upper()
        wt_rows = df.index[df["Mutation Distance"] == 0]
        if len(wt_rows) != 1:
            raise ValueError(f"{name}: {len(wt_rows)} rows at mutation distance 0")
        parent = seqs.loc[wt_rows[0]]
        positions = tuple(src.positions)
        geno = df["Sequences"].astype(str).to_numpy()
        read = np.array(["".join(s[p - 1] for p in positions) for s in seqs])
        bad = int((read != geno).sum())
        if bad:
            raise ValueError(
                f"{name}: positions {positions} disagree with the genotype column on "
                f"{bad} of {len(geno)} rows"
            )
        variants = np.array([list(g) for g in geno])
        fitness = df["Fitness Mean"].to_numpy(float)
        full = seqs.tolist()
        if src.depth_filter:
            # Keep only variants with at least the median read count. At full depth
            # this landscape's reliability ceiling is low enough that an apparent
            # epistatic signal would largely be read noise. Filtering also makes the
            # landscape incomplete, so reachability cannot be computed combinatorially.
            reads = df["Number of Reads"].to_numpy(float)
            keep_depth = reads >= float(np.median(reads))
            if not keep_depth[np.array(geno) == wt_expected].all():
                raise ValueError(
                    f"{name}: the wild type falls below the median read depth, so "
                    "the read-depth filter would remove the reference point"
                )
            variants, fitness = variants[keep_depth], fitness[keep_depth]
            full = [f for f, k in zip(full, keep_depth) if k]
        ls = Landscape(name, variants, fitness, wt_expected)
    else:
        ls = Landscape.from_csv(path, name)
        if src.parent == "fasta":
            positions = src.positions or VARIABLE_POSITIONS[name]
            parent = read_fasta(PARENT_FASTA[name])
        elif src.parent.startswith("proteingym:"):
            from biodreamer.reward.data import load_assay  # noqa: PLC0415

            assay = src.parent.split(":", 1)[1]
            a = load_assay(assay)
            parent = _revert_consensus(a, assay)
            positions = tuple(src.positions)
        else:
            raise ValueError(f"{name}: unknown parent spec {src.parent!r}")
        at = [p - 1 for p in positions]
        full = []
        for row in ls.variants:
            chars = list(parent)
            for i, r in zip(at, row):
                chars[i] = r
            full.append("".join(chars))

    spelled = "".join(parent[p - 1] for p in positions)
    if spelled != wt_expected:
        raise ValueError(
            f"{name}: the parent spells {spelled!r} at {positions} but the expected "
            f"wild type is {wt_expected!r} -- the site list and the parent disagree"
        )
    return parent, positions, ls, full


def _revert_consensus(a, assay: str) -> str:
    """Recover an assay's wild-type sequence from a set of spread-out variants.

    A substitution string such as "D266A" states that residue 266 is D in the wild type,
    so reverting it is a character write. The consensus is taken across many spread-out
    variants rather than one, since a single malformed string would otherwise yield a
    plausible but wrong protein.
    """
    seen = set()
    for i in range(0, len(a), max(1, len(a) // 60)):
        chars = list(a.sequence[i])
        for tok in str(a.mutant[i]).split(":"):
            tok = tok.strip()
            if not tok:
                continue
            pos = int(tok[1:-1]) - 1
            if chars[pos] != tok[-1]:
                raise ValueError(
                    f"{assay}: {tok} says {tok[-1]!r} at {pos + 1} but the sequence "
                    f"has {chars[pos]!r}"
                )
            chars[pos] = tok[0]
        seen.add("".join(chars))
    if len(seen) != 1:
        raise ValueError(f"{assay}: reverting gave {len(seen)} distinct wild types")
    return seen.pop()


def load_campaign(name: str) -> Campaign:
    """Join a held-out landscape to its cached features, or raise.

    Every failure mode raises rather than warning. A missing cache, a site list that does
    not spell out the wild type, and two fitness columns that disagree are all reasons to
    have no result rather than a wrong one.
    """
    if name not in SOURCES:
        raise KeyError(
            f"no feature join for {name!r}; known: {sorted(SOURCES)}. ParD2 is absent "
            "permanently: its variable positions are unknown and no ProteinGym assay "
            "contains it, so there is nothing to resolve them against."
        )
    from biodreamer.protein_dreamer.cache import sequence_hash  # noqa: PLC0415

    src = SOURCES[name]
    parent, sites, ls, full = _resolve_parent(name, src)

    cache = POOLED / f"{EMBED_BACKBONE}__{src.group}.npz"
    if not cache.exists():
        raise FileNotFoundError(
            f"{cache} missing -- for a ProteinGym-backed landscape run "
            "scripts/encode_corpus.py --workload phase6-features --pooled, otherwise "
            "scripts/phase6_landscape_features.py --step embed"
        )
    with np.load(cache, allow_pickle=True) as z:
        row = {k: i for i, k in enumerate(z["keys"])}
        emb_all = z["emb"]

    hashes = [sequence_hash(s) for s in full]
    featured = np.array([h in row for h in hashes], dtype=bool)
    if not featured.any():
        raise ValueError(
            f"{name}: none of the {ls.n:,} spliced sequences is in {cache.name}. The "
            "cache was probably built from a different parent."
        )
    seqs = np.array(ls.sequences())
    is_wt = seqs == ls.wild_type
    keep = featured | is_wt
    dropped = int((~keep).sum())
    sub = Landscape(name, ls.variants[keep], ls.fitness[keep], ls.wild_type)
    sub_full = [s for s, k in zip(full, keep) if k]
    sub_hashes = [h for h, k in zip(hashes, keep) if k]
    feat_rows = np.flatnonzero(np.array([h in row for h in sub_hashes]))
    emb = emb_all[[row[sub_hashes[i]] for i in feat_rows]]

    # Priors, aligned to the feature rows by genotype.
    priors: dict[str, np.ndarray] = {}
    if PRIORS.exists():
        sub_geno = np.array(sub.sequences())[feat_rows]
        with np.load(PRIORS, allow_pickle=True) as z:
            gkey = f"{name}/genotype"
            if gkey in z.files:
                at = {g: i for i, g in enumerate(z[gkey])}
                sel = np.array([at.get(g, -1) for g in sub_geno])
                if (sel < 0).any():
                    raise ValueError(
                        f"{name}: {int((sel < 0).sum())} feature rows have no prior in "
                        f"{PRIORS} -- re-run scripts/phase6_priors.py"
                    )
                # `_residual` and `_coverage` are per-prior diagnostics rather than
                # per-variant arrays, so they must not be indexed by `sel`.
                for k in z.files:
                    if k.startswith(f"{name}/") and not k.endswith(
                        ("/genotype", "_residual", "_coverage")
                    ):
                        p = k.split("/", 1)[1]
                        priors[p] = z[k][sel]
    if not priors:
        raise FileNotFoundError(
            f"{PRIORS} has no priors for {name} -- run scripts/phase6_priors.py"
        )

    mutant = np.array([
        _mutant_string(g, parent, sites) for g in np.array(sub.sequences())[feat_rows]
    ])

    rho = None
    if src.verify_against:
        rho = _check_fitness(name, src, sub, feat_rows, parent, sites)

    return Campaign(
        name=name,
        landscape=sub,
        parent=parent,
        sites=sites,
        mpnn_key=src.mpnn,
        feat_rows=feat_rows,
        emb=emb,
        priors=priors,
        mutant=mutant,
        join_rho=rho,
        dropped=dropped,
    )


def _check_fitness(name, src, sub, feat_rows, parent, sites) -> float:
    """Cross-check a landscape's fitness against an independent published column.

    Some landscapes also appear in ProteinGym, so the same variants have two measured
    values from two sources that should describe the same experiment. Checking that they
    agree is cheap, and it is the only check that detects a wrong parent or a wrong site
    list: a sequence-identity check compares proteins rather than measurements.
    """
    from biodreamer.reward.data import load_assay  # noqa: PLC0415

    a = load_assay(src.verify_against)
    at = [p - 1 for p in sites]
    inside = set(sites)
    pg = {}
    for i, s in enumerate(a.sequence):
        if len(s) != len(parent):
            continue
        # Only variants confined to this library's sites. A variant mutated elsewhere
        # reads the same genotype at those sites while being a different protein, and
        # including such variants makes the agreement check fail on a correct join.
        pos = {int(t[1:-1]) for t in str(a.mutant[i]).split(":") if t}
        if not pos <= inside:
            continue
        pg.setdefault("".join(s[j] for j in at), a.score[i])
    geno = np.array(sub.sequences())[feat_rows]
    hit = np.array([g in pg for g in geno])
    if hit.sum() < 20:
        raise ValueError(
            f"{name}: only {int(hit.sum())} genotypes joined to "
            f"{src.verify_against}; the parent or the site list is wrong"
        )
    ours = sub.fitness[feat_rows][hit]
    theirs = np.array([pg[g] for g in geno[hit]])
    rho = float(spearmanr(ours, theirs).statistic)
    if not np.isfinite(rho) or rho < src.min_join_rho:
        raise ValueError(
            f"{name}: its fitness and {src.verify_against}'s agree at only "
            f"rho={rho:.4f} over {int(hit.sum())} shared variants "
            f"(< {src.min_join_rho}). The site list or the parent is wrong, so no "
            "evaluation result may be computed from it."
        )
    return rho
