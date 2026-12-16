"""Monte Carlo tree search over single substitutions.

The search is plain UCT. A node is a sequence, an action is one substitution, the
tree is rooted at the wild type and capped at ``max_mutations`` substitutions deep,
which is the mutational budget a trust region enforces. Every true-fitness read goes
through the shared counting oracle, so the planner is priced in the same currency as
the greedy and additive baselines.

Two properties are easy to get wrong and are covered by tests rather than assumed.

UCT's exploration term assumes values in a bounded range, and fitness is not bounded.
Values are therefore normalised by the running minimum and maximum the search has
seen, so ``c_puct`` means the same thing on a landscape scaled in kcal/mol as on one
scaled in log enrichment. Without that, ``c_puct`` becomes a function of the units.

A tree search that revisits a sequence must not pay for it twice, so the oracle caches
and a budget counts distinct sequences. Because cache hits are free, BudgetExhausted
is not a termination guarantee: on a landscape small enough to exhaust, the search
measures everything and then spins, re-reading the cache at no cost. The loop
therefore also stops once it has measured every sequence inside the mutational cap,
with ``max_iterations`` as a backstop under both conditions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..eval.baselines import BudgetExhausted, Oracle
from ..eval.landscape import Landscape


@dataclass
class _Node:
    seq: str
    depth: int
    parent: "_Node | None" = None
    children: dict[str, "_Node"] = field(default_factory=dict)
    untried: list[str] = field(default_factory=list)
    visits: int = 0
    total: float = 0.0

    @property
    def mean(self) -> float:
        return self.total / self.visits if self.visits else 0.0


@dataclass
class MCTSPlanner:
    """UCT over single substitutions, under a hard budget of distinct oracle calls.

    ``propose`` matches the baseline interface in biodreamer.eval.baselines, so the
    planner drops into the same harness without a special case.
    """

    # Defaults tuned on synthetic Potts landscapes and then held fixed, so that no
    # measured landscape takes part in choosing them.
    #
    # rollout_depth = 0 wins by a wide margin, and the reason is the budget. A rollout
    # of depth k costs k extra true fitness reads per iteration, because every step of
    # the walk is evaluated rather than only its endpoint, so a depth of 2 roughly
    # triples the price of an iteration in exchange for a random high-order variant.
    # Spending the same budget on tree nodes is worth more. c_puct = 0.25, far below
    # the usual 1.4, follows from the same arithmetic: a budget of a hundred reads over
    # a space of thousands does not pay for breadth.
    max_mutations: int = 4
    c_puct: float = 0.25
    rollout_depth: int = 0
    seed: int = 0
    max_iterations: int = 200_000

    def propose(
        self,
        landscape: Landscape,
        budget: int,
        oracle: Oracle | None = None,
    ) -> list[str]:
        idx = landscape.index()
        if oracle is None:
            oracle = lambda s: idx.get(s, float("-inf"))  # noqa: E731

        rng = np.random.default_rng(self.seed)
        wt = landscape.wild_type
        n_sites = landscape.n_sites
        # Per-site residue sets, not the landscape's global alphabet. The global alphabet
        # is the union over sites, which coincides with the per-site sets only when every
        # site admits every residue. On a hypercube each site admits two residues while
        # the union is much larger, so expanding over the union proposes many substitutions
        # that do not exist in the landscape, and each of those still costs a distinct
        # oracle read.
        site_alphabet = [
            sorted(set(landscape.variants[:, i].tolist())) for i in range(n_sites)
        ]

        measured: dict[str, float] = {}
        lo = math.inf
        hi = -math.inf

        def evaluate(seq: str) -> float:
            """One true-fitness read. Raises BudgetExhausted when the budget is spent."""
            nonlocal lo, hi
            v = oracle(seq)
            if not np.isfinite(v):
                # Outside the measured landscape: treated as the worst value seen rather
                # than as -inf, which would poison the running normalisation.
                return lo if math.isfinite(lo) else 0.0
            measured[seq] = v
            lo, hi = min(lo, v), max(hi, v)
            return v

        def norm(v: float) -> float:
            if hi <= lo:
                return 0.5
            return (v - lo) / (hi - lo)

        def mutations(seq: str) -> list[str]:
            """Single substitutions that exist in this landscape.

            Filtered against the variant index as well as the per-site residue sets: a site list
            can admit a residue combination the assay never measured, and proposing one spends an
            oracle read to learn nothing.
            """
            out = []
            for i in range(n_sites):
                for a in site_alphabet[i]:
                    if a != seq[i]:
                        cand = seq[:i] + a + seq[i + 1 :]
                        if cand in idx:
                            out.append(cand)
            return out

        def hamming(seq: str) -> int:
            return sum(1 for a, b in zip(seq, wt) if a != b)

        # How many distinct sequences exist inside the mutational cap. Once the search
        # has measured them all there is nothing left to buy, and because repeat reads
        # are free the budget alone would never stop it.
        #
        # Counted from the landscape rather than from a combinatorial formula. The
        # formula C(n, d) * (|A| - 1)^d holds only for a complete landscape over a
        # uniform alphabet; elsewhere it overcounts, and an overcounted value turns this
        # into a termination guard that never fires.
        reachable = int((landscape.order() <= self.max_mutations).sum())

        root = _Node(wt, 0)
        root.untried = mutations(wt)
        rng.shuffle(root.untried)

        # A second, blunter guard. The two conditions above, budget spent and everything
        # reachable measured, are the ones expected to fire. This one catches anything
        # else that leaves the search unable to buy something new.
        stalled = 0

        try:
            evaluate(wt)
            for _ in range(self.max_iterations):
                if len(measured) >= reachable or stalled >= 2_000:
                    break
                before = len(measured)
                node = root

                # --- selection: descend fully expanded nodes by UCT ---
                while not node.untried and node.children:
                    log_n = math.log(max(node.visits, 1))
                    node = max(
                        node.children.values(),
                        key=lambda c: norm(c.mean)
                        + self.c_puct * math.sqrt(log_n / c.visits)
                        if c.visits
                        else math.inf,
                    )

                # --- expansion ---
                if node.untried:
                    seq = node.untried.pop()
                    child = _Node(seq, node.depth + 1, parent=node)
                    # A node at the depth cap gets no untried list. Giving it one that
                    # expansion then refuses to touch makes the search spin: every
                    # iteration descends to a capped node, expands nothing and measures
                    # nothing new. The guard belongs on the child's own depth rather
                    # than on the parent's.
                    if child.depth < self.max_mutations:
                        child.untried = [
                            s for s in mutations(seq) if hamming(s) <= self.max_mutations
                        ]
                        rng.shuffle(child.untried)
                    node.children[seq] = child
                    node = child

                # --- simulation: a short random walk inside the mutational cap ---
                cur, value = node.seq, evaluate(node.seq)
                for _ in range(self.rollout_depth):
                    cand = [s for s in mutations(cur) if hamming(s) <= self.max_mutations]
                    if not cand:
                        break
                    cur = cand[int(rng.integers(len(cand)))]
                    value = max(value, evaluate(cur))

                # --- backup ---
                walk: _Node | None = node
                while walk is not None:
                    walk.visits += 1
                    walk.total += value
                    walk = walk.parent

                stalled = stalled + 1 if len(measured) == before else 0

        except BudgetExhausted:
            pass

        ranked = sorted(measured, key=lambda s: measured[s], reverse=True)
        return ranked[:budget] if budget > 0 else ranked
