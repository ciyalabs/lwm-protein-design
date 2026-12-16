"""Tests that PREREGISTRATION.md and plan.yaml agree.

PREREGISTRATION.md is the human-readable commitment and plan.yaml is what
`bdtrack status` checks. If the two drift, the committed thresholds stop meaning
anything and nothing surfaces it. These tests tie them together.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from biodreamer.tracking import load_plan

PREREG = Path("PREREGISTRATION.md")

# every (step, metric) the document commits to, by hypothesis
COMMITTED = {
    "1.1": {"nonadditive_variance_fraction", "greedy_optimum_hit_rate"},
    "2.2": {
        "spearman_mean",
        "margin_over_additive_null",
        "frac_assays_beating_null",
        "spearman_mean_vs_frozen_regression",
    },
    "4.2": {
        "error_growth_slope_ratio",
        "error_growth_gap_over_seed_sd",
        "candidate_diversity_ratio",
        "n_seeds",
    },
    "6.2": {
        "policy_gap_over_seed_sd",
        "n_seeds",
        "spearman_calibration_vs_policy_rank",
        "eta_zero_reported",
    },
    "6.3": {
        "optimum_hit_rate_margin_over_best_baseline",
        "best_fitness_margin_over_best_baseline",
        "correlation_with_additive",
        "margin_on_negative_controls",
        "n_seeds",
    },
}


@pytest.fixture(scope="module")
def plan():
    return load_plan()


@pytest.fixture(scope="module")
def prereg_text():
    if not PREREG.exists():
        pytest.fail("PREREGISTRATION.md is missing — it is the deliverable of step 0.6")
    return PREREG.read_text()


def test_preregistration_exists_and_is_dated(prereg_text):
    assert re.search(r"\*\*Registered:\*\*\s*\d{4}-\d{2}-\d{2}", prereg_text), (
        "a pre-registration without a date is not a pre-registration"
    )


def test_no_step_marked_prereg_required_lacks_thresholds(plan):
    """The condition the tracker flags; it must be empty once 0.6 is done."""
    missing = [s.id for s in plan.steps() if s.prereg_required and not s.thresholds]
    assert not missing, f"steps still need thresholds: {missing}"


@pytest.mark.parametrize("step_id,metrics", sorted(COMMITTED.items()))
def test_plan_declares_every_committed_metric(plan, step_id, metrics):
    declared = {t.metric for t in plan.step(step_id).thresholds}
    assert metrics <= declared, (
        f"step {step_id}: PREREGISTRATION.md commits to {sorted(metrics - declared)} "
        "but plan.yaml does not declare it"
    )


@pytest.mark.parametrize("step_id", sorted(COMMITTED))
def test_plan_declares_no_undocumented_metric(plan, step_id):
    """A threshold in plan.yaml that the document does not mention is undeclared."""
    declared = {t.metric for t in plan.step(step_id).thresholds}
    extra = declared - COMMITTED[step_id]
    assert not extra, f"step {step_id}: plan.yaml has undocumented thresholds {sorted(extra)}"


def test_h4_falsification_threshold_is_present_and_strict(plan):
    """The threshold that can fail the central claim regardless of model score."""
    t = next(
        x for x in plan.step("6.3").thresholds if x.metric == "correlation_with_additive"
    )
    assert t.op == "<=" and t.value == pytest.approx(0.95)
    assert t.aggregate == "max", "the most additive-looking landscape must decide"
    assert "falsif" in t.hypothesis.lower()


def test_h4_has_a_negative_control_condition(plan):
    """A planner winning on near-additive controls indicates reward exploitation."""
    t = next(
        x for x in plan.step("6.3").thresholds if x.metric == "margin_on_negative_controls"
    )
    assert t.op == "<=" and t.value <= 0.05


def test_step_1_1_gate_is_existential_not_universal(plan):
    """The landscape-audit gate must be existential rather than universal.

    An 'all' aggregate would fail on the near-additive controls by design. What is
    needed is one landscape with headroom, not every landscape.
    """
    by = {t.metric: t for t in plan.step("1.1").thresholds}
    assert by["nonadditive_variance_fraction"].aggregate == "max"
    assert by["greedy_optimum_hit_rate"].aggregate == "min"


def test_seed_counts_are_at_least_three_everywhere(plan):
    """No headline number from a single seed — a standing rule in the document."""
    for s in plan.steps():
        for t in s.thresholds:
            if t.metric == "n_seeds":
                assert t.value >= 3, f"step {s.id}: n_seeds >= {t.value} is too weak"


def test_document_records_the_pre_phase1_revisions(prereg_text):
    """Revisions made before the first measurement must be visible in the document."""
    for marker in ("greedy", "TEV", "oracle"):
        assert marker.lower() in prereg_text.lower()
    assert "Pre-Phase-1 revisions" in prereg_text


def test_amendment_table_exists(prereg_text):
    """Later edits must have somewhere to be logged, with the original kept visible."""
    assert "## Amendments" in prereg_text


def test_greedy_is_defined_as_restart_based(prereg_text):
    """The restart count decides the greedy comparison, so it is fixed in the document."""
    assert re.search(r"5 random restarts", prereg_text), (
        "the document must fix which greedy variant is the baseline"
    )


# ---- amendments ----


def test_amendment_table_is_no_longer_empty(prereg_text):
    """Amended definitions must appear in the amendment table.

    An empty table would mean the amendments were applied silently, which is the
    failure this file exists to prevent.
    """
    assert "*(none yet)*" not in prereg_text
    assert prereg_text.count("| 2026-11-26 |") >= 6


def test_amendments_state_that_no_threshold_was_edited(prereg_text):
    """The document must assert that no threshold was edited after measurement began."""
    assert "No threshold was edited" in prereg_text


def test_step_1_1_thresholds_are_unchanged_from_registration(plan):
    """The declared thresholds are re-asserted after the measurement that could have tempted an edit."""
    by = {t.metric: t for t in plan.step("1.1").thresholds}
    assert by["nonadditive_variance_fraction"].op == ">=" 
    assert by["nonadditive_variance_fraction"].value == pytest.approx(0.15)
    assert by["greedy_optimum_hit_rate"].op == "<="
    assert by["greedy_optimum_hit_rate"].value == pytest.approx(0.80)


def test_tev_is_recorded_as_depth_filtered(prereg_text):
    """TEV must be recorded as depth-filtered; the unfiltered landscape is not usable."""
    assert "depth-filtered" in prereg_text
    assert "0.668" in prereg_text, "TEV's reliability ceiling must be on the record"


def test_dhfr_is_listed_as_a_negative_control(prereg_text):
    """Its nucleotide-level figures made it look like the best landscape in the set."""
    i = prereg_text.index("**Negative controls**")
    assert "DHFR" in prereg_text[i : i + 400]


def test_the_oracle_cost_rule_is_registered(prereg_text):
    """The oracle-cost rule must be a standing rule rather than a footnote.

    The campaign budget and the greedy definition are incompatible, so the rule that
    surfaces the conflict has to be declared.
    """
    assert "Every baseline reports its oracle cost" in prereg_text


def test_reliability_ceiling_rule_is_registered(prereg_text):
    assert "reliability ceiling" in prereg_text
