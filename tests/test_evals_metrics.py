"""The status-eval arithmetic, checked against numbers worked out by hand."""

from __future__ import annotations

import math
from typing import Any

import pytest

from evals import metrics


def row(
    case_id: str, repeat: int, expected: str, status: str, fit: int = 80, intent: int = 70, **extra: Any
) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "repeat": repeat,
        "category": extra.pop("category", "clear"),
        "expected": expected,
        "status": status,
        "fit_score": fit,
        "intent_score": intent,
        "usage": extra.pop("usage", {"llm_calls": 2, "input_tokens": 3000, "output_tokens": 500}),
        "seconds": extra.pop("seconds", 10.0),
        **extra,
    }


# Three leads, three repeats each:
#   a: qualified, right every time, fit 90/90/90, intent 80/85/90
#   b: needs_discovery, called qualified once, fit 70/80/90, intent 40/40/40
#   c: disqualified (borderline), called needs_discovery twice, fit 10/20/30, intent 5/5/20
ROWS = [
    row("a", 1, "qualified", "qualified", 90, 80),
    row("a", 2, "qualified", "qualified", 90, 85),
    row("a", 3, "qualified", "qualified", 90, 90),
    row("b", 1, "needs_discovery", "needs_discovery", 70, 40),
    row("b", 2, "needs_discovery", "qualified", 80, 40),
    row("b", 3, "needs_discovery", "needs_discovery", 90, 40),
    row("c", 1, "disqualified", "needs_discovery", 10, 5, category="borderline"),
    row("c", 2, "disqualified", "disqualified", 20, 5, category="borderline"),
    row("c", 3, "disqualified", "needs_discovery", 30, 20, category="borderline"),
]


# ── Proportions ──────────────────────────────────────────────────────────────────────────────
def test_wilson_interval_matches_a_known_value() -> None:
    low, high = metrics.wilson_interval(8, 10)

    assert low == pytest.approx(0.4902, abs=1e-4)
    assert high == pytest.approx(0.9433, abs=1e-4)


def test_wilson_interval_stays_inside_zero_and_one() -> None:
    assert metrics.wilson_interval(0, 0) is None
    assert metrics.wilson_interval(10, 10)[1] == 1.0
    assert metrics.wilson_interval(0, 10)[0] == 0.0
    assert metrics.wilson_interval(10, 10)[0] < 1.0  # a perfect score on ten leads is not certainty


def test_rate_of_nothing_is_none_not_zero() -> None:
    assert metrics.rate(0, 0) is None
    assert metrics.rate(1, 4) == 0.25


# ── Per lead ─────────────────────────────────────────────────────────────────────────────────
def test_rows_are_grouped_by_lead_with_repeats_in_order() -> None:
    shuffled = [ROWS[5], ROWS[0], ROWS[4], ROWS[3], ROWS[2], ROWS[1]]

    leads = metrics.group_by_lead(shuffled)

    assert [lead.case_id for lead in leads] == ["b", "a"]
    assert leads[0].statuses == ("needs_discovery", "qualified", "needs_discovery")
    assert leads[0].fit == (70, 80, 90)


def test_majority_needs_a_strict_winner() -> None:
    by_id = {lead.case_id: lead for lead in metrics.group_by_lead(ROWS)}

    assert by_id["a"].majority == "qualified" and by_id["a"].stable
    assert by_id["b"].majority == "needs_discovery" and not by_id["b"].stable
    assert by_id["c"].majority == "needs_discovery"  # the wrong status won two of three

    split = metrics.group_by_lead(
        [row("d", 1, "qualified", "qualified"), row("d", 2, "qualified", "disqualified")]
    )[0]
    assert split.majority is None


# ── The summary ──────────────────────────────────────────────────────────────────────────────
def test_accuracy_counts_runs_and_recomputes_from_the_rows() -> None:
    summary = metrics.summarize(ROWS)

    assert (summary["runs"], summary["leads"], summary["repeats"]) == (9, 3, 3)
    assert summary["accuracy"] == {"correct": 6, "total": 9, "rate": pytest.approx(6 / 9)}
    assert summary["accuracy"]["correct"] == sum(r["status"] == r["expected"] for r in ROWS)
    assert [entry["correct"] for entry in summary["per_repeat"]] == [2, 2, 2]


def test_majority_vote_is_per_lead_with_an_interval() -> None:
    majority = metrics.summarize(ROWS)["majority_vote"]

    assert (majority["correct"], majority["total"], majority["no_majority"]) == (2, 3, 0)
    assert majority["ci95"] == pytest.approx(list(metrics.wilson_interval(2, 3)))


def test_a_lead_with_no_majority_counts_as_wrong() -> None:
    rows = [row("d", 1, "qualified", "qualified"), row("d", 2, "qualified", "disqualified")]

    majority = metrics.summarize(rows)["majority_vote"]

    assert (majority["correct"], majority["no_majority"]) == (0, 1)


def test_the_one_status_baseline_is_the_largest_class() -> None:
    rows = [*ROWS, row("e", 1, "qualified", "qualified")]

    assert metrics.summarize(rows)["always_one_status"] == {"status": "qualified", "rate": 0.5}


def test_categories_are_scored_separately() -> None:
    by_category = metrics.summarize(ROWS)["by_category"]

    assert list(by_category) == ["clear", "borderline"]
    assert by_category["clear"]["runs"]["correct"] == 5 and by_category["clear"]["runs"]["total"] == 6
    assert by_category["clear"]["majority_vote"]["correct"] == 2
    assert by_category["clear"]["repeated_leads"] == 2
    assert by_category["clear"]["stable_leads"] == 1
    assert by_category["borderline"]["runs"] == {"correct": 1, "total": 3, "rate": pytest.approx(1 / 3)}
    assert by_category["borderline"]["majority_vote"]["correct"] == 0


def test_precision_and_recall_per_status() -> None:
    by_class = metrics.summarize(ROWS)["by_class"]

    # qualified: predicted 4 times, 3 of them right; all 3 expected ones found.
    assert by_class["qualified"]["precision"] == pytest.approx(3 / 4)
    assert by_class["qualified"]["recall"] == 1.0
    # needs_discovery: predicted 4 times (2 right); 2 of the 3 expected ones found.
    assert by_class["needs_discovery"]["precision"] == pytest.approx(2 / 4)
    assert by_class["needs_discovery"]["recall"] == pytest.approx(2 / 3)
    # disqualified: predicted once, correctly; 1 of the 3 expected ones found.
    assert by_class["disqualified"]["precision"] == 1.0
    assert by_class["disqualified"]["recall"] == pytest.approx(1 / 3)


def test_a_status_never_predicted_has_no_precision() -> None:
    by_class = metrics.per_class([row("a", 1, "qualified", "qualified")])

    assert by_class["disqualified"]["precision"] is None
    assert by_class["disqualified"]["recall"] is None


def test_the_confusion_matrix_has_every_cell() -> None:
    matrix = metrics.confusion_matrix(ROWS)

    assert matrix["qualified"] == {"qualified": 3, "needs_discovery": 0, "disqualified": 0}
    assert matrix["needs_discovery"] == {"qualified": 1, "needs_discovery": 2, "disqualified": 0}
    assert matrix["disqualified"] == {"qualified": 0, "needs_discovery": 2, "disqualified": 1}
    assert sum(sum(line.values()) for line in matrix.values()) == len(ROWS)


def test_stability_names_the_leads_that_flipped() -> None:
    stability = metrics.summarize(ROWS)["stability"]

    assert stability == {"leads": 1, "rate": pytest.approx(1 / 3), "of": 3, "unstable": ["b", "c"]}


def test_one_run_of_a_lead_says_nothing_about_stability() -> None:
    summary = metrics.summarize([row for row in ROWS if row["repeat"] == 1])

    assert summary["stability"] == {"leads": 0, "rate": None, "of": 0, "unstable": []}
    assert summary["by_category"]["clear"]["repeated_leads"] == 0
    assert summary["by_category"]["clear"]["stable_leads"] == 0
    assert summary["scores"]["fit_score"] == {"leads": 0}


def test_stability_counts_only_the_leads_run_more_than_once() -> None:
    # a three times, b twice (it flipped), c once.
    rows = [row for row in ROWS if (row["case_id"], row["repeat"]) not in {("b", 3), ("c", 2), ("c", 3)}]

    summary = metrics.summarize(rows)

    assert summary["stability"] == {"leads": 1, "rate": 0.5, "of": 2, "unstable": ["b"]}
    assert summary["by_category"]["clear"]["repeated_leads"] == 2
    assert summary["by_category"]["borderline"]["repeated_leads"] == 0
    assert summary["by_category"]["borderline"]["stable_leads"] == 0
    assert summary["scores"]["fit_score"]["leads"] == 2


def test_score_spread_is_the_sample_standard_deviation_per_lead() -> None:
    fit = metrics.summarize(ROWS)["scores"]["fit_score"]

    # Per lead: a = 0, b = 10, c = 10 (sample SD of x, x+10, x+20). Ranges: 0, 20, 20.
    assert fit["leads"] == 3
    assert fit["mean_sd"] == pytest.approx(20 / 3)
    assert fit["median_sd"] == pytest.approx(10)
    assert fit["pooled_sd"] == pytest.approx(math.sqrt(200 / 3))
    assert fit["max_sd"]["value"] == pytest.approx(10)
    assert fit["mean_range"] == pytest.approx(40 / 3)
    assert fit["max_range"] == {"case_id": "b", "value": 20}
    assert fit["identical"] == {"leads": 1, "rate": pytest.approx(1 / 3)}
    assert fit["within_5"]["leads"] == 1
    assert fit["within_10"]["leads"] == 1


def test_intent_spread_is_computed_separately_from_fit() -> None:
    intent = metrics.summarize(ROWS)["scores"]["intent_score"]

    # Per lead: a = 5 (80, 85, 90), b = 0, c = sample SD of (5, 5, 20) = sqrt(75).
    assert intent["mean_sd"] == pytest.approx((5 + 0 + math.sqrt(75)) / 3)
    assert intent["max_sd"] == {"case_id": "c", "value": pytest.approx(math.sqrt(75))}
    assert intent["within_10"]["leads"] == 2


def test_spread_needs_two_runs_of_a_lead() -> None:
    summary = metrics.summarize([row("a", 1, "qualified", "qualified")])

    assert summary["scores"]["fit_score"] == {"leads": 0}


def test_mean_scores_are_grouped_by_the_expected_status() -> None:
    means = metrics.summarize(ROWS)["mean_scores_by_expected"]

    assert means["qualified"] == {"runs": 3, "fit_score": 90, "intent_score": 85}
    assert means["disqualified"]["fit_score"] == pytest.approx(20)


def test_misses_list_every_lead_with_a_wrong_run() -> None:
    misses = metrics.summarize(ROWS)["misses"]

    assert [miss["case_id"] for miss in misses] == ["b", "c"]
    assert misses[0]["statuses"] == ["needs_discovery", "qualified", "needs_discovery"]
    assert misses[1]["fit_score"] == [10, 20, 30]


def test_usage_is_totalled_and_averaged_per_run() -> None:
    usage = metrics.summarize(ROWS)["usage"]

    assert usage["total"]["llm_calls"] == 18
    assert usage["total"]["input_tokens"] == 27000
    assert usage["per_run"]["output_tokens"] == 500
    assert usage["seconds"] == {"mean": 10.0, "median": 10.0, "max": 10.0}


# ── Cost ─────────────────────────────────────────────────────────────────────────────────────
def spent(**by_model: tuple[int, float]) -> dict[str, dict[str, Any]]:
    """Per-model usage as a row records it: ``model=(calls, cost in dollars)``."""
    return {
        model.replace("_", "-"): {"llm_calls": calls, "input_tokens": 1000 * calls, "cost_usd": cost}
        for model, (calls, cost) in by_model.items()
    }


def test_results_from_before_runs_were_priced_have_no_cost() -> None:
    assert metrics.cost_summary(ROWS) is None
    assert metrics.summarize(ROWS)["cost"] is None


def test_cost_is_added_up_from_what_each_run_recorded() -> None:
    rows = [
        row("a", 1, "qualified", "qualified", usage_by_model=spent(opus=(2, 0.04), haiku=(1, 0.001))),
        row("a", 2, "qualified", "qualified", usage_by_model=spent(opus=(2, 0.06), haiku=(1, 0.001))),
        row("b", 1, "disqualified", "disqualified", usage_by_model=spent(opus=(1, 0.02), haiku=(1, 0.002))),
    ]
    cost = metrics.cost_summary(rows, by=("status",))

    assert cost is not None
    assert cost["total_usd"] == pytest.approx(0.124)
    assert cost["per_run_usd"] == {
        "runs": 3,
        "mean": pytest.approx(0.124 / 3),
        "median": pytest.approx(0.041),
        "min": pytest.approx(0.022),
        "max": pytest.approx(0.061),
    }
    assert cost["by_model"] == {
        "opus": {"llm_calls": 5, "input_tokens": 5000, "cost_usd": pytest.approx(0.12)},
        "haiku": {"llm_calls": 3, "input_tokens": 3000, "cost_usd": pytest.approx(0.004)},
    }
    assert cost["unpriced_models"] == []
    assert {status: spread["runs"] for status, spread in cost["by"]["status"].items()} == {
        "qualified": 2,
        "disqualified": 1,
    }
    assert cost["by"]["status"]["qualified"]["mean"] == pytest.approx(0.051)


def test_a_model_without_a_price_is_named_and_counts_for_nothing() -> None:
    unpriced = {"my-model": {"llm_calls": 2, "input_tokens": 500}}
    rows = [
        row("a", 1, "qualified", "qualified", usage_by_model={**spent(opus=(1, 0.03)), **unpriced}),
        row("a", 2, "qualified", "qualified"),  # an older row, with no usage by model
    ]
    cost = metrics.cost_summary(rows)

    assert cost is not None
    assert (cost["total_usd"], cost["unpriced_models"]) == (pytest.approx(0.03), ["my-model"])
    assert cost["per_run_usd"]["runs"] == 1  # only the run that recorded what it used
    assert cost["by"] == {}
