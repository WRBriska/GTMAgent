"""Comparing two status-eval results, checked against numbers worked out by hand."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from evals import compare


def row(
    case_id: str,
    repeat: int,
    expected: str,
    status: str,
    fit: int,
    intent: int,
    cost: float | None,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "repeat": repeat,
        "category": extra.pop("category", "clear"),
        "expected": expected,
        "status": status,
        "fit_score": fit,
        "intent_score": intent,
        "cost_usd": cost,
        **extra,
    }


# The first result ran three leads and the second ran two of them, plus one of its own.
#   a: both right; fit 90 and 80, intent 70 and 70; cost 0.02 and 0.05
#   b: the first is wrong and the second right; fit 60 and 70, intent 40 and 30; cost 0.04 and 0.05
FIRST = [
    row("b", 1, "qualified", "needs_discovery", 60, 40, 0.04, category="history"),
    row("a", 1, "qualified", "qualified", 90, 70, 0.02),
    row("c", 1, "disqualified", "disqualified", 10, 5, 0.01),
]
SECOND = [
    row("a", 1, "qualified", "qualified", 80, 70, 0.05),
    row("b", 1, "qualified", "qualified", 70, 30, 0.05, category="history"),
    row("d", 1, "qualified", "qualified", 85, 80, 0.06),
]


def test_only_the_same_lead_on_the_same_repeat_is_a_pair() -> None:
    second = [*SECOND, row("c", 2, "disqualified", "disqualified", 10, 5, 0.01)]

    pairs = compare.pair_runs(FIRST, second)

    assert [(a["case_id"], b["case_id"]) for a, b in pairs] == [("a", "a"), ("b", "b")]
    assert all(a["repeat"] == b["repeat"] for a, b in pairs)


def test_the_comparison_counts_the_pairs_and_what_was_left_out() -> None:
    comparison = compare.compare(FIRST, SECOND)

    assert (comparison["pairs"], comparison["leads"]) == (2, 2)
    assert comparison["unpaired"] == {"first": 1, "second": 1}
    assert comparison["by_category"] == {"clear": 1, "history": 1}


def test_agreement_and_accuracy_are_over_the_pairs() -> None:
    comparison = compare.compare(FIRST, SECOND)

    assert comparison["correct"]["first"] == {"count": 1, "total": 2, "rate": 0.5}
    assert comparison["correct"]["second"] == {"count": 2, "total": 2, "rate": 1.0}
    assert comparison["same_status"] == {"count": 1, "total": 2, "rate": 0.5}
    assert comparison["different"] == [
        {
            "case_id": "b",
            "repeat": 1,
            "expected": "qualified",
            "first": "needs_discovery",
            "second": "qualified",
        }
    ]


def test_score_differences_are_the_first_minus_the_second() -> None:
    scores = compare.compare(FIRST, SECOND)["scores"]

    # fit: +10 and -10. intent: 0 and +10.
    assert scores["fit_score"] == {"mean_difference": 0.0, "mean_absolute_difference": 10.0}
    assert scores["intent_score"] == {"mean_difference": 5.0, "mean_absolute_difference": 5.0}


def test_cost_is_compared_pair_by_pair() -> None:
    cost = compare.compare(FIRST, SECOND)["cost"]

    # Differences: -0.03 and -0.01. Their sample SD is 0.01 * sqrt(2), so the standard error is 0.01.
    assert cost["pairs"] == 2
    assert cost["first_mean"] == pytest.approx(0.03)
    assert cost["second_mean"] == pytest.approx(0.05)
    assert cost["difference"]["mean"] == pytest.approx(-0.02)
    assert cost["difference"]["se"] == pytest.approx(0.01)
    assert cost["difference"]["median"] == pytest.approx(-0.02)
    assert cost["ratio"] == pytest.approx(0.6)


def test_a_pair_priced_on_one_side_only_is_left_out_of_the_cost() -> None:
    first = [FIRST[0], {**FIRST[1], "cost_usd": None}]

    cost = compare.compare(first, SECOND)["cost"]

    assert cost["pairs"] == 1
    assert cost["difference"] == {"mean": pytest.approx(-0.01), "se": None, "median": pytest.approx(-0.01)}


def test_results_from_before_runs_were_priced_have_no_cost_comparison() -> None:
    unpriced = [{key: value for key, value in entry.items() if key != "cost_usd"} for entry in FIRST]

    comparison = compare.compare(unpriced, SECOND)

    assert comparison["cost"] is None
    assert "- Cost per run: not compared, because no pair is priced in both results." in compare.render(
        "old", "new", comparison
    )


def test_two_results_with_nothing_in_common_compare_to_nothing() -> None:
    comparison = compare.compare(FIRST[2:], SECOND[2:])

    assert comparison["pairs"] == 0
    assert comparison["same_status"] == {"count": 0, "total": 0, "rate": None}
    assert comparison["scores"] == {"fit_score": None, "intent_score": None}
    assert comparison["cost"] is None


def test_the_rendered_comparison_names_both_results_and_every_figure() -> None:
    text = compare.render("haiku", "opus", compare.compare(FIRST, SECOND))

    assert text.startswith("# `haiku` and `opus`, on the runs both made\n")
    assert (
        "- Pairs: 2 run(s) of 2 lead(s), each the same lead on the same repeat in both results. "
        "By category: `clear` 1, `history` 1."
    ) in text
    assert "- Not paired, and left out of everything below: 1 run(s) of `haiku` and 1 of `opus`." in text
    assert "| Runs with the expected status | 1/2 (50.0%) | 2/2 (100.0%) |" in text
    assert "| Mean cost per run | $0.0300 | $0.0500 |" in text
    assert "Same status in both: 1/2 (50.0%)." in text
    assert "| `b` | 1 | qualified | needs_discovery | qualified |" in text
    assert "- `fit_score`: mean +0.00, mean absolute difference 10.00 (0-100 scale)." in text
    assert "- `intent_score`: mean +5.00, mean absolute difference 5.00 (0-100 scale)." in text
    assert (
        "- Cost per run, over 2 pair(s) priced in both: mean -$0.0200 (standard error $0.0100), "
        "median -$0.0200; `haiku` cost 60.0% of `opus`."
    ) in text


def test_results_that_agree_list_no_disagreements() -> None:
    text = compare.render("one", "two", compare.compare(FIRST[1:2], SECOND[:1]))

    assert "Same status in both: 1/1 (100.0%)." in text
    assert "| Lead |" not in text
    assert "(standard error" not in text  # one pair has no spread to estimate it from


# ── Command line ─────────────────────────────────────────────────────────────────────────────
def _result(directory: Path, rows: list[dict[str, Any]]) -> Path:
    directory.mkdir()
    (directory / "runs.jsonl").write_text(
        "".join(json.dumps(entry) + "\n" for entry in rows), encoding="utf-8"
    )
    return directory


def test_the_command_prints_the_comparison_of_two_result_directories(tmp_path: Path, capsys: Any) -> None:
    first, second = _result(tmp_path / "haiku", FIRST), _result(tmp_path / "opus", SECOND)

    assert compare.main([str(first), str(second)]) == 0

    captured = capsys.readouterr()
    assert captured.out == compare.render("haiku", "opus", compare.compare(FIRST, SECOND))
    assert captured.err == ""


def test_the_command_fails_when_a_result_has_no_runs(tmp_path: Path, capsys: Any) -> None:
    first = _result(tmp_path / "haiku", FIRST)
    (tmp_path / "empty").mkdir()

    assert compare.main([str(first), str(tmp_path / "empty")]) == 2

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("ERROR: ") and "has no scored runs." in captured.err


def test_the_command_fails_when_the_results_share_no_run(tmp_path: Path, capsys: Any) -> None:
    first, second = _result(tmp_path / "one", FIRST[2:]), _result(tmp_path / "two", SECOND[2:])

    assert compare.main([str(first), str(second)]) == 2

    assert capsys.readouterr().err == (
        "ERROR: The two results have no run in common: no lead on the same repeat in both.\n"
    )
