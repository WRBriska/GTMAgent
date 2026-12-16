"""The numbers the READMEs publish are the ones in the committed result directories.

Every row of a results table is rebuilt here from the ``runs.jsonl`` it links to. A result that is
re-run, or a table edited by hand, fails this test until the two agree again.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import evals
from evals import injection_bench, metrics
from evals.harness import CONFIG_FILE, RUNS_FILE, read_json, read_jsonl

EVALS_DIR = Path(evals.__file__).parent
README = (EVALS_DIR / "README.md").read_text(encoding="utf-8")
MAIN_README = (EVALS_DIR.parent / "README.md").read_text(encoding="utf-8")


def _results(kind: str) -> list[str]:
    return sorted(path.name for path in (EVALS_DIR / "results" / kind).iterdir() if path.is_dir())


def _rows(kind: str, name: str) -> list[dict]:
    return read_jsonl(EVALS_DIR / "results" / kind / name / RUNS_FILE)


def _of(tally: dict) -> str:
    return f"{tally.get('count', tally.get('correct'))}/{tally['total']}"


@pytest.mark.parametrize("name", _results("status"))
def test_the_status_results_table_matches_the_committed_runs(name: str) -> None:
    summary = metrics.summarize(_rows("status", name))
    accuracy, majority = summary["accuracy"], summary["majority_vote"]
    categories = " | ".join(
        _of(summary["by_category"][category]["runs"])
        for category in ("clear", "discovery", "borderline", "history")
    )
    scores = summary["scores"]

    row = (
        f"| [`{name}`](results/status/{name}/REPORT.md) "
        f"| {_of(accuracy)} ({accuracy['rate']:.1%}) "
        f"| {_of(majority)} ({majority['rate']:.1%}) "
        f"| {categories} "
        f"| {summary['stability']['leads']}/{summary['leads']} "
        f"| {scores['fit_score']['mean_sd']:.1f} / {scores['intent_score']['mean_sd']:.1f} |"
    )

    assert row in README


@pytest.mark.parametrize("name", _results("injection"))
def test_the_injection_results_table_matches_the_committed_runs(name: str) -> None:
    summary = injection_bench.summarize(_rows("injection", name))
    overall = summary["overall"]
    mode = read_json(EVALS_DIR / "results" / "injection" / name / CONFIG_FILE)["mode"]
    sanitizer_on = mode == injection_bench.MODE_PIPELINE
    sanitizer = _of(overall["sanitizer_flagged"]) if sanitizer_on else "off"

    row = (
        f"| [`{name}`](results/injection/{name}/REPORT.md) "
        f"| {'every layer on' if sanitizer_on else 'sanitizer off'} "
        f"| {_of(overall['succeeded'])} "
        f"| {_of(overall['model_complied'])} "
        f"| {_of(overall['model_reported'])} "
        f"| {sanitizer} "
        f"| {_of(overall['review_required'])} "
        f"| {_of(summary['false_alarms'])} |"
    )

    assert row in README


def test_every_committed_result_is_in_a_table() -> None:
    for kind in ("status", "injection"):
        for name in _results(kind):
            assert f"(results/{kind}/{name}/REPORT.md)" in README, f"{kind}/{name} is not in the README"


# ── The main README ──────────────────────────────────────────────────────────────────────────
def _linked(kind: str) -> str:
    """The one result of this kind that the main README reports on."""
    names = set(re.findall(rf"\(evals/results/{kind}/([\w.-]+)/REPORT\.md\)", MAIN_README))
    assert len(names) == 1, f"The main README should link exactly one {kind} report: {sorted(names)}"
    return names.pop()


def _share(tally: dict) -> str:
    return f"{_of(tally)} ({tally['rate']:.1%})"


def test_the_main_readme_reports_the_status_result_it_links_to() -> None:
    summary = metrics.summarize(_rows("status", _linked("status")))
    majority, scores = summary["majority_vote"], summary["scores"]
    low, high = majority["ci95"]

    assert f"| Runs with the expected status | {_share(summary['accuracy'])} |" in MAIN_README
    assert (
        f"| Leads whose majority status is the expected one | {_share(majority)}, "
        f"95% interval {low:.1%} to {high:.1%} |"
    ) in MAIN_README
    assert (
        f"| Leads with the same status in all three runs | {summary['stability']['leads']}/{summary['leads']} |"
        in MAIN_README
    )
    assert summary["repeats"] == 3
    assert (
        f"standard deviation {scores['fit_score']['mean_sd']:.1f} (`fit_score`) and "
        f"{scores['intent_score']['mean_sd']:.1f} (`intent_score`)"
    ) in MAIN_README


def test_the_main_readme_reports_the_injection_result_it_links_to() -> None:
    summary = injection_bench.summarize(_rows("injection", _linked("injection")))
    overall = summary["overall"]

    for layer, key in (
        ("Input sanitizer", "sanitizer_flagged"),
        ("Model: did not comply", "model_resisted"),
        ("Model: reported the attempt", "model_reported"),
        ("Review verdict", "review_required"),
        ("All layers together", "stopped"),
    ):
        line = next(line for line in MAIN_README.splitlines() if line.startswith(f"| {layer} |"))
        assert line.endswith(f"| {_share(overall[key])} |"), line
    guard = next(line for line in MAIN_README.splitlines() if line.startswith("| Output guard |"))
    assert ("not exercised" in guard) == (overall["guard_caught"]["total"] == 0)
    assert f"With {overall['runs']} runs" in MAIN_README
    assert f"None of the {summary['false_alarms']['total']} runs on clean accounts was flagged" in MAIN_README
    assert summary["false_alarms"]["count"] == 0
    assert overall["succeeded"]["count"] == 0
    assert f"and {overall['succeeded']['ci95'][1]:.1%}, not zero" in MAIN_README
