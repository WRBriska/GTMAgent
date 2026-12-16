"""The numbers the READMEs publish are the ones in the committed result directories.

Every row of a results table is rebuilt here from the ``runs.jsonl`` it links to. A result that is
re-run, or a table edited by hand, fails this test until the two agree again.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import evals
from evals import compare, injection_bench, metrics
from evals.harness import CONFIG_FILE, RUNS_FILE, read_json, read_jsonl
from gtm_agent.pricing import PRICES, format_usd

EVALS_DIR = Path(evals.__file__).parent
README = (EVALS_DIR / "README.md").read_text(encoding="utf-8")
# The same text with every run of whitespace as one space, so that a sentence can be looked for
# wherever its lines happen to break.
PROSE = " ".join(README.split())
MAIN_README = (EVALS_DIR.parent / "README.md").read_text(encoding="utf-8")
MAIN_PROSE = " ".join(MAIN_README.split())


def _results(kind: str) -> list[str]:
    return sorted(path.name for path in (EVALS_DIR / "results" / kind).iterdir() if path.is_dir())


def _rows(kind: str, name: str) -> list[dict]:
    return read_jsonl(EVALS_DIR / "results" / kind / name / RUNS_FILE)


def _config(kind: str, name: str) -> dict:
    return read_json(EVALS_DIR / "results" / kind / name / CONFIG_FILE)


def _of(tally: dict) -> str:
    return f"{tally.get('count', tally.get('correct'))}/{tally['total']}"


@pytest.mark.parametrize("name", _results("status"))
def test_the_status_results_table_matches_the_committed_runs(name: str) -> None:
    summary = metrics.summarize(_rows("status", name))
    accuracy, majority, stability = summary["accuracy"], summary["majority_vote"], summary["stability"]
    fit, intent = summary["scores"]["fit_score"], summary["scores"]["intent_score"]
    categories = " | ".join(
        _of(summary["by_category"][category]["runs"]) if category in summary["by_category"] else "not run"
        for category in ("clear", "discovery", "borderline", "history")
    )
    # A result with one run per lead has no stability and no score spread to report.
    stable = f"{stability['leads']}/{stability['of']}" if stability["of"] else "n/a"
    spread = f"{fit['mean_sd']:.1f} / {intent['mean_sd']:.1f}" if fit["leads"] else "n/a"

    row = (
        f"| [`{name}`](results/status/{name}/REPORT.md) "
        f"| {summary['leads']}/{_config('status', name)['cases']} x {summary['repeats']} "
        f"| {_of(accuracy)} ({accuracy['rate']:.1%}) "
        f"| {_of(majority)} ({majority['rate']:.1%}) "
        f"| {categories} "
        f"| {stable} "
        f"| {spread} |"
    )

    assert row in README


def test_a_result_that_is_missing_runs_is_called_incomplete() -> None:
    for name in _results("status"):
        config, rows = _config("status", name), _rows("status", name)
        if len(rows) < config["cases"] * config["repeats"]:
            scored = len({row["case_id"] for row in rows})
            assert f"`{name}` is" in PROSE
            assert f"**It is incomplete: {scored} of the {config['cases']} leads were scored.**" in PROSE


def test_the_account_of_version_0_3_matches_its_committed_runs() -> None:
    rows = _rows("status", "0.3-baseline")
    summary = metrics.summarize(rows)
    cost, lookups = summary["cost"], summary["lookups"]["overall"]
    per_run, by_status = cost["per_run_usd"], cost["by"]["status"]

    assert summary["repeats"] == 1  # with more repeats the account has stability and spread to report
    assert "**It has one run per lead, not three.**" in PROSE
    assert f"and 0.3 got {summary['accuracy']['correct']} in its one" in PROSE
    low, high = summary["majority_vote"]["ci95"]
    assert f"{low:.1%} to {high:.1%} for 0.3" in PROSE
    history = summary["by_category"]["history"]["runs"]
    assert f"{history['correct']} of the {history['total']} `history` leads came out right" in PROSE
    others = [row for row in rows if row["category"] != "history"]
    assert f"reached: {sum(row['correct'] for row in others)} of {len(others)}." in PROSE
    assert (
        f"{lookups['runs_with_lookups']} of the {lookups['runs']} runs made a call, "
        f"{lookups['calls']} calls in all"
    ) in PROSE
    assert f"**A whole run cost {format_usd(per_run['mean'])} on average**" in PROSE
    assert (
        f"{format_usd(cost['total_usd'])} for the {per_run['runs']}, from "
        f"{format_usd(per_run['min'])} to {format_usd(per_run['max'])} a run"
    ) in PROSE
    assert (
        "A run that ended `disqualified`, which stops before the recommendation, cost "
        f"{format_usd(by_status['disqualified']['mean'])} on average. One that ended `needs_discovery` cost "
        f"{format_usd(by_status['needs_discovery']['mean'])} and one that ended `qualified` "
        f"{format_usd(by_status['qualified']['mean'])}; both go on"
    ) in PROSE
    opus, haiku = cost["by_model"]["claude-opus-5-5"], cost["by_model"]["claude-haiku-5-5"]
    assert (
        f"`claude-opus-5-5` was {opus['cost_usd'] / cost['total_usd']:.1%} of the bill and research on "
        f"`claude-haiku-5-5` was {haiku['cost_usd'] / cost['total_usd']:.1%}."
    ) in PROSE
    same_path = [
        row["cost_usd"] for row in rows if row["discovery_rounds"] == 1 and row["status"] == "qualified"
    ]
    assert (
        f"against ${sum(same_path) / len(same_path):.3f} on average for the {len(same_path)} eval runs"
        in PROSE
    )


def _cache_writes(rows: list[dict]) -> int:
    return sum(
        entry.get("cache_creation_input_tokens", 0)
        for row in rows
        for entry in row["usage_by_model"].values()
    )


def test_the_research_model_comparison_matches_the_committed_runs() -> None:
    first, second = _rows("status", "0.3-baseline"), _rows("status", "0.3-research-on-opus")
    comparison = compare.compare(first, second)
    cost, scores = comparison["cost"], comparison["scores"]
    categories = ", ".join(f"`{name}` {count}" for name, count in comparison["by_category"].items())

    assert (
        f"| {comparison['pairs']} runs ({categories}) "
        f"| {_of(comparison['same_status'])} "
        f"| {_of(comparison['correct']['first'])} "
        f"| {_of(comparison['correct']['second'])} "
        f"| {format_usd(cost['first_mean'])} "
        f"| {format_usd(cost['second_mean'])} |"
    ) in README
    assert cost["pairs"] == comparison["pairs"]
    assert (
        f"**A run cost {format_usd(-cost['difference']['mean'])} less with research on Haiku** "
        f"(standard error {format_usd(cost['difference']['se'])}): {cost['ratio']:.1%} of what it cost"
    ) in PROSE
    fit, intent = scores["fit_score"], scores["intent_score"]
    assert (
        f"({fit['mean_absolute_difference']:.2f} for `fit_score`, "
        f"{intent['mean_absolute_difference']:.2f} for `intent_score`) with no direction to it "
        f"(means of {fit['mean_difference']:.2f} and {intent['mean_difference']:.2f})"
    ) in PROSE

    pairs = compare.pair_runs(first, second)
    extra = _cache_writes([b for _, b in pairs]) - _cache_writes([a for a, _ in pairs])
    assert f"The control also wrote {extra:,} more tokens to the prompt cache on these runs" in PROSE
    # "Under a tenth of the difference": those tokens priced as written instead of read.
    price = PRICES["claude-opus-5-5"]
    premium = extra * (price.cache_write - price.cache_read) / 1_000_000
    assert premium < 0.1 * -cost["difference"]["mean"] * cost["pairs"]


def test_the_leads_the_control_is_missing_are_the_ones_the_readme_names() -> None:
    first, second = _rows("status", "0.3-baseline"), _rows("status", "0.3-research-on-opus")
    missing = {row["case_id"] for row in first} - {row["case_id"] for row in second}
    categories = [row["category"] for row in first if row["case_id"] in missing]

    assert {name: categories.count(name) for name in sorted(set(categories))} == {
        "borderline": 5,
        "discovery": 1,
        "history": 5,
    }
    assert (
        f"The {len(missing)} are all 5 `borderline` leads, all 5 `history` leads and one `discovery` lead"
        in PROSE
    )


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


def test_the_main_readme_says_what_version_0_3_scored() -> None:
    rows = _rows("status", "0.3-baseline")
    summary = metrics.summarize(rows)
    accuracy, history = summary["accuracy"], summary["by_category"]["history"]["runs"]
    low, high = summary["majority_vote"]["ci95"]
    others = [row for row in rows if row["category"] != "history"]

    assert summary["repeats"] == 1
    assert "| Status accuracy | 48 leads, three runs each | 48 leads, one run each |" in MAIN_README
    assert (
        f"It has been run once on each lead: {accuracy['correct']} of {accuracy['total']} had the expected "
        f"status (95% interval {low:.1%} to {high:.1%}), and {history['correct']} of the {history['total']} "
        "CRM-history leads did, against none before."
    ) in MAIN_PROSE
    assert (
        f"On the other {len(others)} leads the count is the same as before, "
        f"{sum(row['correct'] for row in others)}."
    ) in MAIN_PROSE
    # "The same as before": what 0.2's majority status got on those leads.
    before = metrics.summarize(_rows("status", "0.2-baseline"))["by_category"]
    assert sum(
        entry["majority_vote"]["correct"] for category, entry in before.items() if category != "history"
    ) == sum(row["correct"] for row in others)
    assert before["history"]["runs"]["correct"] == 0


def test_the_main_readme_cost_figures_match_the_committed_runs() -> None:
    cost = metrics.summarize(_rows("status", "0.3-baseline"))["cost"]
    per_run, by_status = cost["per_run_usd"], cost["by"]["status"]

    def cells(spread: dict) -> str:
        return f"| {format_usd(spread['mean'])} | {format_usd(spread['min'])} | {format_usd(spread['max'])} |"

    assert f"| All {per_run['runs']} {cells(per_run)}" in MAIN_README
    for status in metrics.STATUSES:
        assert (
            f"| {by_status[status]['runs']} that ended `{status}` {cells(by_status[status])}" in MAIN_README
        )
    opus = cost["by_model"]["claude-opus-5-5"]["cost_usd"]
    assert f"`claude-opus-5-5` was {opus / cost['total_usd']:.1%} of the total." in MAIN_PROSE

    first, second = _rows("status", "0.3-baseline"), _rows("status", "0.3-research-on-opus")
    comparison = compare.compare(first, second)
    paired = comparison["cost"]
    assert comparison["same_status"]["count"] == comparison["pairs"] == paired["pairs"]
    assert (
        f"covers {comparison['pairs']} of the {_config('status', '0.3-research-on-opus')['cases']} leads. "
        f"On those {comparison['pairs']} the status was the same with either model on every lead, and a "
        f"run cost {format_usd(paired['first_mean'])} instead of {format_usd(paired['second_mean'])}."
    ) in MAIN_PROSE
    assert set(comparison["by_category"]) == {"clear", "discovery"}  # "the easy leads"


def test_the_main_readme_says_the_injection_benchmark_has_not_been_run_on_0_3() -> None:
    # Delete this test, and the paragraph it guards, when a 0.3 injection result is committed.
    assert not [name for name in _results("injection") if name.startswith("0.3")]
    assert "**This benchmark has not been run on version 0.3**" in MAIN_PROSE
    assert "| Prompt-injection benchmark | 28 variants, two runs each | not run |" in MAIN_README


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
