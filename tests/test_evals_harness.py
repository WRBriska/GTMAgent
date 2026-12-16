"""The plumbing the evals share: running jobs, classifying failures, files and tables."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import anthropic
import pytest

from evals import harness
from gtm_agent import Settings
from gtm_agent.errors import (
    ConfigError,
    LLMOutputError,
    LLMRefusalError,
    LLMTruncatedError,
    describe_error,
)
from tests import fakes


def _label(job: int) -> dict[str, Any]:
    return {"job": job}


# ── Running ──────────────────────────────────────────────────────────────────────────────────
def test_every_job_is_run_and_its_row_returned() -> None:
    rows, errors, not_started = harness.run_jobs(
        [1, 2, 3], lambda job: {"job": job, "double": job * 2}, label=_label, workers=2
    )

    assert sorted(row["double"] for row in rows) == [2, 4, 6]
    assert errors == []
    assert not_started == 0


def test_a_job_that_raises_becomes_an_error_record_and_the_rest_still_run() -> None:
    def run(job: int) -> dict[str, Any]:
        if job == 2:
            raise LLMRefusalError("cyber")
        return {"job": job}

    rows, errors, not_started = harness.run_jobs([1, 2, 3], run, label=_label, workers=1)

    assert sorted(row["job"] for row in rows) == [1, 3]
    assert errors == [
        {"job": 2, "error_class": "refusal", "error": "The model declined this request (category: cyber)."}
    ]
    assert not_started == 0


def test_a_failure_that_would_repeat_stops_the_jobs_that_have_not_started() -> None:
    started: list[int] = []

    def run(job: int) -> dict[str, Any]:
        started.append(job)
        raise ConfigError("no credentials")

    rows, errors, not_started = harness.run_jobs([1, 2, 3, 4], run, label=_label, workers=1)

    assert rows == []
    assert started == [1]
    assert [error["error_class"] for error in errors] == ["config"]
    assert not_started == 3


def test_callbacks_run_in_the_calling_thread_as_each_job_finishes() -> None:
    caller = threading.get_ident()
    seen: list[tuple[str, int, bool]] = []

    def run(job: int) -> dict[str, Any]:
        if job == 2:
            raise RuntimeError("boom")
        return {"job": job}

    harness.run_jobs(
        [1, 2, 3],
        run,
        label=_label,
        workers=3,
        on_row=lambda row: seen.append(("row", row["job"], threading.get_ident() == caller)),
        on_error=lambda record: seen.append(("error", record["job"], threading.get_ident() == caller)),
    )

    assert sorted(seen) == [("error", 2, True), ("row", 1, True), ("row", 3, True)]


def test_no_jobs_is_not_an_error() -> None:
    assert harness.run_jobs([], lambda job: {}, label=_label, workers=4) == ([], [], 0)


def test_workers_must_be_positive() -> None:
    with pytest.raises(ValueError, match="workers must be at least 1"):
        harness.run_jobs([1], lambda job: {}, label=_label, workers=0)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (LLMRefusalError("cyber"), "refusal"),
        (LLMTruncatedError("cut off"), "truncated"),
        (LLMOutputError("not JSON"), "bad_output"),
        (fakes.api_error(anthropic.RateLimitError, 429), "rate_limit"),
        (fakes.api_error(anthropic.InternalServerError, 500), "api_error"),
        (ConfigError("no credentials"), "config"),
        (RuntimeError("boom"), "harness_error"),
    ],
)
def test_failures_are_classified(error: Exception, expected: str) -> None:
    assert harness.classify_error(error) == expected


def test_a_timeout_is_its_own_class() -> None:
    assert harness.classify_error(fakes.timeout_error()) == "timeout"


# ── What a result keeps of a failure ─────────────────────────────────────────────────────────
# The API's own words about a failure can name a request or say something about the account.
_API_TEXT = "Error code: 400 - this account cannot do that (request req_0123456789)"
_API_BODY = {
    "type": "error",
    "error": {"type": "invalid_request_error", "message": "This account cannot do that."},
    "request_id": "req_0123456789",
}


def test_an_api_error_is_recorded_by_its_status_and_type_alone() -> None:
    error = fakes.api_error(anthropic.BadRequestError, 400, _API_TEXT, body=_API_BODY)

    assert harness.recorded_error(error) == "Anthropic API error 400 (invalid_request_error)"
    assert "req_0123456789" in describe_error(error)


@pytest.mark.parametrize(
    "error_type, status, expected",
    [
        (anthropic.PermissionDeniedError, 403, "Anthropic API error 403 (invalid_request_error)"),
        (anthropic.NotFoundError, 404, "Anthropic API error 404 (invalid_request_error)"),
        (anthropic.InternalServerError, 500, "Anthropic API error 500 (invalid_request_error)"),
    ],
)
def test_every_kind_of_api_status_error_loses_its_message(
    error_type: type[anthropic.APIStatusError], status: int, expected: str
) -> None:
    error = fakes.api_error(error_type, status, _API_TEXT, body=_API_BODY)

    assert harness.recorded_error(error) == expected


@pytest.mark.parametrize("body", [None, "<html>Bad gateway</html>", {"error": "overloaded"}, {"error": {}}])
def test_an_api_error_with_no_type_in_its_body_is_recorded_by_its_status(body: object) -> None:
    error = fakes.api_error(anthropic.InternalServerError, 502, _API_TEXT, body=body)

    assert harness.recorded_error(error) == "Anthropic API error 502"


@pytest.mark.parametrize(
    "error",
    [
        LLMRefusalError("cyber"),
        LLMOutputError("not JSON"),
        ConfigError("no credentials"),
        fakes.api_error(anthropic.AuthenticationError, 401, _API_TEXT, body=_API_BODY),
        fakes.api_error(anthropic.RateLimitError, 429, _API_TEXT, body=_API_BODY),
        fakes.timeout_error(),
        RuntimeError("boom"),
    ],
)
def test_a_failure_described_in_our_own_words_is_recorded_as_described(error: Exception) -> None:
    recorded = harness.recorded_error(error)

    assert recorded == describe_error(error)
    assert "req_0123456789" not in recorded


def test_what_an_error_record_leaves_out_is_printed_when_the_run_fails(capsys: Any) -> None:
    def run(job: int) -> dict[str, Any]:
        raise fakes.api_error(anthropic.BadRequestError, 400, _API_TEXT, body=_API_BODY)

    _, errors, _ = harness.run_jobs([1], run, label=_label, workers=1)

    assert errors == [
        {"job": 1, "error_class": "api_error", "error": "Anthropic API error 400 (invalid_request_error)"}
    ]
    assert capsys.readouterr().err == f"  Not recorded: Anthropic API error 400: {_API_TEXT}\n"


def test_a_failure_recorded_whole_prints_nothing_more(capsys: Any) -> None:
    def run(job: int) -> dict[str, Any]:
        raise LLMRefusalError("cyber")

    harness.run_jobs([1], run, label=_label, workers=1)

    assert capsys.readouterr().err == ""


def test_without_credentials_the_live_client_is_not_built(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(harness.config, "has_credentials", lambda: False)

    with pytest.raises(ConfigError, match="No Anthropic credentials"):
        harness.make_llm(Settings())


# ── Files ────────────────────────────────────────────────────────────────────────────────────
def test_records_are_appended_one_line_each_and_read_back(tmp_path: Path) -> None:
    path = tmp_path / "runs.jsonl"

    assert harness.read_jsonl(path) == []
    harness.append_jsonl(path, {"id": 1, "text": "café ✓"})
    harness.append_jsonl(path, {"id": 2})

    assert harness.read_jsonl(path) == [{"id": 1, "text": "café ✓"}, {"id": 2}]
    assert path.read_bytes().count(b"\n") == 2
    assert b"\r" not in path.read_bytes()


def test_json_is_written_readably_and_read_back(tmp_path: Path) -> None:
    path = tmp_path / "config.json"

    harness.write_json(path, {"model": "m", "nested": {"n": 1}})

    assert harness.read_json(path) == {"model": "m", "nested": {"n": 1}}
    assert path.read_text(encoding="utf-8").endswith("}\n")
    assert b"\r" not in path.read_bytes()


# ── Result directories ───────────────────────────────────────────────────────────────────────
def test_a_new_result_directory_is_created_with_its_config(tmp_path: Path) -> None:
    out = tmp_path / "results" / "first"
    run = {"model": "m", "dataset_digest": "abc"}

    existing = harness.open_results(out, run, comparable=("model", "dataset_digest"), resume=False)

    assert existing == []
    assert run["started"].endswith("UTC")
    assert harness.read_json(out / harness.CONFIG_FILE) == run


def test_a_directory_with_results_is_not_overwritten_without_resume(tmp_path: Path) -> None:
    harness.append_jsonl(tmp_path / harness.RUNS_FILE, {"id": 1})

    with pytest.raises(harness.EvalError, match="already has results"):
        harness.open_results(tmp_path, {"model": "m"}, comparable=("model",), resume=False)


def test_resuming_returns_the_rows_and_keeps_the_original_start_time(tmp_path: Path) -> None:
    harness.write_json(tmp_path / harness.CONFIG_FILE, {"model": "m", "started": "2026-01-01 10:00 UTC"})
    harness.append_jsonl(tmp_path / harness.RUNS_FILE, {"id": 1})
    run = {"model": "m", "workers": 9}

    existing = harness.open_results(tmp_path, run, comparable=("model",), resume=True)

    assert existing == [{"id": 1}]
    assert run["started"] == "2026-01-01 10:00 UTC"
    assert harness.read_json(tmp_path / harness.CONFIG_FILE)["workers"] == 9


def test_rows_from_a_different_setup_cannot_be_mixed_in(tmp_path: Path) -> None:
    harness.write_json(tmp_path / harness.CONFIG_FILE, {"model": "m", "dataset_digest": "abc"})
    harness.append_jsonl(tmp_path / harness.RUNS_FILE, {"id": 1})

    with pytest.raises(harness.EvalError, match="a different model, dataset_digest"):
        harness.open_results(
            tmp_path,
            {"model": "other", "dataset_digest": "xyz"},
            comparable=("model", "dataset_digest"),
            resume=True,
        )
    # The old config is left as it was.
    assert harness.read_json(tmp_path / harness.CONFIG_FILE)["model"] == "m"


def test_a_failure_stays_listed_only_until_the_same_run_succeeds(tmp_path: Path) -> None:
    harness.append_jsonl(tmp_path / harness.ERRORS_FILE, {"id": "a", "repeat": 1, "error": "x"})
    harness.append_jsonl(tmp_path / harness.ERRORS_FILE, {"id": "b", "repeat": 1, "error": "y"})
    harness.append_jsonl(tmp_path / harness.RUNS_FILE, {"id": "a", "repeat": 1})

    unresolved = harness.unresolved_errors(tmp_path, lambda record: (record["id"], record["repeat"]))

    assert [error["id"] for error in unresolved] == ["b"]


# ── Provenance ───────────────────────────────────────────────────────────────────────────────
def test_settings_are_described_without_any_secret() -> None:
    described = harness.describe_settings(Settings(model="claude-test", max_discovery_rounds=1))

    assert described["model"] == "claude-test"
    assert (described["research_model"], described["research_effort"]) == ("claude-haiku-5-5", None)
    assert described["max_discovery_rounds"] == 1
    assert described["custom_icp"] is False
    assert set(described["versions"]) == {"gtm_agent", "anthropic", "langgraph", "python"}
    assert not any("key" in name.lower() for name in described)


def test_a_report_names_the_research_model_when_it_is_another_one() -> None:
    two = harness.describe_settings(Settings(research_effort="low"))
    assert harness.describe_models(two) == (
        "`claude-opus-5-5` (effort: model default), research on `claude-haiku-5-5` (effort: low)"
    )

    one = harness.describe_settings(Settings(effort="high", research_model="claude-opus-5-5"))
    one["research_effort"] = "high"
    assert harness.describe_models(one) == "`claude-opus-5-5` (effort: high)"
    # A result from before research had its own model has no such keys.
    assert harness.describe_models({"model": "claude-opus-5-5", "effort": None}) == (
        "`claude-opus-5-5` (effort: model default)"
    )


def test_the_usage_table_counts_the_whole_prompt() -> None:
    plain = {
        "total": {"llm_calls": 4, "input_tokens": 9000, "output_tokens": 800},
        "per_run": {"llm_calls": 2.0, "input_tokens": 4500.0, "output_tokens": 400.0},
    }
    assert harness.usage_rows(plain) == [
        ("Model calls", 4, "2.00"),
        ("Input tokens", "9,000", "4500"),
        ("Output tokens", "800", "400"),
    ]

    cached = {
        "total": {**plain["total"], "cache_read_input_tokens": 6000, "cache_creation_input_tokens": 1000},
        "per_run": {
            **plain["per_run"],
            "cache_read_input_tokens": 3000.0,
            "cache_creation_input_tokens": 500.0,
        },
    }
    # The API reports cached tokens apart from the rest of the prompt. The table adds them back.
    assert harness.usage_rows(cached) == [
        ("Model calls", 4, "2.00"),
        ("Input tokens", "16,000", "8000"),
        ("&nbsp;&nbsp;of which read from the prompt cache", "6,000", "3000"),
        ("&nbsp;&nbsp;of which written to the prompt cache", "1,000", "500"),
        ("Output tokens", "800", "400"),
    ]


def test_a_row_records_what_the_run_cost() -> None:
    state = {
        "usage_by_model": {
            "claude-opus-5-5": {"llm_calls": 2, "input_tokens": 4000, "cost_usd": 0.05},
            "claude-haiku-5-5": {"llm_calls": 1, "input_tokens": 3000, "cost_usd": 0.001},
        }
    }
    fields = harness.run_cost(state)

    assert fields["usage_by_model"] == state["usage_by_model"]
    assert fields["usage_by_model"] is not state["usage_by_model"]
    assert fields["cost_usd"] == pytest.approx(0.051)
    # No price on file is not the same as free.
    assert harness.run_cost({"usage_by_model": {"my-model": {"llm_calls": 1}}})["cost_usd"] is None
    assert harness.run_cost({}) == {"usage_by_model": {}, "cost_usd": None}


def test_the_cost_section_of_a_report() -> None:
    cost = {
        "total_usd": 1.25,
        "per_run_usd": {"runs": 10, "mean": 0.125, "median": 0.11, "min": 0.04, "max": 0.31},
        "by_model": {
            "claude-haiku-5-5": {
                "llm_calls": 10,
                "input_tokens": 30000,
                "output_tokens": 9000,
                "cost_usd": 0.05,
            },
            "claude-opus-5-5": {
                "llm_calls": 25,
                "input_tokens": 120000,
                "cache_read_input_tokens": 40000,
                "output_tokens": 30000,
                "cost_usd": 1.2,
            },
        },
        "unpriced_models": [],
        "by": {
            "status": {
                "qualified": {"runs": 6, "mean": 0.15, "median": 0.15, "min": 0.1, "max": 0.31},
                "disqualified": {"runs": 4, "mean": 0.0875, "median": 0.09, "min": 0.04, "max": 0.12},
            },
            "category": {"clear": {"runs": 10, "mean": 0.125, "median": 0.11, "min": 0.04, "max": 0.31}},
        },
    }
    lines = harness.cost_lines(
        cost,
        {"prices_as_of": "2026-11-03"},
        scope="Each run is a whole run.",
        breakdowns=(("status", "Runs that ended as"), ("category", "Category")),
    )
    text = "\n".join(lines)

    assert lines[:3] == ["", "## Cost", ""]
    assert "list prices as of 2026-11-03" in text and text.count("Each run is a whole run.") == 1
    assert "| 10 | $1.25 | $0.1250 | $0.1100 | $0.0400 | $0.3100 |" in text
    # The model that cost the most comes first.
    assert text.index("`claude-opus-5-5`") < text.index("`claude-haiku-5-5`")
    assert "| `claude-opus-5-5` | 25 | 120,000 | 40,000 | 0 | 30,000 | $1.20 | 96.0% |" in text
    assert "| `claude-haiku-5-5` | 10 | 30,000 | 0 | 0 | 9,000 | $0.0500 | 4.0% |" in text
    assert "| `qualified` | 6 | $0.1500 | $0.1000 | $0.3100 |" in text
    # A breakdown with one group says nothing the totals do not.
    assert "| Category |" not in text


def test_the_cost_section_says_when_it_has_no_estimate() -> None:
    assert harness.cost_lines(None, {}, scope="") == []

    unpriced = {
        "total_usd": 0.0,
        "per_run_usd": {"runs": 2, "mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0},
        "by_model": {"my-model": {"llm_calls": 4, "input_tokens": 900}},
        "unpriced_models": ["my-model"],
        "by": {},
    }
    assert harness.cost_lines(unpriced, {}, scope="")[-1] == (
        "Not estimated: no list price on file for `my-model`."
    )

    mixed = {
        **unpriced,
        "total_usd": 0.5,
        "by_model": {**unpriced["by_model"], "claude-opus-5-5": {"cost_usd": 0.5}},
    }
    text = "\n".join(harness.cost_lines(mixed, {}, scope=""))
    assert "| `my-model` | 4 | 900 | 0 | 0 | 0 | no price on file | n/a |" in text
    assert "Not counted: calls to `my-model`, which has no list price on file." in text


def test_the_live_clients_of_an_eval_share_one_http_client(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(harness.config, "has_credentials", lambda: True)
    built: list[dict[str, Any]] = []

    def fake_client(**options: Any) -> object:
        built.append(options)
        return object()

    monkeypatch.setattr(harness.anthropic, "Anthropic", fake_client)
    harness._api_client.cache_clear()
    try:
        main = harness.make_llm(Settings())
        research = harness.make_llm(Settings().for_research())
        assert main.client is research.client
        assert (main.settings.model, research.settings.model) == ("claude-opus-5-5", "claude-haiku-5-5")
    finally:
        harness._api_client.cache_clear()
    # More patient than the SDK's defaults, so a burst of parallel runs rides out a rate limit.
    assert built == [{"max_retries": harness.API_MAX_RETRIES, "timeout": harness.API_TIMEOUT_SECONDS}]


# ── Report formatting ────────────────────────────────────────────────────────────────────────
def test_numbers_are_formatted_for_a_report() -> None:
    assert harness.pct(0.8611) == "86.1%"
    assert harness.pct(None) == "n/a"
    assert harness.num(1.26) == "1.3"
    assert harness.num(12.0, 0) == "12"
    assert harness.num(None) == "n/a"
    assert harness.fraction({"correct": 12, "total": 15, "rate": 0.8}) == "12/15 (80.0%)"
    assert harness.fraction({"count": 3, "total": 4, "rate": 0.75}) == "3/4 (75.0%)"
    assert harness.fraction({"count": 0, "total": 0, "rate": None}) == "0/0 (n/a)"


def test_a_table_is_markdown_with_the_asked_alignment() -> None:
    assert harness.table(("Name", "Count"), [("a", 1), ("b", 22)], align="lr") == [
        "| Name | Count |",
        "| :-- | --: |",
        "| a | 1 |",
        "| b | 22 |",
    ]


def test_a_comma_separated_value_is_split() -> None:
    assert harness.split_list(" q01, d05 ,,") == ["q01", "d05"]
    assert harness.split_list(None) == []
