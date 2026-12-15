"""The plumbing the evals share: running jobs, classifying failures, files and tables."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import anthropic
import pytest

from evals import harness
from gtm_agent import Settings
from gtm_agent.errors import ConfigError, LLMOutputError, LLMRefusalError, LLMTruncatedError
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


# ── Provenance ───────────────────────────────────────────────────────────────────────────────
def test_settings_are_described_without_any_secret() -> None:
    described = harness.describe_settings(Settings(model="claude-test", max_discovery_rounds=1))

    assert described["model"] == "claude-test"
    assert described["max_discovery_rounds"] == 1
    assert described["custom_icp"] is False
    assert set(described["versions"]) == {"gtm_agent", "anthropic", "langgraph", "python"}
    assert not any("key" in name.lower() for name in described)


# ── Report formatting ────────────────────────────────────────────────────────────────────────
def test_numbers_are_formatted_for_a_report() -> None:
    assert harness.pct(0.8611) == "86.1%"
    assert harness.pct(None) == "n/a"
    assert harness.num(1.26) == "1.3"
    assert harness.num(12.0, 0) == "12"
    assert harness.num(None) == "n/a"
    assert harness.fraction({"correct": 12, "total": 15, "rate": 0.8}) == "12/15 (80.0%)"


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
