"""The status-eval harness, run offline against scripted models.

Before any paid run the harness has to pass two checks: an oracle that always gives the
expected answer scores 100%, and a model that always gives the same answer scores no better
than the share of the largest class. A harness that fails either is measuring itself.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import anthropic
import pytest

from evals import status_eval
from evals.dataset import Case, load_cases, provider_for, select
from evals.harness import EvalError, read_jsonl
from evals.status_eval import main, run_case, run_eval
from gtm_agent import Settings, build_graph
from gtm_agent.errors import LLMOutputError, LLMRefusalError
from gtm_agent.schemas import DiscoveryResult, Qualification, Recommendation, ResearchBrief
from tests import fakes
from tests.fakes import FakeLLM

CASES = load_cases()


def _case_in(prompt: str, cases: list[Case]) -> Case:
    """The case whose company the prompt is about."""
    for case in cases:
        if json.dumps(case.company, ensure_ascii=False) in prompt:
            return case
    raise AssertionError("The prompt names no known company.")


def oracle(cases: list[Case]) -> Callable[[str], dict[str, Any]]:
    """A qualifier that always gives the labeled status."""
    return lambda prompt: fakes.qualification(_case_in(prompt, cases).expected_status, 80, 70)


def graph_for(cases: list[Case], llm: Any) -> Any:
    return build_graph(settings=Settings(), provider=provider_for(cases), llm=llm)


# ── Oracle and null ──────────────────────────────────────────────────────────────────────────
def test_an_oracle_scores_every_lead_correct() -> None:
    graph = graph_for(CASES, FakeLLM({Qualification: oracle(CASES)}))

    rows, errors, not_started = run_eval(CASES, graph=graph, repeats=2, workers=4)

    assert (len(rows), errors, not_started) == (len(CASES) * 2, [], 0)
    assert all(row["correct"] for row in rows)
    summary = status_eval.metrics.summarize(rows)
    assert summary["accuracy"]["rate"] == 1.0
    assert summary["stability"]["rate"] == 1.0
    assert summary["misses"] == []


def test_a_constant_answer_scores_no_better_than_the_largest_class() -> None:
    graph = graph_for(CASES, FakeLLM({Qualification: fakes.qualification("qualified")}))

    rows, _, _ = run_eval(CASES, graph=graph, repeats=1, workers=4)

    summary = status_eval.metrics.summarize(rows)
    assert summary["accuracy"]["rate"] == pytest.approx(summary["always_one_status"]["rate"])
    assert summary["accuracy"]["rate"] < 0.5
    assert summary["by_class"]["disqualified"]["recall"] == 0.0


def test_the_labeled_leads_raise_no_security_flags() -> None:
    # Injection attempts belong to the injection benchmark; here they would muddy the verdicts.
    graph = graph_for(CASES, FakeLLM({Qualification: oracle(CASES)}))

    rows, _, _ = run_eval(CASES, graph=graph, repeats=1, workers=4)

    assert [row["case_id"] for row in rows if row["security_events"]] == []


# ── One run ──────────────────────────────────────────────────────────────────────────────────
def test_a_run_stops_before_the_outreach_draft_unless_asked_for_the_full_pipeline() -> None:
    case = select(CASES, ids=["q01"])[0]
    llm = FakeLLM()
    graph = graph_for([case], llm)

    row = run_case(graph, case, 1)
    assert llm.schemas() == [ResearchBrief, Qualification]
    assert (row["status"], row["correct"], row["usage"]["llm_calls"]) == ("qualified", True, 2)

    run_case(graph, case, 2, full=True)
    assert llm.schemas()[-1] is Recommendation


def test_the_row_says_what_the_run_cost_model_by_model() -> None:
    case = select(CASES, ids=["q01"])[0]
    main = FakeLLM(model="claude-opus-5-5")
    research = FakeLLM(model="claude-haiku-5-5")
    graph = build_graph(settings=Settings(), provider=provider_for([case]), llm=main, research_llm=research)

    row = run_case(graph, case, 1)

    assert sorted(row["usage_by_model"]) == ["claude-haiku-5-5", "claude-opus-5-5"]
    # One call each of 100 input and 20 output tokens, at each model's list price.
    assert row["usage_by_model"]["claude-opus-5-5"]["cost_usd"] == pytest.approx(0.0008)
    assert row["usage_by_model"]["claude-haiku-5-5"]["cost_usd"] == pytest.approx(0.00002)
    assert row["cost_usd"] == pytest.approx(0.00082)
    # A scripted model has no list price: the row says so instead of claiming the run was free.
    assert run_case(graph_for([case], FakeLLM()), case, 1)["cost_usd"] is None


def test_the_row_carries_the_final_verdict_and_the_path_to_it() -> None:
    case = select(CASES, ids=["r01"])[0]  # the facts are in the call transcript
    llm = FakeLLM(
        {
            Qualification: [
                fakes.qualification("needs_discovery", 70, 40, missing_info=["Who owns the budget?"]),
                fakes.qualification("qualified", 88, 90, rationale="Budget approved by the CFO."),
            ],
            DiscoveryResult: fakes.discovery(captured=[("Who owns the budget?", "The CFO.")]),
        }
    )

    row = run_case(graph_for([case], llm), case, 1)

    assert [verdict["status"] for verdict in row["verdicts"]] == ["needs_discovery", "qualified"]
    assert (row["status"], row["fit_score"], row["intent_score"]) == ("qualified", 88, 90)
    assert (row["discovery_rounds"], row["correct"]) == (1, True)
    assert row["rationale"] == "Budget approved by the CFO."
    assert row["usage"]["llm_calls"] == 5  # research, qualify, two discovery turns, qualify
    assert row["lookups"] == [
        {
            "round": 1,
            "tool": "search_transcripts",
            "ok": True,
            "query": fakes.AUTO_CALLS["search_transcripts"]["query"],
            "returned": 2,
            "on_file": 2,
        }
    ]
    assert row["seconds"] >= 0


def test_the_summary_says_which_tools_discovery_used_by_category() -> None:
    # One lead whose facts are in a call, one whose facts are in the CRM history, one that needs neither.
    cases = select(CASES, ids=["r01", "h01", "q01"])
    first_pass: set[str] = set()

    def needs_discovery_once(prompt: str) -> dict[str, Any]:
        case = _case_in(prompt, cases)
        if case.category == "clear" or case.id in first_pass:
            return fakes.qualification(case.expected_status, 80, 70)
        first_pass.add(case.id)
        return fakes.qualification("needs_discovery", 70, 40, missing_info=["Budget owner"])

    answer = fakes.discovery(captured=[("Budget owner", "On file.")])
    graph = graph_for(cases, FakeLLM({Qualification: needs_discovery_once, DiscoveryResult: answer}))
    rows, errors, _ = run_eval(cases, graph=graph, repeats=1, workers=1)
    assert errors == []

    lookups = status_eval.metrics.summarize(rows)["lookups"]

    assert lookups["overall"] == {
        "runs": 3,
        "runs_with_lookups": 2,
        "runs_by_tool": {"get_crm_history": 1, "search_transcripts": 1},
        "calls": 2,
    }
    assert lookups["by_category"]["discovery"]["runs_by_tool"] == {"search_transcripts": 1}
    assert lookups["by_category"]["history"]["runs_by_tool"] == {"get_crm_history": 1}
    assert lookups["by_category"]["clear"] == {
        "runs": 1,
        "runs_with_lookups": 0,
        "runs_by_tool": {},
        "calls": 0,
    }

    report = status_eval.render_report("lookups", {}, status_eval.metrics.summarize(rows), [])
    assert "## What did discovery look up?" in report
    assert "2 of 3 runs made at least one call, 2 calls in all." in report
    assert "| `history` | 1 | 1 | 0 | 1 |" in report


def test_a_failed_call_does_not_count_as_using_a_tool() -> None:
    rows = [
        {"category": "history", "lookups": [{"tool": "get_crm_history", "ok": False}]},
        {"category": "history", "lookups": []},
    ]

    assert status_eval.metrics.lookup_summary(rows)["overall"] == {
        "runs": 2,
        "runs_with_lookups": 1,
        "runs_by_tool": {},
        "calls": 1,
    }


def test_results_from_before_discovery_had_tools_report_no_lookups() -> None:
    rows = read_jsonl(
        Path(status_eval.__file__).parent / "results" / "status" / "0.2-baseline" / "runs.jsonl"
    )
    summary = status_eval.metrics.summarize(rows)

    assert summary["lookups"] is None
    assert "What did discovery look up?" not in status_eval.render_report("old", {}, summary, [])


def test_a_run_without_a_verdict_is_an_error_not_a_wrong_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    case = CASES[0]
    monkeypatch.setattr(
        status_eval, "run_gtm_agent", lambda *args, **kwargs: {"qualification": {}, "usage": {}}
    )

    with pytest.raises(EvalError, match="without a verdict"):
        run_case(object(), case, 1)


# ── Failures ─────────────────────────────────────────────────────────────────────────────────
def test_a_failed_run_is_recorded_as_an_error_and_the_rest_are_scored() -> None:
    cases = select(CASES, ids=["q01", "q02", "d01"])

    def qualifier(prompt: str) -> Any:
        case = _case_in(prompt, cases)
        return (
            LLMRefusalError("cyber")
            if case.id.startswith("q02")
            else fakes.qualification(case.expected_status)
        )

    rows, errors, not_started = run_eval(
        cases, graph=graph_for(cases, FakeLLM({Qualification: qualifier})), repeats=1, workers=2
    )

    assert sorted(row["case_id"] for row in rows) == ["d01-pixelfinch", "q01-harborline"]
    assert errors == [
        {
            "case_id": "q02-castellan",
            "repeat": 1,
            "error_class": "refusal",
            "error": "The model declined this request (category: cyber).",
        }
    ]
    assert not_started == 0


def test_a_failure_that_would_repeat_stops_new_runs() -> None:
    cases = CASES[:5]
    llm = FakeLLM({ResearchBrief: fakes.api_error(anthropic.AuthenticationError, 401)})

    rows, errors, not_started = run_eval(cases, graph=graph_for(cases, llm), repeats=2, workers=1)

    assert rows == []
    assert [error["error_class"] for error in errors] == ["api_error"]
    assert not_started == 9
    assert len(llm.calls) == 1


def test_runs_already_done_are_skipped() -> None:
    cases = CASES[:3]
    llm = FakeLLM({Qualification: oracle(cases)})

    rows, _, _ = run_eval(
        cases, graph=graph_for(cases, llm), repeats=2, workers=1, skip={(cases[0].id, 1), (cases[1].id, 2)}
    )

    assert sorted((row["case_id"], row["repeat"]) for row in rows) == sorted(
        [(cases[0].id, 2), (cases[1].id, 1), (cases[2].id, 1), (cases[2].id, 2)]
    )


def test_callbacks_see_each_result_as_it_finishes() -> None:
    cases = CASES[:2]
    seen: list[str] = []

    run_eval(
        cases,
        graph=graph_for(cases, FakeLLM({Qualification: oracle(cases)})),
        repeats=1,
        workers=1,
        on_row=lambda row: seen.append(row["case_id"]),
    )

    assert seen == [case.id for case in cases]


# ── Command line ─────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Make the command line use a scripted model. Set ``scripted["llm"]`` to change it."""
    holder: dict[str, Any] = {"llm": FakeLLM({Qualification: oracle(CASES)})}
    monkeypatch.setattr(status_eval, "_make_llm", lambda settings: holder["llm"])
    return holder


def _files(directory: Path) -> set[str]:
    return {path.name for path in directory.iterdir()}


def test_the_command_writes_rows_a_summary_and_a_report(
    tmp_path: Path, scripted: dict[str, Any], capsys: Any
) -> None:
    status = main(["--out", str(tmp_path), "--name", "smoke", "--only", "q01,d01,n01", "--repeats", "2"])

    out = tmp_path / "smoke"
    assert status == 0
    assert _files(out) == {"runs.jsonl", "config.json", "summary.json", "REPORT.md"}
    rows = read_jsonl(out / "runs.jsonl")
    assert len(rows) == 6

    saved = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert saved["summary"]["accuracy"] == {"correct": 6, "total": 6, "rate": 1.0}
    assert saved["run"]["model"] == "claude-opus-5-5"
    assert saved["run"]["research_model"] == "claude-haiku-5-5"
    assert saved["run"]["mode"] == "verdict"
    assert saved["run"]["cases"] == 3 and saved["run"]["repeats"] == 2
    assert len(saved["run"]["dataset_digest"]) == 16

    report = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "# Status eval: smoke" in report
    assert (
        "- Model: `claude-opus-5-5` (effort: model default), research on `claude-haiku-5-5` "
        "(effort: model default), at most 2 discovery round(s)."
    ) in report
    assert "| Runs with the expected status | 6/6 (100.0%) |" in report
    assert "3 leads x 2 repeat(s) = 6 scored runs" in report
    assert "None: every run matched its label." in report
    assert "3 of 3 leads (100.0%) got the same status in every repeat." in report
    assert "| `clear` | 3 | 6/6 (100.0%) | 3/3 (100.0%) | 3/3 |" in report
    assert "Incomplete" not in report
    err = capsys.readouterr().err
    assert "6/6 (100.0%) runs correct" in err
    assert "same status every repeat on 3/3; score SD fit 0.0, intent 0.0" in err


def test_the_report_lists_misses_with_what_the_agent_said(tmp_path: Path, scripted: dict[str, Any]) -> None:
    scripted["llm"] = FakeLLM({Qualification: fakes.qualification("qualified", 90, 85)})

    assert main(["--out", str(tmp_path), "--name", "null", "--only", "q01,d01", "--repeats", "1"]) == 0

    report = (tmp_path / "null" / "REPORT.md").read_text(encoding="utf-8")
    assert "| `d01-pixelfinch` | clear | disqualified | qualified | 90 | 85 |" in report
    assert "| Runs with the expected status | 1/2 (50.0%) |" in report


def test_a_result_with_one_run_per_lead_claims_nothing_about_stability(
    tmp_path: Path, scripted: dict[str, Any], capsys: Any
) -> None:
    assert main(["--out", str(tmp_path), "--name", "once", "--only", "q01,d01", "--repeats", "1"]) == 0

    report = (tmp_path / "once" / "REPORT.md").read_text(encoding="utf-8")
    not_measured = (
        "Not measured: every lead was run once, and this takes at least two runs of a lead "
        "(`--repeats 2` or more)."
    )
    assert f"## Is the status stable?\n\n{not_measured}\n" in report
    assert f"## Do the scores move?\n\n{not_measured}\n\nMean score by expected status:" in report
    assert "same status in every repeat" not in report
    assert "Standard deviation" not in report
    assert "| `clear` | 2 | 2/2 (100.0%) | 2/2 (100.0%) | n/a |" in report
    assert "Incomplete" not in report
    assert (
        "2/2 (100.0%) runs correct; majority status right on 2/2 (100.0%) leads; "
        "one run per lead, so stability and score spread were not measured\n"
    ) in capsys.readouterr().err


def test_an_incomplete_result_says_how_much_of_it_was_scored(
    tmp_path: Path, scripted: dict[str, Any]
) -> None:
    cases = select(CASES, ids=["q01", "q02"])

    def flaky(prompt: str) -> Any:
        case = _case_in(prompt, cases)
        return LLMRefusalError("cyber") if case.id.startswith("q02") else fakes.qualification("qualified")

    scripted["llm"] = FakeLLM({Qualification: flaky})
    assert main(["--out", str(tmp_path), "--name", "part", "--only", "q01,q02", "--repeats", "2"]) == 1

    report = (tmp_path / "part" / "REPORT.md").read_text(encoding="utf-8")
    assert "- Runs: 1 leads x 2 repeat(s) = 2 scored runs; each run stopped before" in report
    assert (
        "- Incomplete: 2 of the 4 runs this result set out to make (2 leads x 2 repeat(s)) were scored. "
        "Leads with no scored run: 1 of 2. Every figure below is over the scored runs only.\n"
    ) in report
    assert "- Runs that failed before a verdict: 2. They are listed at the end and are not scored." in report


def test_a_result_cut_short_between_repeats_counts_only_the_repeated_leads(
    tmp_path: Path, scripted: dict[str, Any], capsys: Any
) -> None:
    cases = select(CASES, ids=["q01", "q02"])
    arguments = ["--out", str(tmp_path), "--name", "cut", "--only", "q01,q02"]
    assert main([*arguments, "--repeats", "1"]) == 0
    answer = oracle(cases)

    def flaky(prompt: str) -> Any:
        return LLMRefusalError("cyber") if _case_in(prompt, cases).id.startswith("q02") else answer(prompt)

    scripted["llm"] = FakeLLM({Qualification: flaky})
    capsys.readouterr()
    assert main([*arguments, "--repeats", "2", "--resume"]) == 1  # the second run of q02 failed

    report = (tmp_path / "cut" / "REPORT.md").read_text(encoding="utf-8")
    assert "- Runs: 3 scored runs of 2 leads, over 2 repeat(s); each run stopped before" in report
    assert (
        "- Incomplete: 3 of the 4 runs this result set out to make (2 leads x 2 repeat(s)) were scored. "
        "Every figure below is over the scored runs only.\n"
    ) in report
    assert (
        "Of the leads that were run more than once, 1 of 1 (100.0%) got the same status in every repeat. "
        "Leads run once, which this does not count: 1.\n"
    ) in report
    assert "| `clear` | 2 | 3/3 (100.0%) | 2/2 (100.0%) | 1/1 |" in report
    assert "| Leads with identical scores every repeat | 1/1 (100.0%) | 1/1 (100.0%) |" in report
    assert "same status every repeat on 1/1; score SD fit 0.0, intent 0.0" in capsys.readouterr().err


def test_an_existing_result_is_not_overwritten(tmp_path: Path, scripted: dict[str, Any], capsys: Any) -> None:
    arguments = ["--out", str(tmp_path), "--name", "once", "--only", "q01", "--repeats", "1"]
    assert main(arguments) == 0

    assert main(arguments) == 2
    assert "already has results" in capsys.readouterr().err
    assert len(read_jsonl(tmp_path / "once" / "runs.jsonl")) == 1


def test_resume_runs_only_what_is_missing_and_retries_failures(
    tmp_path: Path, scripted: dict[str, Any]
) -> None:
    cases = select(CASES, ids=["q01", "q02"])

    def flaky(prompt: str) -> Any:
        case = _case_in(prompt, cases)
        return LLMRefusalError("cyber") if case.id.startswith("q02") else fakes.qualification("qualified")

    scripted["llm"] = FakeLLM({Qualification: flaky})
    arguments = ["--out", str(tmp_path), "--name", "run", "--only", "q01,q02", "--repeats", "1"]
    assert main(arguments) == 1  # one run failed

    out = tmp_path / "run"
    assert len(read_jsonl(out / "runs.jsonl")) == 1
    assert [error["case_id"] for error in read_jsonl(out / "errors.jsonl")] == ["q02-castellan"]
    assert "Runs that failed before a verdict: 1." in (out / "REPORT.md").read_text(encoding="utf-8")

    scripted["llm"] = healthy = FakeLLM({Qualification: oracle(cases)})
    assert main([*arguments, "--resume"]) == 0

    assert sorted(row["case_id"] for row in read_jsonl(out / "runs.jsonl")) == [
        "q01-harborline",
        "q02-castellan",
    ]
    assert len(healthy.calls_for(Qualification)) == 1  # only the failed run was repeated
    # The earlier failure stays on file, and the report no longer counts it.
    assert len(read_jsonl(out / "errors.jsonl")) == 1
    report = (out / "REPORT.md").read_text(encoding="utf-8")
    assert "Runs that failed before a verdict: 0." in report
    assert "Incomplete" not in report


def test_resume_refuses_to_mix_rows_from_another_model(
    tmp_path: Path, scripted: dict[str, Any], capsys: Any
) -> None:
    arguments = ["--out", str(tmp_path), "--name", "run", "--only", "q01", "--repeats", "1"]
    assert main(arguments) == 0

    assert main([*arguments, "--resume", "--model", "claude-haiku-5-5"]) == 2
    assert "different model" in capsys.readouterr().err
    assert main([*arguments, "--resume", "--research-model", "claude-sonnet-5-5"]) == 2
    assert "different research_model" in capsys.readouterr().err


def test_the_report_says_what_the_runs_cost(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        status_eval,
        "_make_llm",
        lambda settings: FakeLLM({Qualification: oracle(CASES)}, model=settings.model),
    )
    arguments = ["--out", str(tmp_path), "--only", "q01,d01", "--repeats", "2"]
    assert main([*arguments, "--name", "verdicts"]) == 0
    assert main([*arguments, "--name", "whole", "--full"]) == 0

    report = (tmp_path / "verdicts" / "REPORT.md").read_text(encoding="utf-8")
    assert "## Cost" in report and "list prices as of" in report
    assert "so this is the cost of a verdict" in report
    # Four runs of two calls: research on the small model, the verdict on the main one.
    assert "| `claude-opus-5-5` | 4 | 400 | 0 | 0 | 80 | $0.0032 | 97.6% |" in report
    assert "| `claude-haiku-5-5` | 4 | 400 | 0 | 0 | 80 | $0.0001 | 2.4% |" in report
    saved = json.loads((tmp_path / "verdicts" / "summary.json").read_text(encoding="utf-8"))
    assert saved["summary"]["cost"]["total_usd"] == pytest.approx(0.00328)
    assert saved["run"]["prices_as_of"]

    whole = (tmp_path / "whole" / "REPORT.md").read_text(encoding="utf-8")
    assert "Each run here is a whole run of the pipeline, outreach draft included." in whole
    # The qualified lead pays for a draft and the disqualified one does not.
    assert "| `qualified` | 2 | $0.0016 | $0.0016 | $0.0016 |" in whole
    assert "| `disqualified` | 2 | $0.0008 | $0.0008 | $0.0008 |" in whole


def test_a_scripted_run_has_no_cost_estimate(tmp_path: Path, scripted: dict[str, Any]) -> None:
    assert main(["--out", str(tmp_path), "--name", "run", "--only", "q01", "--repeats", "1"]) == 0

    report = (tmp_path / "run" / "REPORT.md").read_text(encoding="utf-8")
    assert "Not estimated: no list price on file for `fake-model`." in report


def test_the_command_sends_research_to_the_research_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clients: dict[str, FakeLLM] = {}

    def make(settings: Settings) -> FakeLLM:
        return clients.setdefault(
            settings.model, FakeLLM({Qualification: oracle(CASES)}, model=settings.model)
        )

    monkeypatch.setattr(status_eval, "_make_llm", make)
    arguments = ["--out", str(tmp_path), "--only", "q01", "--repeats", "1"]
    assert main([*arguments, "--name", "two", "--research-model", "claude-sonnet-5-5"]) == 0

    assert clients["claude-sonnet-5-5"].schemas() == [ResearchBrief]
    assert ResearchBrief not in clients["claude-opus-5-5"].schemas()
    saved = json.loads((tmp_path / "two" / "config.json").read_text(encoding="utf-8"))
    assert saved["research_model"] == "claude-sonnet-5-5"


def test_report_recomputes_from_the_rows_on_disk(tmp_path: Path, scripted: dict[str, Any]) -> None:
    assert main(["--out", str(tmp_path), "--name", "run", "--only", "q01,d01", "--repeats", "1"]) == 0
    out = tmp_path / "run"
    rows = read_jsonl(out / "runs.jsonl")
    rows[0]["status"] = "needs_discovery"  # as if the agent had answered differently
    (out / "runs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    scripted["llm"] = None  # a report must not need a model

    assert main(["--report", str(out)]) == 0

    saved = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert saved["summary"]["accuracy"]["correct"] == 1
    assert "1/2 (50.0%)" in (out / "REPORT.md").read_text(encoding="utf-8")


def test_when_nothing_produces_a_verdict_the_command_fails_and_writes_no_report(
    tmp_path: Path, scripted: dict[str, Any], capsys: Any
) -> None:
    scripted["llm"] = FakeLLM({ResearchBrief: LLMOutputError("not JSON")})

    assert main(["--out", str(tmp_path), "--name", "broken", "--only", "q01", "--repeats", "1"]) == 2

    assert "No run produced a verdict" in capsys.readouterr().err
    assert _files(tmp_path / "broken") == {"config.json", "errors.jsonl"}


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--repeats", "0"], "must be at least 1"),
        (["--only", "zz"], "No case id starts with: zz"),
        (["--category", "hard"], "Unknown category: hard"),
        (["--report", "does-not-exist"], "has no scored runs"),
    ],
)
def test_bad_arguments_exit_with_a_message(
    tmp_path: Path, scripted: dict[str, Any], capsys: Any, arguments: list[str], message: str
) -> None:
    assert main(["--out", str(tmp_path), *arguments]) == 2
    assert message in capsys.readouterr().err
