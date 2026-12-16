"""Batch runs: concurrency, error isolation, ranking and the leads-file loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import anthropic
import pytest

from gtm_agent import BatchResult, load_leads, rank_results, resume_gtm_agent, run_batch
from gtm_agent.errors import ConfigError, LLMRefusalError
from gtm_agent.schemas import DiscoveryResult, Qualification, Recommendation, ResearchBrief
from tests import fakes
from tests.fakes import FakeLLM

LEADS = [
    {"company": "BrightWave Health"},
    {"company": "TinyFox Studio"},
    {"company": "Halcyon Freight"},
    {"company": "Northwind Logistics"},
]


def verdict_for(user: str) -> dict[str, Any]:
    """A different verdict per sample account, keyed on the company name in the prompt."""
    if "TinyFox" in user:
        return fakes.qualification("disqualified", 10, 5)
    if "BrightWave" in user:
        return fakes.qualification("needs_discovery", 55, 30, missing_info=["Budget"])
    if "Halcyon" in user:
        return fakes.qualification("qualified", 70, 60)
    return fakes.qualification("qualified", 90, 95)


def draft_for(user: str) -> dict[str, Any]:
    priority = "medium" if "Halcyon" in user else "low" if "BrightWave" in user else "high"
    return fakes.recommendation(priority=priority)


def scripted() -> FakeLLM:
    return FakeLLM({Qualification: verdict_for, Recommendation: draft_for})


def thread(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def result(
    index: int, status: str | None, fit: int = 0, intent: int = 0, priority: str | None = None
) -> BatchResult:
    if status is None:
        return BatchResult(index=index, lead={}, thread_id=f"t{index}", error="boom")
    state = {
        "qualification": {"status": status, "fit_score": fit, "intent_score": intent},
        "recommendation": {"priority": priority} if priority else {},
    }
    return BatchResult(index=index, lead={}, thread_id=f"t{index}", state=state)


# ── run_batch ────────────────────────────────────────────────────────────────────────────────
def test_results_come_back_in_input_order(make_graph) -> None:
    results = run_batch(LEADS, graph=make_graph(scripted()))

    assert [r.index for r in results] == [0, 1, 2, 3]
    assert [r.lead for r in results] == LEADS
    assert all(r.ok for r in results)
    assert [r.state["qualification"]["status"] for r in results] == [
        "needs_discovery",
        "disqualified",
        "qualified",
        "qualified",
    ]
    assert len({r.thread_id for r in results}) == 4


def test_one_failing_lead_does_not_stop_the_others(make_graph) -> None:
    def qualify(user: str) -> Any:
        return LLMRefusalError("cyber") if "BrightWave" in user else verdict_for(user)

    results = run_batch(LEADS, graph=make_graph(FakeLLM({Qualification: qualify})))

    assert [r.ok for r in results] == [False, True, True, True]
    assert results[0].error == "The model declined this request (category: cyber)."
    assert results[0].state is None


def test_an_unusable_lead_is_reported_not_raised(make_graph) -> None:
    results = run_batch([{"contact_name": "No Company"}, "not a lead", LEADS[3]], graph=make_graph())

    assert [r.ok for r in results] == [False, False, True]
    assert results[0].error == "A lead needs a non-empty 'company' or 'domain'."
    assert results[1].lead == {}


def test_a_failed_lead_can_be_resumed_and_finished_ones_are_forgotten(make_graph) -> None:
    outage = {"on": True}

    def qualify(user: str) -> Any:
        return LLMRefusalError() if outage["on"] and "BrightWave" in user else verdict_for(user)

    llm = FakeLLM({Qualification: qualify})
    graph = make_graph(llm)
    results = run_batch(LEADS, graph=graph)
    failed, finished = results[0], results[3]

    assert graph.get_state(thread(finished.thread_id)).values == {}
    assert graph.get_state(thread(failed.thread_id)).next == ("qualify",)

    outage["on"] = False
    research_calls = len(llm.calls_for(ResearchBrief))
    state = resume_gtm_agent(failed.thread_id, graph=graph)

    assert state["lead"] == {"company": "BrightWave Health"}
    assert state["stage"] == "recommend"
    assert len(llm.calls_for(ResearchBrief)) == research_calls  # research was not repeated


def test_an_error_every_lead_would_hit_stops_the_batch(make_graph) -> None:
    llm = FakeLLM({ResearchBrief: fakes.api_error(anthropic.AuthenticationError, 401)})
    results = run_batch(LEADS, graph=make_graph(llm), max_workers=1)

    assert results[0].error.startswith("Anthropic rejected the credentials (401).")
    assert [r.error for r in results[1:]] == [f"Skipped: {results[0].error}"] * 3
    assert len(llm.calls) == 1


def test_a_rate_limit_fails_only_that_lead(make_graph) -> None:
    def research(user: str) -> Any:
        return fakes.api_error(anthropic.RateLimitError, 429) if "TinyFox" in user else fakes.research()

    results = run_batch(LEADS, graph=make_graph(FakeLLM({ResearchBrief: research})), max_workers=1)

    assert [r.ok for r in results] == [True, False, True, True]
    assert results[1].error.startswith("Rate limited (429)")


def test_on_result_is_called_once_per_lead(make_graph) -> None:
    seen: list[int] = []
    results = run_batch(LEADS, graph=make_graph(scripted()), on_result=lambda r: seen.append(r.index))

    assert sorted(seen) == [0, 1, 2, 3]
    assert len(results) == 4


def test_runs_sharing_a_graph_do_not_mix_state(make_graph) -> None:
    leads = [dict(LEADS[i % 4], contact_name=f"Contact {i}") for i in range(24)]
    results = run_batch(leads, graph=make_graph(scripted()), max_workers=8)

    assert all(r.ok for r in results)
    for lead, r in zip(leads, results, strict=True):
        assert r.state["lead"] == lead
        expected = verdict_for(lead["company"])["status"]
        assert r.state["qualification"]["status"] == expected
        assert r.state["log"][0].startswith(f"Researched {lead['company']}:")
        # Usage is this run's own: 2 calls when disqualified, 3 when qualified, and 5 with a
        # discovery round, which takes one turn to ask for lookups and one to report.
        assert (
            r.state["usage"]["llm_calls"]
            == {"disqualified": 2, "needs_discovery": 5, "qualified": 3}[expected]
        )


def test_a_batch_never_stops_to_ask_a_person(make_graph) -> None:
    # Nobody is watching a batch, so discovery is offered the lookups and nothing else.
    llm = scripted()
    results = run_batch(LEADS, graph=make_graph(llm))

    offered = [turn.tools for turn in llm.calls_for(DiscoveryResult)]
    assert offered and all("ask_human" not in tools for tools in offered)
    assert all(r.ok and r.state["pending_question"] == "" for r in results)


def test_an_exception_in_the_callback_propagates(make_graph) -> None:
    def explode(_result: BatchResult) -> None:
        raise RuntimeError("callback failed")

    with pytest.raises(RuntimeError, match="callback failed"):
        run_batch(LEADS, graph=make_graph(), on_result=explode)


def test_edge_cases(make_graph) -> None:
    assert run_batch([], graph=make_graph()) == []
    with pytest.raises(ValueError, match="max_workers"):
        run_batch(LEADS, graph=make_graph(), max_workers=0)


def test_one_off_configuration_builds_a_graph() -> None:
    results = run_batch(LEADS[:1], llm=scripted())
    assert results[0].ok

    main, research = scripted(), FakeLLM()
    assert run_batch(LEADS[:1], llm=main, research_llm=research)[0].ok
    assert research.schemas() == [ResearchBrief] and ResearchBrief not in main.schemas()


# ── rank_results ─────────────────────────────────────────────────────────────────────────────
def test_ranking_puts_the_best_prospects_first_and_failures_last() -> None:
    results = [
        result(0, None),
        result(1, "disqualified", 20, 10),
        result(2, "needs_discovery", 99, 99, "high"),
        result(3, "qualified", 70, 60, "medium"),
        result(4, "qualified", 60, 50, "high"),
        result(5, "qualified", 90, 80, "high"),
        result(6, "qualified", 60, 50, "high"),
    ]
    assert [r.index for r in rank_results(results)] == [5, 4, 6, 3, 2, 1, 0]


def test_ranking_a_real_batch(make_graph) -> None:
    ranked = rank_results(run_batch(LEADS, graph=make_graph(scripted())))
    assert [r.lead["company"] for r in ranked] == [
        "Northwind Logistics",
        "Halcyon Freight",
        "BrightWave Health",
        "TinyFox Studio",
    ]


# ── load_leads ───────────────────────────────────────────────────────────────────────────────
CSV = """Company,Website,Contact,Job Title,Email,Lead Source,Notes
Northwind Logistics,northwind.example,Jordan Rivera,Director of RevOps,jordan@northwind.example,Inbound demo request,Met at a conference
,,,,,,
BrightWave Health, ,Dana Cole,VP Ops,,,
,tinyfox.example,,,,,
"""


def test_load_leads_from_csv_maps_common_headers(tmp_path: Path) -> None:
    path = tmp_path / "leads.csv"
    path.write_text(CSV, encoding="utf-8-sig")  # a spreadsheet export, byte-order mark included

    assert load_leads(path) == [
        {
            "company": "Northwind Logistics",
            "domain": "northwind.example",
            "contact_name": "Jordan Rivera",
            "title": "Director of RevOps",
            "email": "jordan@northwind.example",
            "source": "Inbound demo request",
            "notes": "Met at a conference",
        },
        {"company": "BrightWave Health", "contact_name": "Dana Cole", "title": "VP Ops"},
        {"domain": "tinyfox.example"},
    ]


@pytest.mark.parametrize("wrap", [lambda leads: leads, lambda leads: {"leads": leads}])
def test_load_leads_from_json(tmp_path: Path, wrap) -> None:
    path = tmp_path / "leads.json"
    path.write_text(
        json.dumps(wrap([{"Company": "Acme", "job-title": "CFO", "email": ""}, {}])), encoding="utf-8"
    )

    assert load_leads(path) == [{"company": "Acme", "title": "CFO"}]


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("leads.txt", "company\nAcme\n", "use .csv or .json"),
        ("leads.csv", "company,title\n", "has no leads"),
        ("leads.csv", "contact,title\nDana,CFO\n", "Lead #1 .* needs a company or a domain"),
        ("leads.json", "{not json", "Could not parse"),
        ("leads.json", '{"leads": "Acme"}', "list of lead objects"),
        ("leads.json", '["Acme"]', "list of lead objects"),
        ("leads.json", "[]", "has no leads"),
    ],
)
def test_load_leads_rejects_unusable_files(tmp_path: Path, name: str, content: str, message: str) -> None:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ConfigError, match=message):
        load_leads(path)


def test_load_leads_reports_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Could not read"):
        load_leads(tmp_path / "missing.csv")
