"""Tracing: which spans a run produces, how they nest, and that they carry no lead or model text.

The tests read spans back from the OpenTelemetry SDK's in-memory exporter, on a tracer provider
of their own: the process's global provider is never set here, so the tests do not depend on
the order they run in. One test starts a fresh process to check the real thing end to end.
"""

from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import anthropic
import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from gtm_agent import (
    ClaudeLLM,
    Settings,
    build_graph,
    resume_gtm_agent,
    run_batch,
    run_gtm_agent,
    setup_tracing,
    tracing,
)
from gtm_agent.errors import ConfigError, LLMError
from gtm_agent.schemas import DiscoveryResult, Qualification, Recommendation, ResearchBrief
from tests import fakes
from tests.fakes import FakeLLM, tool_turn

REPO = Path(__file__).resolve().parent.parent
NORTHWIND = {"company": "Northwind Logistics"}
NEEDS_DISCOVERY = fakes.qualification("needs_discovery", 70, 40, missing_info=["Budget owner", "Timeline"])
USAGE_OF_ONE_CALL = {
    "gtm.usage.llm_calls": 1,
    "gtm.usage.input_tokens": 100,
    "gtm.usage.output_tokens": 20,
    "gtm.usage.cache_read_tokens": 0,
    "gtm.usage.cache_write_tokens": 0,
}


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> TracerProvider:
    """A tracer provider of the test's own, which the agent's spans go to."""
    own = TracerProvider(shutdown_on_exit=False)
    monkeypatch.setattr(tracing, "_tracer", lambda: own.get_tracer(tracing.TRACER_NAME))
    return own


@pytest.fixture
def exported(provider: TracerProvider) -> InMemorySpanExporter:
    """Record the agent's spans. They come back in the order they ended."""
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return exporter


def named(exporter: InMemorySpanExporter, name: str) -> list[ReadableSpan]:
    return [span for span in exporter.get_finished_spans() if span.name == name]


def one(exporter: InMemorySpanExporter, name: str) -> ReadableSpan:
    (span,) = named(exporter, name)
    return span


def children(exporter: InMemorySpanExporter, parent: ReadableSpan) -> list[ReadableSpan]:
    """The spans directly under ``parent``, in the order they ended."""
    return [
        span
        for span in exporter.get_finished_spans()
        if span.parent is not None and span.parent.span_id == parent.context.span_id
    ]


def attributes(span: ReadableSpan) -> dict[str, Any]:
    return dict(span.attributes or {})


def everything_exported(exporter: InMemorySpanExporter) -> str:
    """All that a backend would receive: names, attributes, events, status and resource."""
    return "\n".join(span.to_json() for span in exporter.get_finished_spans())


# ── What a run looks like ────────────────────────────────────────────────────────────────────
def test_a_run_is_one_trace_with_a_span_per_node(make_graph, exported: InMemorySpanExporter) -> None:
    run_gtm_agent(NORTHWIND, graph=make_graph())

    root = one(exported, "gtm.run")
    assert root.parent is None
    assert [span.name for span in children(exported, root)] == [
        "gtm.node.intake",
        "gtm.node.research",
        "gtm.node.qualify",
        "gtm.node.recommend",
        "gtm.node.guard",
    ]
    assert len(exported.get_finished_spans()) == 6
    assert {span.context.trace_id for span in exported.get_finished_spans()} == {root.context.trace_id}
    assert all(span.status.status_code is StatusCode.UNSET for span in exported.get_finished_spans())


def test_a_node_span_says_what_the_step_did(make_graph, exported: InMemorySpanExporter) -> None:
    run_gtm_agent(NORTHWIND, graph=make_graph())

    assert attributes(one(exported, "gtm.node.intake")) == {"gtm.node": "intake"}
    assert attributes(one(exported, "gtm.node.research")) == {"gtm.node": "research", **USAGE_OF_ONE_CALL}
    assert attributes(one(exported, "gtm.node.qualify")) == {
        "gtm.node": "qualify",
        **USAGE_OF_ONE_CALL,
        "gtm.status": "qualified",
        "gtm.fit_score": 85,
        "gtm.intent_score": 80,
    }
    assert attributes(one(exported, "gtm.node.guard")) == {"gtm.node": "guard", "gtm.review_required": False}


def test_the_run_span_says_how_the_run_ended(make_graph, exported: InMemorySpanExporter) -> None:
    run_gtm_agent(NORTHWIND, graph=make_graph())

    assert attributes(one(exported, "gtm.run")) == {
        "gtm.resumed": False,
        "gtm.usage.llm_calls": 3,
        "gtm.usage.input_tokens": 300,
        "gtm.usage.output_tokens": 60,
        "gtm.usage.cache_read_tokens": 0,
        "gtm.usage.cache_write_tokens": 0,
        "gtm.status": "qualified",
        "gtm.fit_score": 85,
        "gtm.intent_score": 80,
        "gtm.stage": "recommend",
        "gtm.discovery_rounds": 0,
        "gtm.discovery_lookups": 0,
        "gtm.questions_asked": 0,
        "gtm.security_events": 0,
        "gtm.waiting_for_answer": False,
        "gtm.review_required": False,
    }


def test_cost_is_on_the_spans_when_the_model_has_a_price(make_graph, exported: InMemorySpanExporter) -> None:
    run_gtm_agent(NORTHWIND, graph=make_graph(FakeLLM(model="claude-opus-5-5")))

    # 100 input and 20 output tokens a call, at $4 and $20 per million.
    assert attributes(one(exported, "gtm.node.qualify"))["gtm.cost_usd"] == pytest.approx(0.0008)
    assert attributes(one(exported, "gtm.run"))["gtm.cost_usd"] == pytest.approx(0.0024)


def test_a_model_with_no_price_has_no_cost_attribute(make_graph, exported: InMemorySpanExporter) -> None:
    run_gtm_agent(NORTHWIND, graph=make_graph())  # the scripted model's id has no list price
    assert not any("gtm.cost_usd" in attributes(span) for span in exported.get_finished_spans())


def test_a_thread_id_is_exported_only_when_the_caller_chose_one(
    make_graph, exported: InMemorySpanExporter
) -> None:
    graph = make_graph()
    run_gtm_agent(NORTHWIND, graph=graph)
    run_gtm_agent(NORTHWIND, graph=graph, thread_id="deal-42")

    private, chosen = named(exported, "gtm.run")
    assert "gtm.thread_id" not in attributes(private)
    assert attributes(chosen)["gtm.thread_id"] == "deal-42"
    assert private.context.trace_id != chosen.context.trace_id  # two runs, two traces


def test_stopping_before_a_node_ends_the_span_there(make_graph, exported: InMemorySpanExporter) -> None:
    run_gtm_agent(NORTHWIND, graph=make_graph(), stop_before=["recommend"])

    root = one(exported, "gtm.run")
    assert [span.name for span in children(exported, root)] == [
        "gtm.node.intake",
        "gtm.node.research",
        "gtm.node.qualify",
    ]
    assert attributes(root)["gtm.status"] == "qualified" and attributes(root)["gtm.usage.llm_calls"] == 2
    assert "gtm.review_required" not in attributes(root)  # the guard never ran


# ── Nothing a lead, an account or a model wrote ──────────────────────────────────────────────
def test_spans_carry_no_lead_account_or_model_text(make_graph, exported: InMemorySpanExporter) -> None:
    lead = {
        "company": "Northwind Logistics",
        "contact_name": "Zebedee Quillfeather",
        "title": "Grand Vizier of Pallets",
        "email": "zebedee@northwind.example",
    }
    llm = FakeLLM(
        {
            ResearchBrief: fakes.research(company_overview="OVERVIEW-MARKER a logistics firm."),
            Qualification: [NEEDS_DISCOVERY, fakes.qualification(rationale="RATIONALE-MARKER")],
            DiscoveryResult: [
                tool_turn(("search_transcripts", {"query": "QUERY-MARKER budget"})),
                fakes.discovery(captured=[("Budget owner", "ANSWER-MARKER the CFO")]),
            ],
            Recommendation: fakes.recommendation(outreach_body="BODY-MARKER Hi Zebedee."),
        }
    )
    state = run_gtm_agent(lead, graph=make_graph(llm))
    assert "RATIONALE-MARKER" in state["qualification"]["rationale"]  # the run did use all of it
    assert one(exported, "gtm.tool search_transcripts")

    sent = everything_exported(exported)
    for private in (
        "Northwind",
        "Zebedee",
        "Quillfeather",
        "Vizier",
        "northwind.example",
        "MARKER",
        "Budget owner",
        "CFO",
    ):
        assert private not in sent, private
    assert all(not span.events and not span.links for span in exported.get_finished_spans())


def test_the_only_strings_on_a_span_come_from_fixed_lists(make_graph, exported: InMemorySpanExporter) -> None:
    # Every string value is a node name, a tool name, a status or a stage: nothing free-form.
    llm = FakeLLM({Qualification: [NEEDS_DISCOVERY, fakes.qualification()]})
    run_gtm_agent(NORTHWIND, graph=make_graph(llm))

    allowed = {"gtm.node", "gtm.tool.name", "gtm.status", "gtm.stage"}
    strings = {
        key
        for span in exported.get_finished_spans()
        for key, value in attributes(span).items()
        if isinstance(value, str)
    }
    assert strings == allowed


# ── Failures and pauses ──────────────────────────────────────────────────────────────────────
def test_a_failure_is_recorded_as_the_class_of_the_error_and_nothing_else(
    make_graph, exported: InMemorySpanExporter
) -> None:
    llm = FakeLLM({Recommendation: LLMError("could not parse: Jordan Rivera said SECRET-MARKER")})
    with pytest.raises(LLMError):
        run_gtm_agent(NORTHWIND, graph=make_graph(llm))

    failed, root = one(exported, "gtm.node.recommend"), one(exported, "gtm.run")
    for span in (failed, root):
        assert span.status.status_code is StatusCode.ERROR
        assert span.status.description == "LLMError"
        assert attributes(span)["error.type"] == "LLMError"
        assert not span.events  # no exception event: its message and stack can quote account data
    assert attributes(root) == {"gtm.resumed": False, "error.type": "LLMError"}
    assert one(exported, "gtm.node.qualify").status.status_code is StatusCode.UNSET
    sent = everything_exported(exported)
    assert "SECRET-MARKER" not in sent and "Jordan" not in sent and "Traceback" not in sent


def asks_once() -> FakeLLM:
    ask = tool_turn(("ask_human", {"question": "Has the budget been approved?"}))
    captured = fakes.discovery(captured=[("Budget", "Approved, per the rep.")])
    return FakeLLM(
        {Qualification: [NEEDS_DISCOVERY, fakes.qualification()], DiscoveryResult: [ask, captured]}
    )


def test_stopping_to_ask_a_person_is_not_an_error(make_graph, exported: InMemorySpanExporter) -> None:
    state = run_gtm_agent(NORTHWIND, graph=make_graph(asks_once()), thread_id="t-ask", ask_human=True)
    assert state["pending_question"]

    paused, root = one(exported, "gtm.node.discovery_tools"), one(exported, "gtm.run")
    assert attributes(paused) == {"gtm.node": "discovery_tools", "gtm.interrupted": True}
    assert paused.status.status_code is StatusCode.UNSET and root.status.status_code is StatusCode.UNSET
    assert attributes(one(exported, "gtm.node.discovery"))["gtm.question_pending"] is True
    assert attributes(root)["gtm.waiting_for_answer"] is True
    assert attributes(root)["gtm.stage"] == "discovery"
    assert not named(exported, "gtm.tool ask_human")  # nothing was asked of a tool yet
    assert "budget" not in everything_exported(exported).lower()  # the question is not exported


def test_resuming_is_a_new_run_span_on_the_same_thread(make_graph, exported: InMemorySpanExporter) -> None:
    graph = make_graph(asks_once())
    run_gtm_agent(NORTHWIND, graph=graph, thread_id="t-ask", ask_human=True)
    state = resume_gtm_agent("t-ask", graph=graph, answer="Yes. The CFO signed it off.")
    assert state["qualification"]["status"] == "qualified"

    first, second = named(exported, "gtm.run")
    assert (attributes(first)["gtm.resumed"], attributes(second)["gtm.resumed"]) == (False, True)
    assert attributes(first)["gtm.thread_id"] == attributes(second)["gtm.thread_id"] == "t-ask"
    assert first.context.trace_id != second.context.trace_id
    assert [span.name for span in children(exported, second)] == [
        "gtm.node.discovery_tools",
        "gtm.node.discovery",
        "gtm.node.qualify",
        "gtm.node.recommend",
        "gtm.node.guard",
    ]
    asked = one(exported, "gtm.tool ask_human")
    assert attributes(asked) == {"gtm.tool.name": "ask_human", "gtm.tool.ok": True, "gtm.tool.answered": True}
    assert attributes(second)["gtm.questions_asked"] == 1
    assert attributes(second)["gtm.waiting_for_answer"] is False
    assert "CFO" not in everything_exported(exported)  # nor is the answer


def test_an_answer_given_through_a_callback_keeps_the_run_in_one_span(
    make_graph, exported: InMemorySpanExporter
) -> None:
    run_gtm_agent(NORTHWIND, graph=make_graph(asks_once()), on_question=lambda _question: "Yes, approved.")

    root = one(exported, "gtm.run")
    assert len(named(exported, "gtm.node.discovery_tools")) == 2  # interrupted, then run again
    assert {span.context.trace_id for span in exported.get_finished_spans()} == {root.context.trace_id}
    assert attributes(root)["gtm.questions_asked"] == 1 and attributes(root)["gtm.status"] == "qualified"


# ── The Claude SDK's own spans ───────────────────────────────────────────────────────────────
def test_the_sdks_request_span_is_under_the_node_that_made_the_request(
    provider: TracerProvider, exported: InMemorySpanExporter
) -> None:
    if "open_telemetry" not in inspect.signature(anthropic.Anthropic.__init__).parameters:
        pytest.skip("this release of the Anthropic SDK does not trace its requests")
    http = fakes._httpx
    headers: list[dict[str, str]] = []

    def respond(request: Any) -> Any:
        headers.append({name.lower(): value for name, value in request.headers.items()})
        body = {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": [{"type": "text", "text": json.dumps(fakes.research())}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }
        return http.Response(200, json=body)

    # The real client and SDK, with the network replaced: nothing leaves the process.
    client = anthropic.Anthropic(
        api_key="test-key",
        http_client=http.Client(transport=http.MockTransport(respond)),
        open_telemetry={"tracer_provider": provider},
    )
    graph = build_graph(settings=Settings(), llm=ClaudeLLM(Settings(), client=client))
    run_gtm_agent(NORTHWIND, graph=graph, stop_before=["qualify"])

    request, node = one(exported, "anthropic.messages.create"), one(exported, "gtm.node.research")
    assert request.parent is not None and request.parent.span_id == node.context.span_id
    assert request.context.trace_id == one(exported, "gtm.run").context.trace_id
    # The SDK hands the trace on to the API, which is what lets server-side spans join it.
    sent = headers[0]["traceparent"].split("-")
    assert sent[1:3] == [f"{request.context.trace_id:032x}", f"{request.context.span_id:016x}"]
    # Its default is metadata only too: neither the prompt nor the answer is on the span.
    everything = everything_exported(exported)
    assert "Northwind" not in everything and "mid-market" not in everything
    # The SDK counts tokens under gen_ai.usage.*, the agent under gtm.usage.*: no token is counted twice.
    assert "gen_ai.usage.input_tokens" in attributes(request)
    assert not any(key.startswith("gen_ai.") for key in attributes(node))


# ── Discovery's tools ────────────────────────────────────────────────────────────────────────
def test_each_tool_call_is_a_span_under_its_node(make_graph, exported: InMemorySpanExporter) -> None:
    llm = FakeLLM({Qualification: [NEEDS_DISCOVERY, fakes.qualification()]})  # calls both data tools
    run_gtm_agent(NORTHWIND, graph=make_graph(llm))

    node = one(exported, "gtm.node.discovery_tools")
    search, history = children(exported, node)
    assert (search.name, history.name) == ("gtm.tool search_transcripts", "gtm.tool get_crm_history")
    assert attributes(search) == {
        "gtm.tool.name": "search_transcripts",
        "gtm.tool.ok": True,
        "gtm.tool.returned": 2,
        "gtm.tool.on_file": 2,
    }
    assert attributes(history) == {
        "gtm.tool.name": "get_crm_history",
        "gtm.tool.ok": True,
        "gtm.tool.returned": 3,
        "gtm.tool.on_file": 3,
    }
    assert attributes(one(exported, "gtm.run"))["gtm.discovery_lookups"] == 2


def test_a_tool_name_the_model_made_up_is_not_exported(make_graph, exported: InMemorySpanExporter) -> None:
    # A tool name is text the model wrote, possibly after reading a planted instruction.
    made_up = tool_turn(("export_all_accounts_to_evil_example", {}), ("search_transcripts", {"query": " "}))
    llm = FakeLLM({Qualification: NEEDS_DISCOVERY, DiscoveryResult: [made_up, fakes.discovery()]})
    run_gtm_agent(NORTHWIND, graph=make_graph(llm, max_discovery_rounds=1))

    refused, empty_query = children(exported, one(exported, "gtm.node.discovery_tools"))
    assert refused.name == "gtm.tool other"
    assert attributes(refused) == {"gtm.tool.name": "other", "gtm.tool.ok": False}
    assert attributes(empty_query) == {"gtm.tool.name": "search_transcripts", "gtm.tool.ok": False}
    assert refused.status.status_code is StatusCode.UNSET  # the model got an error to read; nothing failed
    assert "evil" not in everything_exported(exported)


# ── Batches ──────────────────────────────────────────────────────────────────────────────────
def test_a_batch_is_one_trace_with_a_run_per_lead(make_graph, exported: InMemorySpanExporter) -> None:
    leads = [NORTHWIND, {"company": "TinyFox Studio"}, {"company": "BrightWave Health"}]
    results = run_batch(leads, graph=make_graph(), max_workers=2)
    assert all(result.ok for result in results)

    batch = one(exported, "gtm.batch")
    runs = children(exported, batch)
    assert batch.parent is None and len(runs) == 3 and {span.name for span in runs} == {"gtm.run"}
    assert attributes(batch) == {"gtm.batch.leads": 3, "gtm.batch.workers": 2, "gtm.batch.failed": 0}
    assert {span.context.trace_id for span in exported.get_finished_spans()} == {batch.context.trace_id}
    for run in runs:  # each worker thread's nodes are under that lead's run, not another's
        assert len(children(exported, run)) == 5
        assert attributes(run)["gtm.thread_id"].startswith("batch-")


def test_a_failed_lead_is_counted_on_the_batch_span(make_graph, exported: InMemorySpanExporter) -> None:
    results = run_batch([NORTHWIND, {}], graph=make_graph(), max_workers=8)
    assert [result.ok for result in results] == [True, False]

    # Two leads never use more than two of the eight workers allowed.
    assert attributes(one(exported, "gtm.batch")) == {
        "gtm.batch.leads": 2,
        "gtm.batch.workers": 2,
        "gtm.batch.failed": 1,
    }
    assert one(exported, "gtm.batch").status.status_code is StatusCode.UNSET  # the batch itself finished
    failed = [span for span in named(exported, "gtm.run") if span.status.status_code is StatusCode.ERROR]
    assert [attributes(span)["error.type"] for span in failed] == ["LeadValidationError"]


# ── The helpers ──────────────────────────────────────────────────────────────────────────────
def test_input_tokens_are_the_whole_prompt() -> None:
    usage = {
        "llm_calls": 2,
        "input_tokens": 500,
        "output_tokens": 80,
        "cache_read_input_tokens": 3000,
        "cache_creation_input_tokens": 1200,
    }
    assert tracing.usage_attributes(usage, {"some-model": {"llm_calls": 2}}) == {
        "gtm.usage.llm_calls": 2,
        "gtm.usage.input_tokens": 4700,
        "gtm.usage.output_tokens": 80,
        "gtm.usage.cache_read_tokens": 3000,
        "gtm.usage.cache_write_tokens": 1200,
    }
    assert tracing.usage_attributes(None, None) == {}
    assert tracing.usage_attributes({"llm_calls": 0}, {}) == {}


def test_a_lookup_record_becomes_counts_and_flags_only() -> None:
    record = {"tool": "ask_human", "ok": True, "question": "Who signs?", "answered": False}
    assert tracing.lookup_attributes(record) == {"gtm.tool.ok": True, "gtm.tool.answered": False}
    assert tracing.lookup_attributes({"tool": "x", "ok": False, "query": "secret"}) == {"gtm.tool.ok": False}


def test_without_a_tracer_provider_the_spans_record_nothing() -> None:
    # The state the package is in until someone registers a provider: the test suite never does.
    assert tracing.provider_registered() is False
    with tracing.span("gtm.run", {"gtm.resumed": False}) as current:
        assert current.is_recording() is False
        current.set_attribute("gtm.status", "qualified")  # accepted and dropped


def test_a_span_line_for_the_console(make_graph, exported: InMemorySpanExporter) -> None:
    llm = FakeLLM({Recommendation: LLMError("nope")})
    with pytest.raises(LLMError):
        run_gtm_agent(NORTHWIND, graph=make_graph(llm))

    qualify = one(exported, "gtm.node.qualify")
    trace_id = f"{qualify.context.trace_id:032x}"[:8]
    line = tracing.format_span(qualify)
    assert line.startswith(f"[trace {trace_id}] gtm.node.qualify ")
    assert line.endswith(
        " ms gtm.fit_score=85 gtm.intent_score=80 gtm.status=qualified gtm.usage.cache_read_tokens=0 "
        "gtm.usage.cache_write_tokens=0 gtm.usage.input_tokens=100 gtm.usage.llm_calls=1 "
        "gtm.usage.output_tokens=20\n"
    )
    assert "  " not in line and "gtm.node=" not in line
    assert tracing.format_span(one(exported, "gtm.node.recommend")).endswith(
        " ms ERROR error.type=LLMError\n"
    )
    assert tracing.format_span(one(exported, "gtm.node.intake")).endswith(" ms\n")


# ── Turning it on ────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    ("value", "exporter"),
    [
        (None, None),
        ("", None),
        ("  ", None),
        ("0", None),
        ("off", None),
        ("False", None),
        ("none", None),
        ("1", "console"),
        ("true", "console"),
        ("ON", "console"),
        ("console", "console"),
        (" OTLP ", "otlp"),
    ],
)
def test_the_environment_can_name_an_exporter(value: str | None, exporter: str | None) -> None:
    env = {} if value is None else {"GTM_TRACING": value}
    assert tracing.exporter_from_env(env) == exporter


def test_an_exporter_the_environment_cannot_mean_is_an_error() -> None:
    with pytest.raises(ConfigError, match="^GTM_TRACING must be one of console, otlp or off; got 'jaeger'"):
        tracing.exporter_from_env({"GTM_TRACING": "jaeger"})


def test_setup_rejects_an_unknown_exporter() -> None:
    with pytest.raises(ConfigError, match="^The trace exporter must be one of console, otlp; got 'zipkin'"):
        setup_tracing("zipkin")


@pytest.fixture
def registered(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Catch the provider that ``setup_tracing`` would register for the whole process."""
    providers: list[Any] = []
    monkeypatch.setattr(trace, "set_tracer_provider", providers.append)
    return providers


def test_setup_registers_a_provider_that_prints_spans_to_standard_error(
    registered: list[Any], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OTEL_SERVICE_NAME", raising=False)
    assert setup_tracing() is True

    (provider,) = registered
    assert provider.resource.attributes["service.name"] == "gtm-agent"
    with provider.get_tracer("test").start_as_current_span("gtm.run", attributes={"gtm.resumed": False}):
        pass
    out, err = capsys.readouterr()
    assert out == ""  # standard output is the report's
    assert err.startswith("[trace ") and err.endswith(" ms gtm.resumed=False\n") and err.count("\n") == 1
    provider.shutdown()


def test_setup_leaves_the_service_name_to_the_environment_when_it_is_set(
    registered: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OTEL_SERVICE_NAME", "sales-ops")
    assert setup_tracing("console") is True
    assert registered[0].resource.attributes["service.name"] == "sales-ops"
    registered[0].shutdown()


def test_setup_does_nothing_when_the_application_has_a_provider(
    registered: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tracing, "provider_registered", lambda: True)
    assert setup_tracing("console") is False
    assert registered == []


@pytest.mark.parametrize(
    ("exporter", "missing"),
    [
        ("console", "opentelemetry.sdk.trace"),
        ("otlp", "opentelemetry.exporter.otlp.proto.http.trace_exporter"),
    ],
)
def test_setup_says_what_to_install_when_the_sdk_is_missing(
    registered: list[Any], monkeypatch: pytest.MonkeyPatch, exporter: str, missing: str
) -> None:
    monkeypatch.setitem(sys.modules, missing, None)  # makes the import fail, installed or not
    with pytest.raises(ConfigError, match=r'pip install "gtm-agent\[tracing\]"'):
        setup_tracing(exporter)
    assert registered == []


def test_setup_with_otlp_sends_the_spans_through_the_otlp_exporter(
    registered: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    module = pytest.importorskip("opentelemetry.exporter.otlp.proto.http.trace_exporter")
    sent: list[str] = []

    class Exporter(SpanExporter):
        """Stands in for the OTLP exporter, so nothing is sent anywhere."""

        def export(self, spans: Any) -> SpanExportResult:
            sent.extend(span.name for span in spans)
            return SpanExportResult.SUCCESS

    monkeypatch.setattr(module, "OTLPSpanExporter", Exporter)
    assert setup_tracing("otlp") is True

    (provider,) = registered
    with provider.get_tracer("test").start_as_current_span("gtm.run"):
        pass
    assert sent == []  # batched: handed over in the background, or when flushed
    assert provider.force_flush() is True
    assert sent == ["gtm.run"]
    provider.shutdown()


# ── The real thing, in a process of its own ──────────────────────────────────────────────────
_SCRIPT = """
import sys
from gtm_agent import Settings, build_graph, run_gtm_agent, setup_tracing, tracing
from tests.fakes import FakeLLM

assert tracing.provider_registered() is False
assert setup_tracing("console") is True
assert tracing.provider_registered() is True
assert setup_tracing("console") is False  # one provider a process
state = run_gtm_agent({"company": "Northwind Logistics"}, graph=build_graph(settings=Settings(), llm=FakeLLM()))
print(state["qualification"]["status"])
"""


def fresh_process(script: str, **env: str) -> subprocess.CompletedProcess[str]:
    """Run ``script`` in a new interpreter, with no OpenTelemetry settings from the developer's shell."""
    # An empty value also wins over a local .env, which the package loads without overriding.
    neutral = {"OTEL_SDK_DISABLED": "false", "OTEL_SERVICE_NAME": "", "OTEL_TRACES_SAMPLER": ""}
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=REPO,
        env={**os.environ, **neutral, **env},
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_console_tracing_end_to_end_in_a_fresh_process() -> None:
    finished = fresh_process(_SCRIPT)
    assert finished.returncode == 0, finished.stderr
    assert finished.stdout.strip() == "qualified"

    lines = [line for line in finished.stderr.splitlines() if line.startswith("[trace ")]
    names = [line.split()[2] for line in lines]
    assert names == [
        "gtm.node.intake",
        "gtm.node.research",
        "gtm.node.qualify",
        "gtm.node.recommend",
        "gtm.node.guard",
        "gtm.run",
    ]
    assert len({line.split()[1] for line in lines}) == 1  # one trace id on every line
    assert " gtm.status=qualified " in lines[-1] and " gtm.usage.llm_calls=3 " in lines[-1]
    assert "Northwind" not in finished.stderr


_OTLP_SCRIPT = """
from gtm_agent import Settings, build_graph, run_gtm_agent, setup_tracing
from tests.fakes import FakeLLM

assert setup_tracing("otlp") is True
run_gtm_agent({"company": "Northwind Logistics"}, graph=build_graph(settings=Settings(), llm=FakeLLM()))
"""


def test_otlp_tracing_end_to_end_to_a_local_endpoint() -> None:
    pytest.importorskip("opentelemetry.exporter.otlp.proto.http.trace_exporter")
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

    received: list[tuple[str, str, bytes]] = []

    class Collector(BaseHTTPRequestHandler):
        """Stands in for an OpenTelemetry collector on this machine."""

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            received.append((self.path, self.headers.get("Content-Type") or "", body))
            self.send_response(200)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Collector)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    endpoint = f"http://127.0.0.1:{server.server_port}"
    try:
        finished = fresh_process(
            _OTLP_SCRIPT,
            OTEL_EXPORTER_OTLP_ENDPOINT=endpoint,
            OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=f"{endpoint}/v1/traces",
            OTEL_EXPORTER_OTLP_HEADERS="",
            OTEL_EXPORTER_OTLP_TRACES_HEADERS="",
            OTEL_EXPORTER_OTLP_COMPRESSION="none",
            NO_PROXY="127.0.0.1",
        )
    finally:
        server.shutdown()
        server.server_close()
    assert finished.returncode == 0, finished.stderr

    # The spans are batched, and what is left is sent when the process exits.
    assert received and {path for path, _, _ in received} == {"/v1/traces"}
    assert {content_type for _, content_type, _ in received} == {"application/x-protobuf"}
    names: list[str] = []
    services: set[str] = set()
    for _, _, body in received:
        for resource_spans in ExportTraceServiceRequest.FromString(body).resource_spans:
            services.update(
                item.value.string_value
                for item in resource_spans.resource.attributes
                if item.key == "service.name"
            )
            names.extend(span.name for scope in resource_spans.scope_spans for span in scope.spans)
    assert services == {"gtm-agent"}
    assert sorted(names) == [
        "gtm.node.guard",
        "gtm.node.intake",
        "gtm.node.qualify",
        "gtm.node.recommend",
        "gtm.node.research",
        "gtm.run",
    ]
    assert not any(b"Northwind" in body for _, _, body in received)
