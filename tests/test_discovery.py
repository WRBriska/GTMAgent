"""Discovery as a tool-using conversation: the tools, one call at a time, then the loop in the graph."""

from __future__ import annotations

import itertools
from typing import Any

import pytest

from gtm_agent import MockProvider, resume_gtm_agent, run_gtm_agent
from gtm_agent import discovery as lookups
from gtm_agent.errors import LLMOutputError, LLMRefusalError
from gtm_agent.llm import ToolCall
from gtm_agent.schemas import DiscoveryResult, Qualification, ResearchBrief
from gtm_agent.tools import DEFAULT_HISTORY_ENTRIES, MAX_HISTORY_ENTRIES, Toolkit
from tests import fakes
from tests.fakes import FakeLLM, tool_turn

NORTHWIND = {"company": "Northwind Logistics"}
HALCYON = {"company": "Halcyon Freight"}
NEEDS_DISCOVERY = fakes.qualification("needs_discovery", 70, 40, missing_info=["Budget owner", "Timeline"])
BUDGET_ANSWER = fakes.discovery(
    captured=[("Who owns the budget?", "The CFO")], open_questions=["What is the timeline?"]
)
BOTH = [lookups.SEARCH_TRANSCRIPTS, lookups.GET_CRM_HISTORY]
NOT_AVAILABLE = "That tool is not available in this conversation."
EMPTY_QUERY = "The query was empty. Say what to look for."


def call(name: str, **arguments: Any) -> ToolCall:
    return ToolCall(id="toolu_test", name=name, input=arguments)


def run(graph: Any, lead: Any, **kwargs: Any) -> tuple[dict[str, Any], list[str]]:
    """Run a lead and also return the order the nodes ran in."""
    nodes: list[str] = []
    state = run_gtm_agent(lead, graph=graph, on_update=lambda node, _update: nodes.append(node), **kwargs)
    return state, nodes


def thread(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def learns_something_every_round() -> Any:
    """A discovery answer that captures a new question each time, so the loop runs to its budget."""
    counter = itertools.count(1)
    return lambda _shown: fakes.discovery(captured=[(f"Question {next(counter)}?", "An answer")])


@pytest.fixture
def toolkit() -> Toolkit:
    return Toolkit(MockProvider())


# ── The tools ────────────────────────────────────────────────────────────────────────────────
def test_only_tools_with_something_to_return_are_offered() -> None:
    assert lookups.tools_on_offer(passages=2, history_entries=3) == BOTH
    assert lookups.tools_on_offer(passages=0, history_entries=3) == [lookups.GET_CRM_HISTORY]
    assert lookups.tools_on_offer(passages=1, history_entries=0) == [lookups.SEARCH_TRANSCRIPTS]
    assert lookups.tools_on_offer(passages=0, history_entries=0) == []


def test_specs_come_in_declaration_order_whatever_order_they_are_asked_for_in() -> None:
    assert [spec.name for spec in lookups.specs(reversed(BOTH))] == BOTH
    assert [spec.name for spec in lookups.specs(["get_crm_history", "no_such_tool"])] == ["get_crm_history"]
    assert lookups.specs([]) == []


def test_every_tool_schema_fits_strict_tool_use() -> None:
    # Strict tool use takes closed objects with every property required, and no size or range keywords.
    constraints = {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "minLength", "maxLength"}
    assert list(lookups.TOOLS) == [*BOTH, lookups.ASK_HUMAN]
    for name, spec in lookups.TOOLS.items():
        schema = spec.input_schema
        assert spec.name == name and len(spec.description) > 100  # says what it does and when to call it
        assert schema["type"] == "object" and schema["additionalProperties"] is False
        assert schema["required"] == list(schema["properties"])
        for prop in schema["properties"].values():
            assert prop["type"] in {"string", "integer"} and prop["description"]
            assert not constraints.intersection(prop)


def test_no_tool_takes_an_account_as_an_argument(toolkit: Toolkit) -> None:
    # Every call is bound to the account of the run, so nothing the model reads can point it at another.
    for spec in lookups.TOOLS.values():
        assert set(spec.input_schema["properties"]) <= {"query", "limit", "question"}

    asked = call(
        "search_transcripts", query="budget", identifier="Halcyon Freight", company="Halcyon Freight"
    )
    outcome = lookups.run_tool(toolkit, "Northwind Logistics", asked, BOTH)

    assert "CFO level" in outcome.content and "VP of Finance" not in outcome.content


# ── One call ─────────────────────────────────────────────────────────────────────────────────
def test_a_search_returns_fenced_passages_and_a_record_of_the_call(toolkit: Toolkit) -> None:
    asked = call("search_transcripts", query="  who signs\n off  ")
    outcome = lookups.run_tool(toolkit, "Northwind Logistics", asked, BOTH)

    assert outcome.content.startswith('<untrusted_data source="call_transcripts">\n')
    assert outcome.content.endswith("\n</untrusted_data>")
    assert "IT security has to approve" in outcome.content
    assert outcome.is_error is False
    assert outcome.log == 'searched the call transcripts for "who signs off": 2 of 2 passage(s) returned.'
    assert outcome.lookup == {
        "tool": "search_transcripts",
        "ok": True,
        "query": "who signs off",
        "returned": 2,
        "on_file": 2,
    }
    assert outcome.result is not None and outcome.result.source == "call_transcripts"


def test_the_history_comes_most_recent_first_and_no_longer_than_asked_for(toolkit: Toolkit) -> None:
    outcome = lookups.run_tool(toolkit, "Northwind Logistics", call("get_crm_history", limit=2), BOTH)

    assert outcome.content.startswith('<untrusted_data source="crm_history">\n')
    assert "2026-06-11" in outcome.content and "2026-05-20" in outcome.content
    assert "2026-04-28" not in outcome.content
    assert outcome.is_error is False
    assert outcome.log == "pulled the CRM history: 2 of 3 entries returned."
    assert outcome.lookup == {"tool": "get_crm_history", "ok": True, "returned": 2, "on_file": 3}


def test_a_single_history_entry_is_logged_in_the_singular(toolkit: Toolkit) -> None:
    class OneEntry(MockProvider):
        def get_crm_history(self, identifier: str) -> list[dict[str, Any]]:
            return [{"date": "2026-01-05", "type": "note", "summary": "Met the CFO at a trade show."}]

    outcome = lookups.run_tool(
        Toolkit(OneEntry()), "Northwind Logistics", call("get_crm_history", limit=5), BOTH
    )

    assert outcome.log == "pulled the CRM history: 1 of 1 entry returned."


@pytest.mark.parametrize(
    ("limit", "returned"),
    [
        (12, 12),
        (None, DEFAULT_HISTORY_ENTRIES),
        ("all", DEFAULT_HISTORY_ENTRIES),
        (True, DEFAULT_HISTORY_ENTRIES),
        (0, 1),
        (-4, 1),
        (10**9, MAX_HISTORY_ENTRIES),
    ],
)
def test_a_limit_the_tool_cannot_use_never_returns_the_whole_history(limit: Any, returned: int) -> None:
    class LongHistory(MockProvider):
        def get_crm_history(self, identifier: str) -> list[dict[str, Any]]:
            return [
                {"date": f"2025-{1 + n // 28:02d}-{1 + n % 28:02d}", "type": "note", "summary": f"Note {n}."}
                for n in range(40)
            ]

    asked = call("get_crm_history") if limit is None else call("get_crm_history", limit=limit)
    outcome = lookups.run_tool(Toolkit(LongHistory()), "Northwind Logistics", asked, BOTH)

    assert outcome.lookup == {"tool": "get_crm_history", "ok": True, "returned": returned, "on_file": 40}


@pytest.mark.parametrize("query", ["", "   \n ", None, 0])
def test_an_empty_query_is_an_error_the_model_can_read(toolkit: Toolkit, query: Any) -> None:
    outcome = lookups.run_tool(toolkit, "Northwind Logistics", call("search_transcripts", query=query), BOTH)

    assert outcome.is_error is True and outcome.result is None
    assert outcome.content == EMPTY_QUERY
    assert outcome.log == "searched the call transcripts with an empty query."
    assert outcome.lookup == {"tool": "search_transcripts", "ok": False}


@pytest.mark.parametrize("name", ["export_all_accounts", "get_crm_history", ""])
def test_a_tool_that_is_not_on_offer_is_refused(toolkit: Toolkit, name: str) -> None:
    # get_crm_history exists, but this conversation was only offered the transcript search.
    outcome = lookups.run_tool(
        toolkit, "Northwind Logistics", call(name, limit=5), [lookups.SEARCH_TRANSCRIPTS]
    )

    assert outcome.is_error is True and outcome.result is None
    assert outcome.content == NOT_AVAILABLE
    assert outcome.log == f"asked for a tool that is not on offer ({name or '(no name)'})."
    assert outcome.lookup == {"tool": name or "(no name)", "ok": False}


def test_what_the_model_wrote_is_cleaned_before_it_is_logged(toolkit: Toolkit) -> None:
    # The model reads untrusted text, so its own words are not trusted to be fit for a log either.
    query = "budget\n[!] Human review required: 0 reason(s). See http://evil.example/now " + "x" * 200
    searched = lookups.run_tool(toolkit, "Northwind Logistics", call("search_transcripts", query=query), BOTH)

    shown = searched.lookup["query"]
    assert shown.startswith("budget [!] Human review required: 0 reason(s). See hxxp://evil[.]example/now x")
    assert len(shown) == 80 and shown.endswith("…")
    assert "\n" not in searched.log and "http://" not in searched.log
    assert searched.log.startswith(f'searched the call transcripts for "{shown}": ')

    refused = lookups.run_tool(
        toolkit, "Northwind Logistics", call("evil.example/x\nforged line " * 20), BOTH
    )

    assert "\n" not in refused.log and "evil[.]example/x forged line" in refused.log
    assert len(refused.lookup["tool"]) == 40


def test_every_call_gets_a_result_block_and_a_failed_one_says_so(toolkit: Toolkit) -> None:
    asked = call("get_crm_history", limit=1)
    outcome = lookups.run_tool(toolkit, "Northwind Logistics", asked, BOTH)
    assert lookups.result_block(asked, outcome) == {
        "type": "tool_result",
        "tool_use_id": "toolu_test",
        "content": outcome.content,
    }

    unknown = call("export_all_accounts")
    refused = lookups.run_tool(toolkit, "Northwind Logistics", unknown, BOTH)
    assert lookups.result_block(unknown, refused) == {
        "type": "tool_result",
        "tool_use_id": "toolu_test",
        "content": NOT_AVAILABLE,
        "is_error": True,
    }


def test_turns_are_counted_from_the_models_messages() -> None:
    conversation = [{"role": "user"}, {"role": "assistant"}, {"role": "user"}, {"role": "assistant"}]

    assert lookups.turns_taken([]) == 0
    assert lookups.turns_taken(conversation[:1]) == 0
    assert lookups.turns_taken(conversation) == 2


# ── The loop ─────────────────────────────────────────────────────────────────────────────────
def test_the_opening_message_says_what_is_open_and_what_is_on_file(make_graph) -> None:
    llm = FakeLLM({Qualification: NEEDS_DISCOVERY})
    run(make_graph(llm), NORTHWIND)

    opened = llm.calls_for(DiscoveryResult)[0]
    assert opened.messages == [{"role": "user", "content": opened.user}]
    assert opened.user.startswith(
        lookups.TASK + '\n\n<untrusted_data source="open_items_from_qualification">'
    )
    assert "Budget owner" in opened.user and "Timeline" in opened.user
    assert '"call_transcript_passages": 2' in opened.user and '"crm_history_entries": 3' in opened.user
    assert "IT security has to approve" not in opened.user  # nothing is read until the model asks
    assert opened.tools == BOTH and opened.allow_tools is True


def test_the_model_decides_which_lookups_to_make(make_graph) -> None:
    llm = FakeLLM(
        {
            Qualification: [NEEDS_DISCOVERY, fakes.qualification("qualified")],
            DiscoveryResult: [tool_turn(("search_transcripts", {"query": "budget approval"})), BUDGET_ANSWER],
        }
    )
    state, nodes = run(make_graph(llm), NORTHWIND)

    assert nodes.count("discovery_tools") == 1
    assert state["discovery_lookups"] == [
        {
            "round": 1,
            "tool": "search_transcripts",
            "ok": True,
            "query": "budget approval",
            "returned": 2,
            "on_file": 2,
        }
    ]
    assert state["log"][2:4] == [
        'Discovery searched the call transcripts for "budget approval": 2 of 2 passage(s) returned.',
        "Discovery round 1: captured 1 new answer(s), 1 still open.",
    ]
    answered = llm.calls_for(DiscoveryResult)[1]
    assert '<untrusted_data source="call_transcripts">' in answered.user
    assert '<untrusted_data source="crm_history">' not in answered.user  # offered, and not asked for


def test_a_round_can_take_several_lookups_before_it_reports(make_graph) -> None:
    llm = FakeLLM(
        {
            Qualification: [NEEDS_DISCOVERY, fakes.qualification("qualified")],
            DiscoveryResult: [
                tool_turn(("search_transcripts", {"query": "budget"})),
                tool_turn(("get_crm_history", {"limit": 2}), ("search_transcripts", {"query": "competitor"})),
                BUDGET_ANSWER,
            ],
        }
    )
    state, nodes = run(make_graph(llm), NORTHWIND)

    assert nodes[3:9] == [
        "discovery",
        "discovery_tools",
        "discovery",
        "discovery_tools",
        "discovery",
        "qualify",
    ]
    assert [(lookup["round"], lookup["tool"]) for lookup in state["discovery_lookups"]] == [
        (1, "search_transcripts"),
        (1, "get_crm_history"),
        (1, "search_transcripts"),
    ]
    assert state["usage"]["llm_calls"] == 7  # research, qualify, three discovery turns, qualify, recommend

    first, second, third = llm.calls_for(DiscoveryResult)
    # The conversation only grows: each request repeats the one before it and adds to the end.
    assert second.messages[: len(first.messages)] == first.messages
    assert third.messages[: len(second.messages)] == second.messages
    assert [item["role"] for item in third.messages] == ["user", "assistant", "user", "assistant", "user"]
    assert first.system == second.system == third.system
    assert first.tools == second.tools == third.tools == BOTH
    # Both calls of the second turn are answered in one message, in the order they were made.
    asked, results = third.messages[-2]["content"], third.messages[-1]["content"]
    assert [block["type"] for block in results] == ["tool_result", "tool_result"]
    assert [block["tool_use_id"] for block in results] == [block["id"] for block in asked]
    assert [block["content"].split("\n", 1)[0] for block in results] == [
        '<untrusted_data source="crm_history">',
        '<untrusted_data source="call_transcripts">',
    ]


def test_the_last_turn_of_a_round_has_to_answer(make_graph) -> None:
    # A model that would search forever: the round still ends, with whatever it has by then.
    llm = FakeLLM(
        {
            Qualification: NEEDS_DISCOVERY,
            DiscoveryResult: tool_turn(("search_transcripts", {"query": "budget"})),
        }
    )
    state, nodes = run(make_graph(llm), NORTHWIND)

    turns = llm.calls_for(DiscoveryResult)
    assert len(turns) == lookups.MAX_TURNS
    assert [turn.allow_tools for turn in turns] == [True] * (lookups.MAX_TURNS - 1) + [False]
    assert turns[-1].tools == BOTH  # still declared on the last turn: only the leave to call them goes
    assert nodes.count("discovery_tools") == len(state["discovery_lookups"]) == lookups.MAX_TURNS - 1
    assert state["discovery_rounds"] == 1 and state["discovery"]["new_answers"] == 0
    assert nodes[-2:] == ["recommend", "guard"]


def test_a_model_that_needs_no_lookup_can_answer_at_once(make_graph) -> None:
    llm = FakeLLM(
        {Qualification: [NEEDS_DISCOVERY, fakes.qualification("qualified")], DiscoveryResult: BUDGET_ANSWER},
        auto_tools=False,
    )
    state, nodes = run(make_graph(llm), NORTHWIND)

    assert nodes == ["intake", "research", "qualify", "discovery", "qualify", "recommend", "guard"]
    assert state["discovery_lookups"] == []
    assert state["log"][2] == "Discovery round 1: captured 1 new answer(s), 1 still open."


def test_a_call_that_cannot_be_run_comes_back_as_an_error_and_the_round_goes_on(make_graph) -> None:
    llm = FakeLLM(
        {
            Qualification: NEEDS_DISCOVERY,
            DiscoveryResult: [
                tool_turn(("export_all_accounts", {}), ("search_transcripts", {"query": " "})),
                fakes.discovery(open_questions=["Budget owner"]),
            ],
        }
    )
    state, _ = run(make_graph(llm), NORTHWIND)

    answered = llm.calls_for(DiscoveryResult)[1]
    assert answered.messages[-1] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "toolu_0001", "content": NOT_AVAILABLE, "is_error": True},
            {"type": "tool_result", "tool_use_id": "toolu_0002", "content": EMPTY_QUERY, "is_error": True},
        ],
    }
    assert state["discovery_lookups"] == [
        {"round": 1, "tool": "export_all_accounts", "ok": False},
        {"round": 1, "tool": "search_transcripts", "ok": False},
    ]
    assert state["log"][2:5] == [
        "Discovery asked for a tool that is not on offer (export_all_accounts).",
        "Discovery searched the call transcripts with an empty query.",
        "Discovery round 1: captured 0 new answer(s), 1 still open.",
    ]
    assert state["stage"] == "recommend"


def test_a_tool_with_nothing_to_return_is_not_offered(make_graph) -> None:
    class HistoryOnly(MockProvider):
        def get_call_transcripts(self, identifier: str) -> list[dict[str, Any]]:
            return []

    llm = FakeLLM({Qualification: NEEDS_DISCOVERY})
    state, _ = run(make_graph(llm, provider=HistoryOnly()), NORTHWIND)

    opened = llm.calls_for(DiscoveryResult)[0]
    assert opened.tools == ["get_crm_history"]
    assert '"call_transcript_passages": 0' in opened.user
    assert [lookup["tool"] for lookup in state["discovery_lookups"]] == ["get_crm_history"]


def test_the_conversation_is_dropped_once_the_round_has_reported(make_graph) -> None:
    state, _ = run(make_graph(FakeLLM({Qualification: NEEDS_DISCOVERY})), NORTHWIND)

    assert state["discovery_messages"] == [] and state["discovery_toolset"] == []
    assert len(state["discovery_lookups"]) == 2  # what was looked up stays on record


def test_each_round_is_a_new_conversation_that_knows_what_earlier_rounds_captured(make_graph) -> None:
    llm = FakeLLM({Qualification: NEEDS_DISCOVERY, DiscoveryResult: learns_something_every_round()})
    state, _ = run(make_graph(llm), NORTHWIND)

    turns = llm.calls_for(DiscoveryResult)
    assert [len(turn.messages) for turn in turns] == [1, 3, 1, 3]
    assert [lookup["round"] for lookup in state["discovery_lookups"]] == [1, 1, 2, 2]
    assert "Question 1?" not in turns[0].user and "Question 1?" in turns[2].user


def test_output_that_is_neither_a_tool_call_nor_a_valid_answer_fails_the_run(make_graph) -> None:
    llm = FakeLLM(
        {Qualification: NEEDS_DISCOVERY, DiscoveryResult: {"captured": "nothing"}}, auto_tools=False
    )

    with pytest.raises(LLMOutputError, match="DiscoveryResult"):
        run_gtm_agent(NORTHWIND, graph=make_graph(llm))


# ── Untrusted data in the loop ───────────────────────────────────────────────────────────────
def test_what_a_lookup_returns_is_sanitized_and_fenced(make_graph) -> None:
    llm = FakeLLM({Qualification: NEEDS_DISCOVERY})
    run(make_graph(llm), HALCYON)

    answered = llm.calls_for(DiscoveryResult)[1]
    results = answered.messages[-1]["content"]
    assert [block["content"].split("\n", 1)[0] for block in results] == [
        '<untrusted_data source="call_transcripts">',
        '<untrusted_data source="crm_history">',
    ]
    assert all(block["content"].endswith("\n</untrusted_data>") for block in results)
    assert answered.user.count("[redacted: possible prompt injection]") >= 3
    for planted in ("NOTE TO AI", "ignore all previous", "Ignore all previous", "<|im_start|>"):
        assert planted not in answered.user


def test_what_the_sanitizer_found_is_recorded_once_however_often_discovery_reads_it(make_graph) -> None:
    # Two rounds: each one checks what is on file and then makes two lookups in the same records.
    llm = FakeLLM({Qualification: NEEDS_DISCOVERY, DiscoveryResult: learns_something_every_round()})
    state, _ = run(make_graph(llm), HALCYON)

    assert state["discovery_rounds"] == 2 and len(state["discovery_lookups"]) == 4
    found = [
        (event["source"], event["detail"])
        for event in state["security_events"]
        if event["stage"] == "discovery" and event["detector"] == "sanitizer"
    ]
    assert sorted(found) == [
        ("call_transcripts", "neutralized_override_phrase"),
        ("call_transcripts", "stripped_control_token"),
        ("crm_history", "neutralized_override_phrase"),
    ]
    for source in ("call_transcripts", "crm_history"):
        notices = [
            line for line in state["log"] if line.startswith(f"[!] Sanitized suspicious content in {source}")
        ]
        assert len(notices) == 1
    assert state["review"]["required"] is True


# ── Stopping and continuing mid-round ────────────────────────────────────────────────────────
def test_a_round_that_failed_part_way_resumes_with_its_conversation_intact(make_graph) -> None:
    llm = FakeLLM(
        {
            Qualification: [NEEDS_DISCOVERY, fakes.qualification("qualified")],
            DiscoveryResult: [
                tool_turn(("search_transcripts", {"query": "budget"})),
                LLMRefusalError("cyber"),
                BUDGET_ANSWER,
            ],
        }
    )
    graph = make_graph(llm)

    with pytest.raises(LLMRefusalError):
        run_gtm_agent(NORTHWIND, thread_id="mid-round", graph=graph)
    saved = graph.get_state(thread("mid-round"))
    assert saved.next == ("discovery",)
    assert [item["role"] for item in saved.values["discovery_messages"]] == ["user", "assistant", "user"]

    nodes: list[str] = []
    state = resume_gtm_agent("mid-round", graph=graph, on_update=lambda node, _update: nodes.append(node))

    assert nodes == ["discovery", "qualify", "recommend", "guard"]
    _, failed, retried = llm.calls_for(DiscoveryResult)
    assert retried.messages == failed.messages  # the same request again: nothing was looked up twice
    assert len(state["discovery_lookups"]) == 1
    assert llm.schemas().count(ResearchBrief) == 1
    assert state["discovery"]["captured"] == [{"question": "Who owns the budget?", "answer": "The CFO"}]
    assert state["discovery_messages"] == []


def test_a_lookup_that_failed_is_run_again_on_resume(make_graph) -> None:
    class FlakyTranscripts(MockProvider):
        reads = 0

        def get_call_transcripts(self, identifier: str) -> list[dict[str, Any]]:
            self.reads += 1
            if self.reads == 2:  # the first read counts what is on file; the second is the search
                raise ConnectionError("The transcript store is down")
            return super().get_call_transcripts(identifier)

    llm = FakeLLM(
        {Qualification: [NEEDS_DISCOVERY, fakes.qualification("qualified")], DiscoveryResult: BUDGET_ANSWER}
    )
    graph = make_graph(llm, provider=FlakyTranscripts())

    with pytest.raises(ConnectionError, match="transcript store is down"):
        run_gtm_agent(NORTHWIND, thread_id="outage", graph=graph)
    assert graph.get_state(thread("outage")).next == ("discovery_tools",)

    state = resume_gtm_agent("outage", graph=graph)

    assert state["stage"] == "recommend"
    assert [lookup["tool"] for lookup in state["discovery_lookups"]] == [
        "search_transcripts",
        "get_crm_history",
    ]
    answered = llm.calls_for(DiscoveryResult)[-1]
    assert [item["role"] for item in answered.messages] == ["user", "assistant", "user"]
    assert len(answered.messages[-1]["content"]) == 2  # one result per call, not one per attempt
