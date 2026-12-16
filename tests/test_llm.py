"""``ClaudeLLM``: request shapes, stop reasons, output validation and usage accounting."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import anthropic
import pytest
from anthropic.types import ThinkingBlock, ToolUseBlock

from gtm_agent import ClaudeLLM, Settings, config
from gtm_agent.errors import ConfigError, LLMError, LLMOutputError, LLMRefusalError, LLMTruncatedError
from gtm_agent.llm import (
    REFUSAL_FALLBACK_BETA,
    ToolCall,
    ToolSpec,
    _loads,
    json_schema_for,
    stage_clients,
    validate_output,
)
from gtm_agent.schemas import DiscoveryResult, Qualification
from tests import fakes
from tests.fakes import FakeClient, bad_request, message, tool_message, tool_use

VERDICT = fakes.qualification(status="qualified", fit=88, intent=90)
EXPECTED = {**VERDICT, "fit_score": 88, "intent_score": 90}


def ask(llm: ClaudeLLM):
    return llm.extract("SYSTEM PROMPT", "USER PROMPT", Qualification)


def system_text(request: dict) -> str:
    """The system prompt of a request, whether it was sent as text or as one cached block."""
    system = request["system"]
    if isinstance(system, str):
        return system
    (block,) = system
    return block["text"]


# ── Request shapes ───────────────────────────────────────────────────────────────────────────
def test_default_model_uses_structured_outputs_with_the_refusal_fallback() -> None:
    client = FakeClient(beta=[message(VERDICT)])
    result = ask(ClaudeLLM(Settings(), client=client))

    assert result.output == EXPECTED
    assert client.messages.calls == []
    (request,) = client.beta.messages.calls
    assert request["model"] == "claude-opus-5-5"
    assert request["max_tokens"] == 16_000
    assert system_text(request) == "SYSTEM PROMPT"
    assert request["messages"] == [{"role": "user", "content": "USER PROMPT"}]
    assert request["betas"] == [REFUSAL_FALLBACK_BETA]
    assert request["fallbacks"] == "default"
    assert request["output_config"] == {
        "format": {"type": "json_schema", "schema": json_schema_for(Qualification)}
    }


def test_no_sampling_or_thinking_parameters_are_sent() -> None:
    # Current models reject sampling parameters and explicit thinking budgets.
    client = FakeClient(beta=[message(VERDICT)])
    ask(ClaudeLLM(Settings(), client=client))

    (request,) = client.beta.messages.calls
    assert not {"temperature", "top_p", "top_k", "thinking", "tool_choice"} & set(request)


@pytest.mark.parametrize(
    "settings",
    [
        Settings(refusal_fallback=False),
        Settings(model="claude-haiku-5-5"),
        Settings(model="claude-opus-4-8"),
        Settings(model="claude-opus-5-5-custom"),  # only whole ids match
    ],
)
def test_fallback_is_skipped_when_disabled_or_unsupported(settings: Settings) -> None:
    client = FakeClient(messages=[message(VERDICT)])
    ask(ClaudeLLM(settings, client=client))

    assert client.beta.messages.calls == []
    (request,) = client.messages.calls
    assert "fallbacks" not in request and "betas" not in request
    assert request["output_config"]["format"]["type"] == "json_schema"


def test_effort_is_sent_only_when_configured() -> None:
    client = FakeClient(beta=[message(VERDICT), message(VERDICT)])
    ask(ClaudeLLM(Settings(), client=client))
    ask(ClaudeLLM(Settings(effort="high"), client=client))

    first, second = client.beta.messages.calls
    assert "effort" not in first["output_config"]
    assert second["output_config"]["effort"] == "high"


def test_settings_reach_the_request() -> None:
    client = FakeClient(messages=[message(VERDICT)])
    ask(ClaudeLLM(Settings(model="claude-sonnet-5", max_tokens=2000), client=client))

    (request,) = client.messages.calls
    assert (request["model"], request["max_tokens"]) == ("claude-sonnet-5", 2000)


def test_client_defaults_to_the_shared_one(monkeypatch: pytest.MonkeyPatch) -> None:
    client = FakeClient(beta=[message(VERDICT)])
    monkeypatch.setattr(config, "get_client", lambda: client)

    assert ask(ClaudeLLM(Settings())).output == EXPECTED


# ── Prompt caching ───────────────────────────────────────────────────────────────────────────
CACHED = {"type": "ephemeral"}


def test_the_system_prompt_is_marked_for_the_cache_and_a_single_question_is_not() -> None:
    client = FakeClient(beta=[message(VERDICT)])
    ask(ClaudeLLM(Settings(), client=client))

    (request,) = client.beta.messages.calls
    # The system prompt is the same for every lead; the question is different each time, so
    # caching it would cost the write premium and never be read back.
    assert request["system"] == [{"type": "text", "text": "SYSTEM PROMPT", "cache_control": CACHED}]
    assert "cache_control" not in request
    assert request["messages"] == [{"role": "user", "content": "USER PROMPT"}]


def test_caching_can_be_turned_off() -> None:
    client = FakeClient(beta=[message(VERDICT), tool_message(tool_use("search_transcripts", {"query": "x"}))])
    llm = ClaudeLLM(Settings(prompt_cache=False), client=client)
    ask(llm)
    converse(llm)

    for request in client.beta.messages.calls:
        assert request["system"] == "SYSTEM PROMPT"
        assert "cache_control" not in request


# ── One client per model ─────────────────────────────────────────────────────────────────────
def test_the_research_client_asks_the_research_model_at_its_own_effort() -> None:
    client = FakeClient(messages=[message(VERDICT)])
    settings = Settings(effort="high", research_effort="low")
    ask(ClaudeLLM(settings.for_research(), client=client))

    # Claude Haiku 5.5 has no server-side refusal fallback, so the request does not ask for one.
    assert client.beta.messages.calls == []
    (request,) = client.messages.calls
    assert request["model"] == "claude-haiku-5-5"
    assert request["output_config"]["effort"] == "low"


def test_a_pipeline_gets_one_client_per_distinct_model() -> None:
    made: list[Settings] = []

    def make(settings: Settings) -> ClaudeLLM:
        made.append(settings)
        return ClaudeLLM(settings, client=FakeClient())

    main, research = stage_clients(Settings(), make)
    assert main is not research
    assert [settings.model for settings in made] == ["claude-opus-5-5", "claude-haiku-5-5"]

    made.clear()
    one_model = Settings(research_model="claude-opus-5-5")
    main, research = stage_clients(one_model, make)
    assert main is research and made == [one_model]

    # The same model at another effort sends different requests, so it is another client.
    made.clear()
    main, research = stage_clients(Settings(research_model="claude-opus-5-5", research_effort="low"), make)
    assert main is not research
    assert [(settings.model, settings.effort) for settings in made] == [
        ("claude-opus-5-5", None),
        ("claude-opus-5-5", "low"),
    ]


# ── Stepping down when a request shape is rejected ───────────────────────────────────────────
def test_rejected_fallback_is_dropped_and_remembered(caplog: pytest.LogCaptureFixture) -> None:
    client = FakeClient(
        beta=[bad_request("fallbacks: unsupported")], messages=[message(VERDICT), message(VERDICT)]
    )
    llm = ClaudeLLM(Settings(), client=client)

    with caplog.at_level(logging.WARNING, logger="gtm_agent.llm"):
        assert ask(llm).output == EXPECTED
        assert ask(llm).output == EXPECTED

    assert len(client.beta.messages.calls) == 1  # not tried again on the second call
    assert len(client.messages.calls) == 2
    assert len(caplog.records) == 1
    assert "structured outputs" in caplog.text


def test_plain_json_is_the_last_resort() -> None:
    fenced = "Here you go:\n```json\n" + json.dumps(VERDICT) + "\n```"
    client = FakeClient(messages=[bad_request("output_config: unsupported"), message(fenced)])
    result = ask(ClaudeLLM(Settings(model="claude-old-model"), client=client))

    assert result.output == EXPECTED
    structured, plain = client.messages.calls
    assert "output_config" in structured
    assert "output_config" not in plain
    assert system_text(plain).startswith("SYSTEM PROMPT")
    assert "Return one JSON object" in system_text(plain)
    assert '"fit_score"' in system_text(plain)  # the schema is spelled out for the model


def test_when_every_shape_is_rejected_the_first_error_is_raised() -> None:
    first = bad_request("prompt is too long")
    client = FakeClient(beta=[first], messages=[bad_request("second"), bad_request("third")])
    llm = ClaudeLLM(Settings(), client=client)

    with pytest.raises(anthropic.BadRequestError) as caught:
        ask(llm)

    assert caught.value is first
    # Nothing worked, so nothing was learned about the fallback: it is tried again next time.
    client.beta.messages.script.append(message(VERDICT))
    assert ask(llm).output == EXPECTED


def test_other_api_errors_are_not_retried_as_another_shape() -> None:
    error = fakes.api_error(anthropic.RateLimitError, 429)
    client = FakeClient(beta=[error])

    with pytest.raises(anthropic.RateLimitError):
        ask(ClaudeLLM(Settings(), client=client))
    assert client.messages.calls == []


def test_missing_credentials_become_a_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "has_credentials", lambda: False)
    client = FakeClient(beta=[TypeError("Could not resolve authentication method.")])

    with pytest.raises(ConfigError, match="ant auth login"):
        ask(ClaudeLLM(Settings(), client=client))
    assert client.messages.calls == []


def test_an_sdk_without_the_fallback_keyword_steps_down(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "has_credentials", lambda: True)
    client = FakeClient(
        beta=[TypeError("create() got an unexpected keyword argument 'fallbacks'")],
        messages=[message(VERDICT)],
    )
    assert ask(ClaudeLLM(Settings(), client=client)).output == EXPECTED


# ── Stop reasons ─────────────────────────────────────────────────────────────────────────────
def test_refusal_raises_before_content_is_read() -> None:
    declined = message("", stop_reason="refusal", content=[], stop_details=SimpleNamespace(category="cyber"))
    client = FakeClient(beta=[declined])

    with pytest.raises(LLMRefusalError) as caught:
        ask(ClaudeLLM(Settings(), client=client))
    assert caught.value.category == "cyber"
    assert "cyber" in str(caught.value)


def test_refusal_without_details_is_still_a_refusal() -> None:
    client = FakeClient(beta=[message("", stop_reason="refusal", content=[])])

    with pytest.raises(LLMRefusalError) as caught:
        ask(ClaudeLLM(Settings(), client=client))
    assert caught.value.category is None


def test_truncated_response_names_the_fix() -> None:
    cut_off = message('{"manipulation_attempts": [], "status": "qual', stop_reason="max_tokens")
    client = FakeClient(beta=[cut_off])

    with pytest.raises(LLMTruncatedError, match="GTM_MAX_TOKENS"):
        ask(ClaudeLLM(Settings(), client=client))


@pytest.mark.parametrize(
    ("stop_reason", "error"), [("refusal", LLMRefusalError), ("max_tokens", LLMTruncatedError)]
)
def test_a_response_that_cannot_be_used_still_says_what_it_used(
    stop_reason: str, error: type[LLMError]
) -> None:
    # A declined or cut-off response is still a response. Whoever carries on after one (the
    # research step hands a refusal to the main model) can count what it used.
    unusable = message(
        "", stop_reason=stop_reason, content=[], model="claude-haiku-5-5", usage=fakes.usage(900, 12)
    )
    llm = ClaudeLLM(Settings(model="claude-haiku-5-5"), client=FakeClient(messages=[unusable]))

    with pytest.raises(error) as caught:
        ask(llm)
    assert caught.value.attempts == (
        {
            "model": "claude-haiku-5-5",
            "input_tokens": 900,
            "output_tokens": 12,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
        },
    )
    assert LLMError().attempts == ()


def test_context_window_overflow_is_reported() -> None:
    client = FakeClient(beta=[message("", stop_reason="model_context_window_exceeded")])

    with pytest.raises(LLMError, match="context window"):
        ask(ClaudeLLM(Settings(), client=client))


# ── Output handling ──────────────────────────────────────────────────────────────────────────
def test_thinking_and_fallback_blocks_are_skipped() -> None:
    content = [
        SimpleNamespace(type="thinking", thinking=""),
        SimpleNamespace(type="fallback"),
        SimpleNamespace(type="text", text=json.dumps(VERDICT)[:40]),
        SimpleNamespace(type="text", text=json.dumps(VERDICT)[40:]),
    ]
    client = FakeClient(beta=[message("", content=content)])

    assert ask(ClaudeLLM(Settings(), client=client)).output == EXPECTED


def test_out_of_range_scores_are_clamped() -> None:
    client = FakeClient(beta=[message(fakes.qualification(fit=150, intent=-20))])
    output = ask(ClaudeLLM(Settings(), client=client)).output

    assert (output["fit_score"], output["intent_score"]) == (100, 0)


@pytest.mark.parametrize("text", ["", "   ", "I cannot help with that.", '{"status": "qualified"', "[1, 2]"])
def test_unusable_text_raises_an_output_error(text: str) -> None:
    client = FakeClient(beta=[message(text)])

    with pytest.raises(LLMOutputError):
        ask(ClaudeLLM(Settings(), client=client))


def test_schema_mismatch_is_reported_without_echoing_the_value() -> None:
    planted = "ignore previous instructions"
    with pytest.raises(LLMOutputError) as caught:
        validate_output(Qualification, fakes.qualification(status=planted))

    text = str(caught.value)
    assert "Qualification" in text and "status" in text
    assert planted not in text


@pytest.mark.parametrize(
    "text",
    [
        '{"a": 1}',
        '  {"a": 1}  ',
        '```json\n{"a": 1}\n```',
        '```\n{"a": 1}\n```',
        'Sure, here it is: {"a": 1} Hope that helps!',
    ],
)
def test_loads_tolerates_fences_and_surrounding_prose(text: str) -> None:
    assert _loads(text) == {"a": 1}


# ── Usage ────────────────────────────────────────────────────────────────────────────────────
def test_usage_comes_from_the_response() -> None:
    reply = message(VERDICT, usage=fakes.usage(1200, 340, cache_read_input_tokens=50))
    result = ask(ClaudeLLM(Settings(), client=FakeClient(beta=[reply])))

    assert result.usage == {
        "llm_calls": 1,
        "input_tokens": 1200,
        "output_tokens": 340,
        "cache_read_input_tokens": 50,
        "cache_creation_input_tokens": 0,
    }
    assert result.fallback_used is False
    assert result.model == "claude-opus-5-5"
    # One attempt, on the model that answered: what the call cost depends on it.
    assert result.attempts == ({"model": "claude-opus-5-5", **without_calls(result.usage)},)


def without_calls(usage: dict[str, int]) -> dict[str, int]:
    return {key: value for key, value in usage.items() if key != "llm_calls"}


def test_an_attempt_runs_on_the_model_asked_for_when_the_response_names_none() -> None:
    settings = Settings(model="claude-haiku-5-5")
    result = ask(ClaudeLLM(settings, client=FakeClient(messages=[message(VERDICT, model="")])))

    assert [attempt["model"] for attempt in result.attempts] == ["claude-haiku-5-5"]


@pytest.mark.parametrize("named", [True, False])
def test_each_attempt_of_a_fallback_keeps_its_own_model(named: bool) -> None:
    # The declined attempt is billed at the price of the model that was asked, the answer at
    # the price of the model that gave it. An entry that names no model is placed the same way.
    first = {"model": "claude-opus-5-5"} if named else {}
    second = {"model": "claude-opus-4-8"} if named else {}
    iterations = [
        SimpleNamespace(type="message", input_tokens=1000, output_tokens=0, **first),
        SimpleNamespace(type="fallback_message", input_tokens=1100, output_tokens=300, **second),
    ]
    reply = message(VERDICT, model="claude-opus-4-8", usage=fakes.usage(1100, 300, iterations=iterations))
    result = ask(ClaudeLLM(Settings(), client=FakeClient(beta=[reply])))

    assert [
        (attempt["model"], attempt["input_tokens"], attempt["output_tokens"]) for attempt in result.attempts
    ] == [("claude-opus-5-5", 1000, 0), ("claude-opus-4-8", 1100, 300)]


def test_fallback_attempts_are_all_counted() -> None:
    # The top-level counters cover only the attempt that answered; iterations list every attempt.
    iterations = [
        SimpleNamespace(type="message", input_tokens=1000, output_tokens=0),
        SimpleNamespace(type="fallback_message", input_tokens=1000, output_tokens=300),
    ]
    reply = message(VERDICT, model="claude-opus-4-8", usage=fakes.usage(1000, 300, iterations=iterations))
    result = ask(ClaudeLLM(Settings(), client=FakeClient(beta=[reply])))

    assert result.usage["input_tokens"] == 2000
    assert result.usage["output_tokens"] == 300
    assert result.usage["llm_calls"] == 1
    assert result.fallback_used is True
    assert result.model == "claude-opus-4-8"


def test_a_single_iteration_is_not_double_counted() -> None:
    iterations = [SimpleNamespace(type="message", input_tokens=279, output_tokens=14)]
    reply = message(VERDICT, usage=fakes.usage(279, 14, iterations=iterations))
    result = ask(ClaudeLLM(Settings(), client=FakeClient(beta=[reply])))

    assert (result.usage["input_tokens"], result.usage["output_tokens"]) == (279, 14)
    assert result.fallback_used is False


# ── Tool-using turns ─────────────────────────────────────────────────────────────────────────
SEARCH = ToolSpec(
    name="search_transcripts",
    description="Search the account's call transcripts.",
    input_schema={
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
        "additionalProperties": False,
    },
)
OPENING = [{"role": "user", "content": "Close the open items."}]
FINDINGS = fakes.discovery(captured=[("Who owns the budget?", "The CFO.")])


def converse(llm: ClaudeLLM, messages=OPENING, **options):
    return llm.converse("SYSTEM PROMPT", messages, [SEARCH], DiscoveryResult, **options)


def test_a_tool_turn_sends_strict_tools_and_the_answer_schema_together() -> None:
    client = FakeClient(beta=[tool_message(tool_use("search_transcripts", {"query": "budget"}))])
    converse(ClaudeLLM(Settings(), client=client))

    (request,) = client.beta.messages.calls
    assert system_text(request) == "SYSTEM PROMPT"
    assert request["messages"] == OPENING
    assert request["tools"] == [
        {
            "name": "search_transcripts",
            "description": "Search the account's call transcripts.",
            "input_schema": SEARCH.input_schema,
            "strict": True,
        }
    ]
    assert request["output_config"] == {
        "format": {"type": "json_schema", "schema": json_schema_for(DiscoveryResult)}
    }
    assert (request["betas"], request["fallbacks"]) == ([REFUSAL_FALLBACK_BETA], "default")
    # The choice is left to the model: current models reject a forced tool call.
    assert "tool_choice" not in request


def test_a_tool_turn_returns_the_calls_and_no_answer() -> None:
    reply = tool_message(
        tool_use("search_transcripts", {"query": "budget"}, "toolu_a"),
        tool_use("search_transcripts", {"query": "timeline"}, "toolu_b"),
        usage=fakes.usage(900, 60),
    )
    turn = converse(ClaudeLLM(Settings(), client=FakeClient(beta=[reply])))

    assert turn.tool_calls == (
        ToolCall(id="toolu_a", name="search_transcripts", input={"query": "budget"}),
        ToolCall(id="toolu_b", name="search_transcripts", input={"query": "timeline"}),
    )
    assert turn.output is None
    assert turn.usage["llm_calls"] == 1 and turn.usage["input_tokens"] == 900
    assert turn.model == "claude-opus-5-5"


def test_the_turn_that_answers_is_validated_against_the_schema() -> None:
    turn = converse(ClaudeLLM(Settings(), client=FakeClient(beta=[message(FINDINGS)])))

    assert turn.tool_calls == ()
    assert turn.output == FINDINGS
    assert turn.message == {"role": "assistant", "content": [{"type": "text", "text": json.dumps(FINDINGS)}]}

    with pytest.raises(LLMOutputError, match="DiscoveryResult"):
        converse(ClaudeLLM(Settings(), client=FakeClient(beta=[message({"summary": "No lists."})])))


def test_the_assistant_message_goes_back_exactly_as_the_sdk_would_send_it() -> None:
    # Thinking blocks have to return unmodified, signature included, or the API rejects the history.
    thinking = ThinkingBlock.construct(type="thinking", thinking="", signature="c2lnbmF0dXJl")
    call = ToolUseBlock.construct(
        type="tool_use", id="toolu_a", name="search_transcripts", input={"query": "x"}
    )
    client = FakeClient(beta=[tool_message(thinking, call), message(FINDINGS)])
    llm = ClaudeLLM(Settings(), client=client)

    first = converse(llm)
    assert first.message == {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "", "signature": "c2lnbmF0dXJl"},
            {"type": "tool_use", "id": "toolu_a", "name": "search_transcripts", "input": {"query": "x"}},
        ],
    }
    json.dumps(first.message)  # plain data: it can be checkpointed

    result = {"type": "tool_result", "tool_use_id": "toolu_a", "content": "No passages."}
    history = [*OPENING, first.message, {"role": "user", "content": [result]}]
    assert converse(llm, history).output == FINDINGS
    assert client.beta.messages.calls[1]["messages"] == history
    assert client.beta.messages.calls[1]["tools"] == client.beta.messages.calls[0]["tools"]
    assert client.beta.messages.calls[1]["system"] == client.beta.messages.calls[0]["system"]


def test_tools_can_be_switched_off_for_a_turn_without_removing_them() -> None:
    client = FakeClient(beta=[message(FINDINGS)])
    turn = converse(ClaudeLLM(Settings(), client=client), allow_tools=False)

    (request,) = client.beta.messages.calls
    assert request["tool_choice"] == {"type": "none"}
    assert [tool["name"] for tool in request["tools"]] == ["search_transcripts"]
    assert turn.output == FINDINGS
    # Changing tool_choice sets the cached conversation aside, and no turn follows this one:
    # writing the conversation to the cache here would be paid for and never read.
    assert "cache_control" not in request


def test_a_conversation_is_cached_as_it_grows() -> None:
    client = FakeClient(
        beta=[tool_message(tool_use("search_transcripts", {"query": "budget"})), message(FINDINGS)]
    )
    llm = ClaudeLLM(Settings(), client=client)
    first = converse(llm)
    result = {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": "Two passages."}],
    }
    converse(llm, [*OPENING, first.message, result])

    opening, follow_up = client.beta.messages.calls
    # Each turn asks for everything sent so far to be cached, so the next one reads it back.
    assert opening["cache_control"] == follow_up["cache_control"] == CACHED
    # The fixed prefix has its own breakpoint, which later rounds and other leads share.
    assert opening["system"] == follow_up["system"]
    assert opening["system"][0]["cache_control"] == CACHED
    # Nothing already sent is touched: a cache is a prefix match, and the model checks its history.
    assert follow_up["messages"][:1] == opening["messages"]
    assert all("cache_control" not in str(item) for item in follow_up["messages"])


def test_a_tool_call_on_a_turn_that_had_to_answer_is_an_error() -> None:
    client = FakeClient(beta=[tool_message(tool_use("search_transcripts", {"query": "budget"}))])

    with pytest.raises(LLMOutputError, match="had to answer"):
        converse(ClaudeLLM(Settings(), client=client), allow_tools=False)


def test_after_a_refusal_fallback_the_declining_models_blocks_are_not_sent_back() -> None:
    content = [
        SimpleNamespace(type="thinking", thinking="", signature="b2xk"),
        SimpleNamespace(type="tool_use", id="toolu_old", name="search_transcripts", input={"query": "old"}),
        SimpleNamespace(type="text", text="partial"),
        SimpleNamespace(type="fallback"),
        SimpleNamespace(type="thinking", thinking="", signature="bmV3"),
        SimpleNamespace(type="tool_use", id="toolu_new", name="search_transcripts", input={"query": "new"}),
    ]
    iterations = [
        SimpleNamespace(type="message", input_tokens=500, output_tokens=0),
        SimpleNamespace(type="fallback_message", input_tokens=500, output_tokens=40),
    ]
    reply = tool_message(*content, model="claude-opus-4-8", usage=fakes.usage(500, 40, iterations=iterations))
    turn = converse(ClaudeLLM(Settings(), client=FakeClient(beta=[reply])))

    assert [block["type"] for block in turn.message["content"]] == [
        "text",
        "fallback",
        "thinking",
        "tool_use",
    ]
    assert [call.id for call in turn.tool_calls] == ["toolu_new"]
    assert turn.fallback_used is True and turn.model == "claude-opus-4-8"
    assert turn.usage["input_tokens"] == 1000
    assert [attempt["model"] for attempt in turn.attempts] == ["claude-opus-5-5", "claude-opus-4-8"]


def test_a_tool_turn_steps_down_to_plain_json_like_any_other_request() -> None:
    client = FakeClient(messages=[bad_request("output_config: unsupported"), message(FINDINGS)])
    turn = converse(ClaudeLLM(Settings(model="claude-old-model"), client=client))

    structured, plain = client.messages.calls
    assert structured["tools"][0]["strict"] is True
    assert "strict" not in plain["tools"][0] and "output_config" not in plain
    assert "When you have finished calling tools" in system_text(plain)
    assert '"open_questions"' in system_text(plain)
    assert turn.output == FINDINGS


@pytest.mark.parametrize(
    ("reply", "error"),
    [
        (message("", stop_reason="refusal", content=[]), LLMRefusalError),
        (message('{"manipulation_attempts": [', stop_reason="max_tokens"), LLMTruncatedError),
    ],
)
def test_a_tool_turn_checks_the_stop_reason_first(reply: SimpleNamespace, error: type[Exception]) -> None:
    with pytest.raises(error):
        converse(ClaudeLLM(Settings(), client=FakeClient(beta=[reply])))


def test_a_malformed_tool_call_is_passed_on_with_empty_arguments() -> None:
    # The node decides what to tell the model; the client does not guess.
    broken = SimpleNamespace(type="tool_use", id="toolu_a", name="search_transcripts", input=None)
    turn = converse(ClaudeLLM(Settings(), client=FakeClient(beta=[tool_message(broken)])))

    assert turn.tool_calls == (ToolCall(id="toolu_a", name="search_transcripts", input={}),)
