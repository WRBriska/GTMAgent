"""``ClaudeLLM``: request shapes, stop reasons, output validation and usage accounting."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import anthropic
import pytest

from gtm_agent import ClaudeLLM, Settings, config
from gtm_agent.errors import ConfigError, LLMError, LLMOutputError, LLMRefusalError, LLMTruncatedError
from gtm_agent.llm import REFUSAL_FALLBACK_BETA, _loads, json_schema_for, validate_output
from gtm_agent.schemas import Qualification
from tests import fakes
from tests.fakes import FakeClient, bad_request, message

VERDICT = fakes.qualification(status="qualified", fit=88, intent=90)
EXPECTED = {**VERDICT, "fit_score": 88, "intent_score": 90}


def ask(llm: ClaudeLLM):
    return llm.extract("SYSTEM PROMPT", "USER PROMPT", Qualification)


# ── Request shapes ───────────────────────────────────────────────────────────────────────────
def test_default_model_uses_structured_outputs_with_the_refusal_fallback() -> None:
    client = FakeClient(beta=[message(VERDICT)])
    result = ask(ClaudeLLM(Settings(), client=client))

    assert result.output == EXPECTED
    assert client.messages.calls == []
    (request,) = client.beta.messages.calls
    assert request["model"] == "claude-opus-5-5"
    assert request["max_tokens"] == 16_000
    assert request["system"] == "SYSTEM PROMPT"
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
    assert plain["system"].startswith("SYSTEM PROMPT")
    assert "Return one JSON object" in plain["system"]
    assert '"fit_score"' in plain["system"]  # the schema is spelled out for the model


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
