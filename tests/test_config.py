"""Settings, credential detection and error descriptions."""

from __future__ import annotations

from pathlib import Path

import anthropic
import pytest

from gtm_agent import Settings, config, prompts
from gtm_agent.errors import (
    ConfigError,
    GTMAgentError,
    LeadValidationError,
    LLMError,
    LLMOutputError,
    LLMRefusalError,
    LLMTruncatedError,
    describe_error,
)
from tests import fakes


# ── Settings ─────────────────────────────────────────────────────────────────────────────────
def test_defaults() -> None:
    settings = Settings()

    assert settings.model == "claude-opus-5-5"
    assert settings.effort is None
    assert settings.research_model == "claude-haiku-5-5"
    assert settings.research_effort is None
    assert settings.max_tokens == 16_000
    assert settings.max_discovery_rounds == 2
    assert settings.max_human_questions == 2
    assert settings.allowed_link_domains == ()
    assert settings.refusal_fallback is True
    assert settings.prompt_cache is True
    assert settings.icp is None
    assert Settings.from_env({}) == settings


def test_from_env_reads_every_variable(tmp_path: Path) -> None:
    icp = tmp_path / "icp.txt"
    icp.write_text("  ICP: shipyards only.\n", encoding="utf-8")
    settings = Settings.from_env(
        {
            "GTM_MODEL": " claude-sonnet-5-5 ",
            "GTM_EFFORT": "HIGH",
            "GTM_RESEARCH_MODEL": " claude-sonnet-5 ",
            "GTM_RESEARCH_EFFORT": "Low",
            "GTM_MAX_TOKENS": "8000",
            "GTM_MAX_DISCOVERY_ROUNDS": "0",
            "GTM_MAX_HUMAN_QUESTIONS": "5",
            "GTM_ALLOWED_LINK_DOMAINS": "acme.com, https://www.Example.org/path ,, acme.com",
            "GTM_REFUSAL_FALLBACK": "off",
            "GTM_PROMPT_CACHE": "no",
            "GTM_ICP_FILE": str(icp),
            "UNRELATED": "ignored",
        }
    )

    assert settings == Settings(
        model="claude-sonnet-5-5",
        effort="high",
        research_model="claude-sonnet-5",
        research_effort="low",
        max_tokens=8000,
        max_discovery_rounds=0,
        max_human_questions=5,
        allowed_link_domains=("acme.com", "example.org"),
        refusal_fallback=False,
        prompt_cache=False,
        icp="ICP: shipyards only.",
    )


def test_blank_variables_mean_the_default() -> None:
    assert Settings.from_env({"GTM_MODEL": "  ", "GTM_EFFORT": "", "GTM_MAX_TOKENS": ""}) == Settings()


def test_from_env_reads_the_process_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GTM_MODEL", "claude-haiku-5-5")
    assert Settings.from_env().model == "claude-haiku-5-5"


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"GTM_EFFORT": "extreme"}, "^effort must be one of"),
        ({"GTM_RESEARCH_EFFORT": "extreme"}, "^research_effort must be one of"),
        ({"GTM_MAX_TOKENS": "lots"}, "GTM_MAX_TOKENS must be an integer"),
        ({"GTM_MAX_TOKENS": "0"}, "max_tokens must be a positive integer"),
        ({"GTM_MAX_DISCOVERY_ROUNDS": "-1"}, "max_discovery_rounds must be between 0 and 10"),
        ({"GTM_MAX_DISCOVERY_ROUNDS": "11"}, "max_discovery_rounds must be between 0 and 10"),
        ({"GTM_MAX_HUMAN_QUESTIONS": "-1"}, "max_human_questions must be between 0 and 10"),
        ({"GTM_MAX_HUMAN_QUESTIONS": "11"}, "max_human_questions must be between 0 and 10"),
        ({"GTM_MAX_HUMAN_QUESTIONS": "two"}, "GTM_MAX_HUMAN_QUESTIONS must be an integer"),
        ({"GTM_REFUSAL_FALLBACK": "maybe"}, "GTM_REFUSAL_FALLBACK must be one of"),
        ({"GTM_PROMPT_CACHE": "sometimes"}, "GTM_PROMPT_CACHE must be one of"),
        ({"GTM_ICP_FILE": "no/such/file.txt"}, "Could not read the ICP file"),
    ],
)
def test_invalid_values_are_config_errors(env: dict[str, str], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        Settings.from_env(env)


@pytest.mark.parametrize("value", ["1", "true", "YES", "on"])
def test_truthy_spellings(value: str) -> None:
    assert Settings.from_env({"GTM_REFUSAL_FALLBACK": value}).refusal_fallback is True


def test_direct_construction_is_validated_too() -> None:
    with pytest.raises(ConfigError, match="The model id"):
        Settings(model="  ")
    with pytest.raises(ConfigError, match="The research model id"):
        Settings(research_model="  ")
    with pytest.raises(ConfigError, match="ICP text"):
        Settings(icp="   ")


def test_an_empty_icp_file_is_rejected(tmp_path: Path) -> None:
    empty = tmp_path / "icp.txt"
    empty.write_text("\n\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="is empty"):
        config.read_icp_file(empty)


def test_research_settings_swap_in_the_research_model_and_its_effort() -> None:
    settings = Settings(effort="high", research_effort="low", max_tokens=4000)
    research = settings.for_research()

    assert (research.model, research.effort) == ("claude-haiku-5-5", "low")
    assert research.max_tokens == 4000  # everything else carries over
    # The research model does not inherit the main model's effort: the levels mean different
    # things on different models.
    assert Settings(effort="high").for_research().effort is None


def test_research_settings_are_the_same_settings_when_one_model_does_everything() -> None:
    one_model = Settings(research_model="claude-opus-5-5")

    assert one_model.for_research() == one_model
    # The same model at another effort is not the same thing to ask for.
    high_effort = Settings(research_model="claude-opus-5-5", effort="high")
    assert high_effort.for_research() != high_effort


def test_with_overrides_ignores_none() -> None:
    base = Settings(effort="low")
    changed = base.with_overrides(model="claude-sonnet-5-5", effort=None, icp=None)

    assert (changed.model, changed.effort) == ("claude-sonnet-5-5", "low")
    assert base.model == "claude-opus-5-5"  # settings are immutable
    with pytest.raises(ConfigError):
        base.with_overrides(max_tokens=0)


# ── Prompts ──────────────────────────────────────────────────────────────────────────────────
def test_every_system_prompt_ends_with_the_security_directive() -> None:
    built = [
        prompts.research_system(),
        prompts.qualify_system(),
        prompts.discovery_system(),
        prompts.recommend_system(),
        prompts.RESEARCH_SYSTEM,
        prompts.QUALIFY_SYSTEM,
        prompts.DISCOVERY_SYSTEM,
        prompts.RECOMMEND_SYSTEM,
    ]
    assert all(prompt.endswith(prompts.SECURITY_DIRECTIVE) for prompt in built)
    assert "manipulation_attempts" in prompts.SECURITY_DIRECTIVE


def test_the_icp_can_be_replaced() -> None:
    assert prompts.DEFAULT_ICP in prompts.qualify_system()
    assert prompts.DEFAULT_ICP in prompts.recommend_system()
    custom = prompts.qualify_system("ICP: shipyards only.")
    assert "ICP: shipyards only." in custom and prompts.DEFAULT_ICP not in custom


def test_the_link_policy_follows_the_allowlist() -> None:
    assert "Do not put URLs or e-mail addresses" in prompts.recommend_system()
    allowed = prompts.recommend_system(allowed_link_domains=("acme.com", "example.org"))
    assert "approved domains: acme.com, example.org" in allowed
    assert "Do not put URLs" not in allowed


# ── Credentials ──────────────────────────────────────────────────────────────────────────────
def test_has_api_key_checks_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    assert config.has_api_key() is False

    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "token-for-test")
    assert config.has_api_key() is True
    assert config.has_credentials() is True


def test_get_model_reads_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    assert config.get_model() == "claude-opus-5-5"
    monkeypatch.setenv("GTM_MODEL", " claude-sonnet-5-5 ")
    assert config.get_model() == "claude-sonnet-5-5"


# ── Errors ───────────────────────────────────────────────────────────────────────────────────
def test_every_agent_error_shares_one_base() -> None:
    for error_type in (
        ConfigError,
        LeadValidationError,
        LLMError,
        LLMRefusalError,
        LLMTruncatedError,
        LLMOutputError,
    ):
        assert issubclass(error_type, GTMAgentError)
    for error_type in (LLMRefusalError, LLMTruncatedError, LLMOutputError):
        assert issubclass(error_type, LLMError)


def test_refusal_error_carries_its_details() -> None:
    error = LLMRefusalError("cyber", "Blocked by a safety classifier.")
    assert (error.category, error.explanation) == ("cyber", "Blocked by a safety classifier.")
    assert str(error) == "The model declined this request (category: cyber)."
    assert str(LLMRefusalError()) == "The model declined this request."


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            ConfigError("GTM_MAX_TOKENS must be an integer; got 'x'."),
            "GTM_MAX_TOKENS must be an integer; got 'x'.",
        ),
        (fakes.api_error(anthropic.AuthenticationError, 401), "Anthropic rejected the credentials (401)."),
        (fakes.api_error(anthropic.PermissionDeniedError, 403, "no access"), "(403): no access"),
        (
            fakes.api_error(anthropic.NotFoundError, 404, "model: nope"),
            "Check GTM_MODEL and GTM_RESEARCH_MODEL. model: nope",
        ),
        (fakes.api_error(anthropic.RateLimitError, 429), "Rate limited (429)"),
        (
            fakes.api_error(anthropic.InternalServerError, 500, "overloaded"),
            "Anthropic API error 500: overloaded",
        ),
        (fakes.bad_request("prompt is too long"), "Anthropic API error 400: prompt is too long"),
        (ValueError("bad input"), "ValueError: bad input"),
    ],
)
def test_describe_error(error: Exception, expected: str) -> None:
    assert expected in describe_error(error)


def test_describe_error_for_a_connection_failure() -> None:
    error = anthropic.APIConnectionError(
        request=fakes._httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    )
    assert describe_error(error) == "Could not reach the Anthropic API (network error or timeout)."
