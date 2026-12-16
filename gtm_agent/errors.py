"""Exception hierarchy for the GTM agent.

Everything the agent raises on purpose derives from :class:`GTMAgentError`, so callers can
catch one type. Errors from the Anthropic SDK (authentication, rate limits, network) are not
wrapped; :func:`describe_error` turns either kind into one line for a person to read.
"""

from __future__ import annotations

from typing import Any

import anthropic


class GTMAgentError(Exception):
    """Base class for errors raised by the GTM agent."""


class ConfigError(GTMAgentError):
    """Invalid or missing configuration: environment variables, input files, credentials."""


class LeadValidationError(GTMAgentError):
    """The lead handed to the graph is unusable (for example, no company and no domain)."""


class LLMError(GTMAgentError):
    """The model call completed but did not produce a usable result."""

    attempts: tuple[dict[str, Any], ...] = ()
    """The model attempts behind the failed call, as in :attr:`gtm_agent.llm.LLMResult.attempts`.

    Set when the response that could not be used reported its usage: a declined or cut-off
    response is still a response, and its tokens may have been billed.
    """


class LLMRefusalError(LLMError):
    """The model, or a safety classifier in front of it, declined the request."""

    def __init__(self, category: str | None = None, explanation: str | None = None) -> None:
        self.category = category
        self.explanation = explanation
        detail = f" (category: {category})" if category else ""
        super().__init__(f"The model declined this request{detail}.")


class LLMTruncatedError(LLMError):
    """The response reached ``max_tokens`` before the output was complete."""


class LLMOutputError(LLMError):
    """The response text was not valid JSON for the requested schema."""


def describe_error(exc: BaseException) -> str:
    """Return a one-line, user-facing description of a failure from a run."""
    if isinstance(exc, GTMAgentError):
        return str(exc)
    if isinstance(exc, anthropic.AuthenticationError):
        return "Anthropic rejected the credentials (401). Run `ant auth login` or check ANTHROPIC_API_KEY."
    if isinstance(exc, anthropic.PermissionDeniedError):
        return f"This credential is not allowed to make that request (403): {exc.message}"
    if isinstance(exc, anthropic.NotFoundError):
        return (
            "Model not found or not available to this account (404). Check GTM_MODEL and "
            f"GTM_RESEARCH_MODEL. {exc.message}"
        )
    if isinstance(exc, anthropic.RateLimitError):
        return "Rate limited (429) after the SDK's retries. Try again shortly, or lower --workers."
    if isinstance(exc, anthropic.APIStatusError):
        return f"Anthropic API error {exc.status_code}: {exc.message}"
    if isinstance(exc, anthropic.APIConnectionError):
        return "Could not reach the Anthropic API (network error or timeout)."
    return f"{type(exc).__name__}: {exc}"
