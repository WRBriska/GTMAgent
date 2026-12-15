"""Structured Claude calls for the GTM nodes.

The nodes depend on :class:`StructuredLLM`, a one-method interface: system prompt and user
message in, an object validated against a Pydantic model out. :class:`ClaudeLLM` implements it
with the Anthropic Messages API; tests and offline tools pass their own implementation.

What :class:`ClaudeLLM` does on each call:

- Constrains the response with structured outputs (``output_config.format``).
- Opts in to the server-side refusal fallback (beta) on models that support it, so a request
  the model's safety classifiers decline is re-run on another model in the same round trip.
  Turn it off with ``Settings.refusal_fallback`` / ``GTM_REFUSAL_FALLBACK=0``.
- Checks ``stop_reason`` before reading the content: a refusal or a truncated response raises
  a typed error instead of surfacing as a JSON parsing failure.
- Validates the JSON against the Pydantic model, and reports token usage.

If the API rejects a request shape with a 400 (a model without the refusal fallback, or
without structured outputs), the call is retried with the next simpler shape. Sampling
parameters are never sent; current Claude models reject them.
"""

from __future__ import annotations

import functools
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

import anthropic
from pydantic import BaseModel, ValidationError

from . import config
from .config import Settings
from .errors import ConfigError, LLMError, LLMOutputError, LLMRefusalError, LLMTruncatedError

logger = logging.getLogger(__name__)

REFUSAL_FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Models that accept `fallbacks="default"`. Matched on the whole id.
REFUSAL_FALLBACK_MODELS = frozenset(
    {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
)

_USAGE_KEYS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")

# Request shapes, from most to least capable.
_WITH_FALLBACK = "structured outputs + refusal fallback"
_STRUCTURED = "structured outputs"
_PLAIN_JSON = "plain JSON"

_JSON_ONLY = (
    "\n\nOutput format:\n"
    "Return one JSON object and nothing else: no prose, no markdown, no code fences. "
    "It must validate against this JSON Schema:\n"
)
_FENCE = re.compile(r"^```[a-zA-Z0-9]*\s*|\s*```$")


@dataclass(frozen=True)
class LLMResult:
    """A structured response that passed validation."""

    output: dict[str, Any]
    """The response as plain JSON data, validated against the requested model."""
    usage: dict[str, int] = field(default_factory=dict)
    """``llm_calls`` plus token counters, summed over every attempt the API made for this call."""
    model: str = ""
    """The model that produced the response."""
    fallback_used: bool = False
    """True if the requested model declined and a fallback model answered."""


class StructuredLLM(Protocol):
    """Anything that can turn a prompt into an object matching ``schema``."""

    def extract(self, system: str, user: str, schema: type[BaseModel]) -> LLMResult:
        """Return a validated result, or raise :class:`~gtm_agent.errors.LLMError`."""
        ...


@functools.cache
def json_schema_for(schema: type[BaseModel]) -> dict[str, Any]:
    """The JSON Schema sent to the API for a Pydantic model, in the form structured outputs accept."""
    return anthropic.transform_schema(schema)


def validate_output(schema: type[BaseModel], data: Any) -> dict[str, Any]:
    """Validate ``data`` against ``schema`` and return it as plain JSON data.

    Raises :class:`LLMOutputError` naming the first problem. The offending values are left out
    of the message: they may be untrusted text.
    """
    try:
        return schema.model_validate(data).model_dump(mode="json")
    except ValidationError as exc:
        errors = exc.errors()
        first = errors[0]
        where = ".".join(str(part) for part in first.get("loc", ())) or "(root)"
        raise LLMOutputError(
            f"The model's response did not match the {schema.__name__} schema "
            f"({len(errors)} problem(s); first at {where}: {first.get('msg', 'invalid value')})."
        ) from exc


def _field(entry: Any, name: str) -> Any:
    return entry.get(name) if isinstance(entry, dict) else getattr(entry, name, None)


def _response_text(response: Any) -> str:
    """Concatenate the text blocks of a response, skipping thinking and fallback blocks."""
    blocks = getattr(response, "content", None) or []
    return "".join(str(_field(block, "text") or "") for block in blocks if _field(block, "type") == "text")


def _loads(text: str) -> dict[str, Any]:
    """Parse a JSON object, tolerating code fences and surrounding prose."""
    cleaned = text.strip()
    if not cleaned:
        raise LLMOutputError("The model returned no text.")
    if cleaned.startswith("```"):
        cleaned = _FENCE.sub("", cleaned).strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        if start < 0:
            raise LLMOutputError("The model's response was not JSON.") from None
        try:
            data, _ = json.JSONDecoder().raw_decode(cleaned[start:])
        except json.JSONDecodeError as exc:
            raise LLMOutputError(f"The model's response was not valid JSON ({exc.msg}).") from exc
    if not isinstance(data, dict):
        raise LLMOutputError(f"Expected a JSON object from the model, got {type(data).__name__}.")
    return data


def _read_usage(response: Any) -> tuple[dict[str, int], bool]:
    """Return ``(usage, fallback_used)`` for a response.

    With the refusal fallback, ``usage.iterations`` lists every attempt and the top-level
    counters cover only the one that produced the message, so the iterations are summed when
    present. A ``fallback_message`` entry means a fallback model served the response.
    """
    usage = getattr(response, "usage", None)
    iterations = list(_field(usage, "iterations") or []) if usage is not None else []
    entries = iterations or ([usage] if usage is not None else [])
    totals = {"llm_calls": 1, **dict.fromkeys(_USAGE_KEYS, 0)}
    for entry in entries:
        for key in _USAGE_KEYS:
            totals[key] += int(_field(entry, key) or 0)
    fallback_used = any(_field(entry, "type") == "fallback_message" for entry in iterations)
    return totals, fallback_used


class ClaudeLLM:
    """:class:`StructuredLLM` backed by the Anthropic Messages API."""

    def __init__(
        self, settings: Settings | None = None, *, client: anthropic.Anthropic | None = None
    ) -> None:
        self.settings = settings or Settings.from_env()
        self._client = client
        self._use_fallback = self.settings.refusal_fallback and self.settings.model in REFUSAL_FALLBACK_MODELS
        self._warned: set[str] = set()

    @property
    def client(self) -> anthropic.Anthropic:
        """The Claude client; the shared process-wide one unless a client was passed in."""
        if self._client is None:
            self._client = config.get_client()
        return self._client

    def extract(self, system: str, user: str, schema: type[BaseModel]) -> LLMResult:
        """Call Claude once and return output validated against ``schema``."""
        response = self._request(system, user, json_schema_for(schema))
        self._check_stop_reason(response)
        output = validate_output(schema, _loads(_response_text(response)))
        usage, fallback_used = _read_usage(response)
        return LLMResult(
            output=output,
            usage=usage,
            model=str(getattr(response, "model", "") or self.settings.model),
            fallback_used=fallback_used,
        )

    # ── request ──────────────────────────────────────────────────────────────────────────────
    def _request(self, system: str, user: str, schema_json: dict[str, Any]) -> Any:
        """Send the request, stepping down to a simpler shape when the API rejects one with a 400."""
        shapes = [_STRUCTURED, _PLAIN_JSON]
        if self._use_fallback:
            shapes.insert(0, _WITH_FALLBACK)

        rejections: list[Exception] = []
        for shape in shapes:
            try:
                response = self._send(shape, system, user, schema_json)
            except anthropic.BadRequestError as exc:
                rejections.append(exc)
                continue
            except TypeError as exc:
                # The SDK raises TypeError when it finds no credentials, and when a keyword such
                # as `fallbacks` is newer than the installed SDK.
                if not config.has_credentials():
                    raise ConfigError(config.NO_CREDENTIALS) from exc
                rejections.append(exc)
                continue
            if rejections:
                if shape not in self._warned:
                    self._warned.add(shape)
                    logger.warning(
                        "%s accepted the request only as %s (first rejection: %s).",
                        self.settings.model,
                        shape,
                        rejections[0],
                    )
                # The refusal fallback is the one feature worth remembering as unavailable; the
                # other shapes are tried again on every call.
                self._use_fallback = False
            return response

        # Every shape was rejected, so the request itself is the problem: report the first error.
        raise rejections[0]

    def _send(self, shape: str, system: str, user: str, schema_json: dict[str, Any]) -> Any:
        settings = self.settings
        request: dict[str, Any] = {
            "model": settings.model,
            "max_tokens": settings.max_tokens,
            "messages": [{"role": "user", "content": user}],
        }
        if shape == _PLAIN_JSON:
            return self.client.messages.create(
                system=system + _JSON_ONLY + json.dumps(schema_json), **request
            )

        output_config: dict[str, Any] = {"format": {"type": "json_schema", "schema": schema_json}}
        if settings.effort:
            output_config["effort"] = settings.effort
        if shape == _WITH_FALLBACK:
            return self.client.beta.messages.create(
                system=system,
                output_config=output_config,
                betas=[REFUSAL_FALLBACK_BETA],
                fallbacks="default",
                **request,
            )
        return self.client.messages.create(system=system, output_config=output_config, **request)

    # ── response ─────────────────────────────────────────────────────────────────────────────
    def _check_stop_reason(self, response: Any) -> None:
        reason = getattr(response, "stop_reason", None)
        if reason == "refusal":
            # stop_details is informational and may be absent even on a refusal.
            details = getattr(response, "stop_details", None)
            raise LLMRefusalError(
                category=_field(details, "category") if details is not None else None,
                explanation=_field(details, "explanation") if details is not None else None,
            )
        if reason == "max_tokens":
            raise LLMTruncatedError(
                f"The response reached the {self.settings.max_tokens}-token output cap before it was "
                "complete. Raise GTM_MAX_TOKENS; the model's thinking counts toward the cap."
            )
        if reason == "model_context_window_exceeded":
            raise LLMError("The request did not fit in the model's context window.")
