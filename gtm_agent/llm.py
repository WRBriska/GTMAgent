"""Structured Claude calls for the GTM nodes.

The nodes depend on :class:`StructuredLLM`, a two-method interface. ``extract`` takes a system
prompt and a user message and returns an object validated against a Pydantic model.
``converse`` runs one turn of a conversation in which the model may call tools before it gives
that object. :class:`ClaudeLLM` implements both with the Anthropic Messages API; tests and
offline tools pass their own implementation.

What :class:`ClaudeLLM` does on each call:

- Constrains the response with structured outputs (``output_config.format``).
- Opts in to the server-side refusal fallback (beta) on models that support it, so a request
  the model's safety classifiers decline is re-run on another model in the same round trip.
  Turn it off with ``Settings.refusal_fallback`` / ``GTM_REFUSAL_FALLBACK=0``.
- Marks the prompt for the prompt cache: the fixed system prompt of every call, which is the
  same for each lead, and in a conversation everything said so far, which each further turn
  sends again. Tokens read back from the cache are billed at a fraction of the input price.
  Turn it off with ``Settings.prompt_cache`` / ``GTM_PROMPT_CACHE=0``.
- Checks ``stop_reason`` before reading the content: a refusal or a truncated response raises
  a typed error instead of surfacing as a JSON parsing failure.
- Validates the JSON against the Pydantic model, and reports token usage.

If the API rejects a request shape with a 400 (a model without the refusal fallback, or
without structured outputs), the call is retried with the next simpler shape. Sampling
parameters are never sent; current Claude models reject them.

In a conversation, the model's messages are kept exactly as they came back, thinking blocks
included, and sent back unchanged: current models check that the history they are shown is the
one they produced.
"""

from __future__ import annotations

import functools
import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence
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

# A cache breakpoint with the default lifetime of five minutes.
_CACHED = {"type": "ephemeral"}

# Request shapes, from most to least capable.
_WITH_FALLBACK = "structured outputs + refusal fallback"
_STRUCTURED = "structured outputs"
_PLAIN_JSON = "plain JSON"

_JSON_ONLY = (
    "\n\nOutput format:\n"
    "Return one JSON object and nothing else: no prose, no markdown, no code fences. "
    "It must validate against this JSON Schema:\n"
)
_JSON_AFTER_TOOLS = (
    "\n\nOutput format:\n"
    "When you have finished calling tools, give your final answer as one JSON object and nothing "
    "else: no prose, no markdown, no code fences. It must validate against this JSON Schema:\n"
)
# After a refusal fallback, the declining model's blocks of these types must not be sent back.
_NOT_ECHOED_BEFORE_FALLBACK = frozenset({"thinking", "redacted_thinking", "tool_use"})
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
    attempts: tuple[dict[str, Any], ...] = ()
    """The model attempts behind this call, each ``{"model": ..., <token counters>}``.

    One, unless a fallback model answered: then the declined attempt comes first. What a call
    cost depends on which model each attempt ran on. An implementation that leaves this empty
    is taken to have made one attempt, on :attr:`model`, with :attr:`usage`.
    """


@dataclass(frozen=True)
class ToolSpec:
    """A tool the model may call during :meth:`StructuredLLM.converse`."""

    name: str
    description: str
    """What the tool returns and when to call it. The model chooses from this text."""
    input_schema: dict[str, Any]
    """JSON Schema of the arguments. Every object in it must set ``additionalProperties: false``."""


@dataclass(frozen=True)
class ToolCall:
    """One call the model asked for."""

    id: str
    name: str
    input: dict[str, Any]


@dataclass(frozen=True)
class LLMTurn:
    """One assistant turn of a tool-using conversation: tool calls, or the final answer."""

    message: dict[str, Any]
    """The assistant message as plain JSON data. Append it to the conversation unchanged."""
    tool_calls: tuple[ToolCall, ...] = ()
    """The calls the model made this turn. Empty on the turn that answers."""
    output: dict[str, Any] | None = None
    """The final answer, validated against the requested model. ``None`` on a tool-calling turn."""
    usage: dict[str, int] = field(default_factory=dict)
    model: str = ""
    fallback_used: bool = False
    attempts: tuple[dict[str, Any], ...] = ()
    """As :attr:`LLMResult.attempts`."""


class StructuredLLM(Protocol):
    """Anything that can turn a prompt into an object matching ``schema``."""

    def extract(self, system: str, user: str, schema: type[BaseModel]) -> LLMResult:
        """Return a validated result, or raise :class:`~gtm_agent.errors.LLMError`."""
        ...

    def converse(
        self,
        system: str,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[ToolSpec],
        schema: type[BaseModel],
        *,
        allow_tools: bool = True,
    ) -> LLMTurn:
        """Run one turn of a conversation in which the model may call ``tools``.

        ``messages`` is the conversation so far, in Messages API form. The turn either asks
        for tool calls or gives the final answer as an object matching ``schema``; with
        ``allow_tools=False`` it has to answer. The caller runs the calls, appends
        ``turn.message`` and then one user message holding a ``tool_result`` block per call,
        and asks again. ``system``, ``tools`` and the earlier messages must stay the same from
        one turn of a conversation to the next.
        """
        ...


def stage_clients(
    settings: Settings, make: Callable[[Settings], StructuredLLM]
) -> tuple[StructuredLLM, StructuredLLM]:
    """Build a pipeline's two model clients with ``make``: ``(main, research)``.

    ``make`` is called with the settings each client is to read: ``settings`` for the main
    one and ``settings.for_research()`` for the research one. When the two are equal,
    research shares the main client and ``make`` is called once.
    """
    main = make(settings)
    research = settings.for_research()
    return main, (main if research == settings else make(research))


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


def _block_data(block: Any) -> dict[str, Any]:
    """One response content block as plain JSON data.

    An SDK block is dumped exactly as the SDK serializes a block that is passed back to it, so
    what is stored and re-sent is what the API returned.
    """
    if isinstance(block, BaseModel):
        return block.model_dump(
            exclude_unset=True, mode="json", by_alias=True, exclude=getattr(block, "__api_exclude__", None)
        )
    return dict(block) if isinstance(block, Mapping) else dict(vars(block))


def _echo_content(response: Any) -> list[dict[str, Any]]:
    """The content of a response, as the assistant message to send back on the next turn.

    Everything is kept as it came, thinking blocks included. The one exception is a response a
    fallback model finished: the thinking and tool-use blocks of the model that declined (those
    before the last ``fallback`` block) are left out, as the API requires, and the ``fallback``
    block stays where it was.
    """
    blocks = [_block_data(block) for block in getattr(response, "content", None) or []]
    boundary = max(
        (index for index, block in enumerate(blocks) if block.get("type") == "fallback"), default=-1
    )
    return [
        block
        for index, block in enumerate(blocks)
        if index >= boundary or block.get("type") not in _NOT_ECHOED_BEFORE_FALLBACK
    ]


def tool_calls_in(message: Mapping[str, Any]) -> tuple[ToolCall, ...]:
    """The tool calls in an assistant message, as returned in :attr:`LLMTurn.message`."""
    content = message.get("content")
    return _tool_calls(content) if isinstance(content, list) else ()


def _tool_calls(content: Sequence[Mapping[str, Any]]) -> tuple[ToolCall, ...]:
    return tuple(
        ToolCall(
            id=str(block.get("id") or ""),
            name=str(block.get("name") or ""),
            input=dict(block["input"]) if isinstance(block.get("input"), Mapping) else {},
        )
        for block in content
        if block.get("type") == "tool_use"
    )


def _tool_param(tool: ToolSpec, *, strict: bool) -> dict[str, Any]:
    param: dict[str, Any] = {
        "name": tool.name,
        "description": tool.description,
        "input_schema": tool.input_schema,
    }
    if strict:
        param["strict"] = True
    return param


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


def _read_usage(response: Any, requested: str) -> tuple[dict[str, int], bool, tuple[dict[str, Any], ...]]:
    """Return ``(usage, fallback_used, attempts)`` for a response to a request for ``requested``.

    With the refusal fallback, ``usage.iterations`` lists every attempt and the top-level
    counters cover only the one that produced the message, so the iterations are summed when
    present. A ``fallback_message`` entry means a fallback model served the response.
    ``attempts`` keeps the counters of each attempt next to the model it ran on. An entry
    names its own model; one that does not ran on the model that produced the message, or,
    for the attempt a fallback replaced, on the model that was asked.
    """
    usage = getattr(response, "usage", None)
    iterations = list(_field(usage, "iterations") or []) if usage is not None else []
    entries = iterations or ([usage] if usage is not None else [])
    served_by = str(getattr(response, "model", "") or requested)
    fallback_used = any(_field(entry, "type") == "fallback_message" for entry in iterations)
    totals = {"llm_calls": 1, **dict.fromkeys(_USAGE_KEYS, 0)}
    attempts: list[dict[str, Any]] = []
    for entry in entries:
        counts = {key: int(_field(entry, key) or 0) for key in _USAGE_KEYS}
        for key, value in counts.items():
            totals[key] += value
        declined = fallback_used and _field(entry, "type") != "fallback_message"
        model = _field(entry, "model") or (requested if declined else served_by)
        attempts.append({"model": str(model), **counts})
    return totals, fallback_used, tuple(attempts)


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
        response = self._request(system, [{"role": "user", "content": user}], json_schema_for(schema))
        self._check_stop_reason(response)
        output = validate_output(schema, _loads(_response_text(response)))
        usage, fallback_used, attempts = _read_usage(response, self.settings.model)
        return LLMResult(
            output=output,
            usage=usage,
            model=str(getattr(response, "model", "") or self.settings.model),
            fallback_used=fallback_used,
            attempts=attempts,
        )

    def converse(
        self,
        system: str,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[ToolSpec],
        schema: type[BaseModel],
        *,
        allow_tools: bool = True,
    ) -> LLMTurn:
        """Run one turn of a tool-using conversation. See :meth:`StructuredLLM.converse`.

        Tool arguments are held to each tool's schema (strict tool use) and the final answer to
        ``schema`` (structured outputs), both in the same request.
        """
        response = self._request(
            system, list(messages), json_schema_for(schema), tools=tuple(tools), allow_tools=allow_tools
        )
        self._check_stop_reason(response)
        usage, fallback_used, attempts = _read_usage(response, self.settings.model)
        content = _echo_content(response)
        calls = _tool_calls(content)
        if calls and not allow_tools:
            raise LLMOutputError("The model asked for a tool on a turn where it had to answer.")
        return LLMTurn(
            message={"role": "assistant", "content": content},
            tool_calls=calls,
            output=None if calls else validate_output(schema, _loads(_response_text(response))),
            usage=usage,
            model=str(getattr(response, "model", "") or self.settings.model),
            fallback_used=fallback_used,
            attempts=attempts,
        )

    # ── request ──────────────────────────────────────────────────────────────────────────────
    def _request(
        self,
        system: str,
        messages: list[Any],
        schema_json: dict[str, Any],
        *,
        tools: tuple[ToolSpec, ...] = (),
        allow_tools: bool = True,
    ) -> Any:
        """Send the request, stepping down to a simpler shape when the API rejects one with a 400."""
        shapes = [_STRUCTURED, _PLAIN_JSON]
        if self._use_fallback:
            shapes.insert(0, _WITH_FALLBACK)

        rejections: list[Exception] = []
        for shape in shapes:
            try:
                response = self._send(shape, system, messages, schema_json, tools, allow_tools)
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

    def _send(
        self,
        shape: str,
        system: str,
        messages: list[Any],
        schema_json: dict[str, Any],
        tools: tuple[ToolSpec, ...],
        allow_tools: bool,
    ) -> Any:
        settings = self.settings
        request: dict[str, Any] = {
            "model": settings.model,
            "max_tokens": settings.max_tokens,
            "messages": messages,
        }
        if tools:
            # Strict tool use is part of structured outputs, so the plain shape leaves it out.
            request["tools"] = [_tool_param(tool, strict=shape != _PLAIN_JSON) for tool in tools]
            if not allow_tools:
                # The tools stay declared (the history refers to them); the model may not call one.
                request["tool_choice"] = {"type": "none"}
            elif settings.prompt_cache:
                # A conversation sends everything again each turn. This caches what has been
                # said so far, so the next turn reads it back instead of paying for it in
                # full. Not on the turn that has to answer: changing tool_choice sets the
                # cached conversation aside, and nothing would read what this turn wrote.
                request["cache_control"] = _CACHED
        if shape == _PLAIN_JSON:
            instruction = _JSON_AFTER_TOOLS if tools else _JSON_ONLY
            return self.client.messages.create(
                system=self._system(system + instruction + json.dumps(schema_json)), **request
            )

        output_config: dict[str, Any] = {"format": {"type": "json_schema", "schema": schema_json}}
        if settings.effort:
            output_config["effort"] = settings.effort
        # Part of the request dict, like the rest of what is assembled here at run time: the
        # SDK's parameter types describe literal dicts, which these are not.
        request["output_config"] = output_config
        if shape == _WITH_FALLBACK:
            return self.client.beta.messages.create(
                system=self._system(system),
                betas=[REFUSAL_FALLBACK_BETA],
                fallbacks="default",
                **request,
            )
        return self.client.messages.create(system=self._system(system), **request)

    def _system(self, text: str) -> Any:
        """The system prompt as the request carries it: with a cache breakpoint at its end, or as plain text.

        A stage's system prompt does not change from lead to lead, and tools are rendered
        ahead of it, so the breakpoint covers both. A prompt shorter than the model's minimum
        for caching is simply not cached.
        """
        if not self.settings.prompt_cache:
            return text
        return [{"type": "text", "text": text, "cache_control": _CACHED}]

    # ── response ─────────────────────────────────────────────────────────────────────────────
    def _check_stop_reason(self, response: Any) -> None:
        """Raise the error for a response that stopped without a usable answer, with its usage attached."""
        error = self._stop_error(response)
        if error is not None:
            error.attempts = _read_usage(response, self.settings.model)[2]
            raise error

    def _stop_error(self, response: Any) -> LLMError | None:
        reason = getattr(response, "stop_reason", None)
        if reason == "refusal":
            # stop_details is informational and may be absent even on a refusal.
            details = getattr(response, "stop_details", None)
            return LLMRefusalError(
                category=_field(details, "category") if details is not None else None,
                explanation=_field(details, "explanation") if details is not None else None,
            )
        if reason == "max_tokens":
            return LLMTruncatedError(
                f"The response reached the {self.settings.max_tokens}-token output cap before it was "
                "complete. Raise GTM_MAX_TOKENS; the model's thinking counts toward the cap."
            )
        if reason == "model_context_window_exceeded":
            return LLMError("The request did not fit in the model's context window.")
        return None
