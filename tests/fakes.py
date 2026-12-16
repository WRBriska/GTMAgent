"""Test doubles: a scripted model, a scripted Anthropic client, and canned stage outputs.

Nothing here touches the network. ``FakeLLM`` stands in for the model at the
``StructuredLLM`` seam the nodes use; ``FakeClient`` stands in for the Anthropic SDK client
underneath ``ClaudeLLM``.
"""

from __future__ import annotations

import copy
import itertools
import json
import threading
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import anthropic
from pydantic import BaseModel

from gtm_agent.llm import LLMResult, LLMTurn, ToolCall, ToolSpec
from gtm_agent.schemas import DiscoveryResult, Qualification, Recommendation, ResearchBrief

try:  # the SDK's HTTP library, needed to build its error types
    import httpx2 as _httpx
except ImportError:  # pragma: no cover - older SDKs
    import httpx as _httpx


# ── Canned stage outputs ─────────────────────────────────────────────────────────────────────
def research(**overrides: Any) -> dict[str, Any]:
    return {
        "manipulation_attempts": [],
        "company_overview": "A mid-market logistics company.",
        "industry": "Logistics",
        "estimated_size": "2,400 employees, $480M revenue",
        "buying_signals": ["Hiring RevOps roles"],
        "icp_fit_notes": "Strong fit.",
        "key_people": ["CFO (budget owner)"],
        **overrides,
    }


def qualification(
    status: str = "qualified", fit: Any = 85, intent: Any = 80, **overrides: Any
) -> dict[str, Any]:
    return {
        "manipulation_attempts": [],
        "status": status,
        "fit_score": fit,
        "intent_score": intent,
        "rationale": f"Judged {status}.",
        "missing_info": [],
        **overrides,
    }


def discovery(captured: Any = (), open_questions: Any = (), **overrides: Any) -> dict[str, Any]:
    return {
        "manipulation_attempts": [],
        "captured": [{"question": question, "answer": answer} for question, answer in captured],
        "open_questions": list(open_questions),
        "summary": "Discovery summary.",
        **overrides,
    }


def recommendation(**overrides: Any) -> dict[str, Any]:
    return {
        "manipulation_attempts": [],
        "next_best_action": "Book a scoping call with the CFO.",
        "priority": "high",
        "outreach_channel": "email",
        "outreach_subject": "Order-to-cash before peak season",
        "outreach_body": "Hi Jordan,\nShall we find 30 minutes? [scheduling link]",
        "talking_points": ["Budget is approved", "Q4 deadline"],
        **overrides,
    }


DEFAULTS: dict[type[BaseModel], dict[str, Any]] = {
    ResearchBrief: research(),
    Qualification: qualification(),
    DiscoveryResult: discovery(),
    Recommendation: recommendation(),
}

USAGE_PER_CALL = {"llm_calls": 1, "input_tokens": 100, "output_tokens": 20}

# What the scripted model asks each data tool for when a test does not script its tool calls.
AUTO_CALLS: dict[str, dict[str, Any]] = {
    "search_transcripts": {"query": "budget owner decision timeline"},
    "get_crm_history": {"limit": 10},
}


class ToolTurn:
    """A scripted turn in which the model calls tools instead of answering."""

    def __init__(self, *items: tuple[str, dict[str, Any]]) -> None:
        self.items = [(name, dict(arguments)) for name, arguments in items]


def tool_turn(*items: tuple[str, dict[str, Any]]) -> ToolTurn:
    """``tool_turn(("search_transcripts", {"query": "budget"}), ("get_crm_history", {"limit": 5}))``."""
    return ToolTurn(*items)


def shown_to_model(messages: Sequence[Mapping[str, Any]]) -> str:
    """Everything the pipeline has put in front of the model in a conversation, as one string.

    That is the opening message and every tool result. The model's own turns are left out.
    """
    parts: list[str] = []
    for item in messages:
        if item.get("role") != "user":
            continue
        content = item.get("content")
        if isinstance(content, str):
            parts.append(content)
            continue
        for block in content or []:
            if block.get("type") == "text":
                parts.append(str(block.get("text", "")))
            elif block.get("type") == "tool_result":
                parts.append(str(block.get("content", "")))
    return "\n\n".join(parts)


class FakeLLM:
    """A ``StructuredLLM`` that answers from a script instead of calling a model.

    ``script`` maps an output model to one answer, or to a list of answers used in order (the
    last one repeats). An answer may be a dict, an exception to raise, or a callable taking
    the user prompt and returning either. Models not in the script get a default answer.

    In a tool-using conversation an answer may also be a :func:`tool_turn`, in which the model
    calls tools. Unless a test scripts such turns itself (or passes ``auto_tools=False``), the
    model opens every conversation by calling each data tool on offer once and gives its
    scripted answer on the next turn, which is roughly what the real model does and puts the
    evidence in front of the "model". Each recorded call of a conversation turn also has the
    ``messages`` it was sent, the names of the ``tools`` declared and ``allow_tools``; its
    ``user`` is everything the pipeline had shown the model by then (:func:`shown_to_model`).

    ``model`` is the id the answers claim to come from. The default has no list price, so a
    test of costs names a real one.
    """

    def __init__(
        self,
        script: dict[type[BaseModel], Any] | None = None,
        *,
        fallback_used: bool = False,
        auto_tools: bool = True,
        model: str = "fake-model",
    ) -> None:
        self.script = {
            schema: (list(answers) if isinstance(answers, list) else [answers])
            for schema, answers in (script or {}).items()
        }
        self.fallback_used = fallback_used
        self.model = model
        self.auto_tools = auto_tools and not any(
            isinstance(answer, ToolTurn) for answers in self.script.values() for answer in answers
        )
        self.calls: list[SimpleNamespace] = []
        self._lock = threading.Lock()
        self._ids = itertools.count(1)

    def _next(self, schema: type[BaseModel], *, answers_only: bool = False) -> Any:
        """The next scripted answer for ``schema``. The caller holds the lock.

        With ``answers_only`` the scripted tool turns at the head of the queue are passed over:
        the model was told to answer, so it does.
        """
        queue = self.script.get(schema)
        while queue and answers_only and isinstance(queue[0], ToolTurn):
            if len(queue) == 1:
                return DEFAULTS[schema]
            queue.pop(0)
        if not queue:
            return DEFAULTS[schema]
        return queue.pop(0) if len(queue) > 1 else queue[0]

    def extract(self, system: str, user: str, schema: type[BaseModel]) -> LLMResult:
        with self._lock:
            self.calls.append(SimpleNamespace(system=system, user=user, schema=schema))
            answer = self._next(schema)
        if callable(answer):
            answer = answer(user)
        if isinstance(answer, BaseException):
            raise answer
        return LLMResult(
            output=copy.deepcopy(answer),
            usage=dict(USAGE_PER_CALL),
            model=self.model,
            fallback_used=self.fallback_used,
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
        user = shown_to_model(messages)
        opening = not any(item.get("role") == "assistant" for item in messages)
        on_offer = [tool.name for tool in tools]
        with self._lock:
            self.calls.append(
                SimpleNamespace(
                    system=system,
                    user=user,
                    schema=schema,
                    messages=copy.deepcopy(list(messages)),
                    tools=on_offer,
                    allow_tools=allow_tools,
                )
            )
            automatic = [name for name in on_offer if name in AUTO_CALLS]
            if self.auto_tools and opening and allow_tools and automatic:
                answer: Any = ToolTurn(*((name, AUTO_CALLS[name]) for name in automatic))
            else:
                answer = self._next(schema, answers_only=not allow_tools)
            ids = (
                [f"toolu_{next(self._ids):04d}" for _ in answer.items] if isinstance(answer, ToolTurn) else []
            )

        turn = {"usage": dict(USAGE_PER_CALL), "model": self.model, "fallback_used": self.fallback_used}
        if isinstance(answer, ToolTurn):
            requested = tuple(
                ToolCall(id=call_id, name=name, input=dict(arguments))
                for call_id, (name, arguments) in zip(ids, answer.items, strict=True)
            )
            content = [
                {"type": "tool_use", "id": call.id, "name": call.name, "input": call.input}
                for call in requested
            ]
            return LLMTurn(message={"role": "assistant", "content": content}, tool_calls=requested, **turn)

        if callable(answer):
            answer = answer(user)
        if isinstance(answer, BaseException):
            raise answer
        output = copy.deepcopy(answer)
        content = [{"type": "text", "text": json.dumps(output)}]
        return LLMTurn(message={"role": "assistant", "content": content}, output=output, **turn)

    def schemas(self) -> list[type[BaseModel]]:
        """The output models requested, in call order."""
        return [call.schema for call in self.calls]

    def calls_for(self, schema: type[BaseModel]) -> list[SimpleNamespace]:
        return [call for call in self.calls if call.schema is schema]


# ── Anthropic SDK stand-ins ──────────────────────────────────────────────────────────────────
def usage(input_tokens: int = 120, output_tokens: int = 30, **extra: Any) -> SimpleNamespace:
    return SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_read_input_tokens=extra.pop("cache_read_input_tokens", 0),
        cache_creation_input_tokens=extra.pop("cache_creation_input_tokens", 0),
        iterations=extra.pop("iterations", None),
        **extra,
    )


def message(payload: Any, *, stop_reason: str = "end_turn", **overrides: Any) -> SimpleNamespace:
    """A Messages API response whose text is ``payload`` (JSON-encoded unless already a string)."""
    text = payload if isinstance(payload, str) else json.dumps(payload)
    fields = {
        "content": [SimpleNamespace(type="text", text=text)],
        "stop_reason": stop_reason,
        "stop_details": None,
        "model": "claude-opus-5-5",
        "usage": usage(),
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def tool_use(name: str, arguments: dict[str, Any], call_id: str = "toolu_01") -> SimpleNamespace:
    """A ``tool_use`` content block."""
    return SimpleNamespace(type="tool_use", id=call_id, name=name, input=arguments)


def tool_message(*blocks: Any, **overrides: Any) -> SimpleNamespace:
    """A Messages API response in which the model calls tools."""
    return message("", content=list(blocks), stop_reason="tool_use", **overrides)


class _Endpoint:
    def __init__(self, script: Any) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if not self.script:
            raise AssertionError("The fake client received a request it had no scripted response for.")
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


class FakeClient:
    """Stands in for ``anthropic.Anthropic``: scripted responses for ``messages`` and ``beta.messages``."""

    def __init__(self, *, messages: Any = (), beta: Any = ()) -> None:
        self.messages = _Endpoint(messages)
        self.beta = SimpleNamespace(messages=_Endpoint(beta))


def api_error(
    error_type: type[anthropic.APIStatusError], status: int, text: str = "request failed", body: object = None
) -> Any:
    """Build one of the SDK's HTTP status errors without making a request."""
    request = _httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return error_type(text, response=_httpx.Response(status, request=request), body=body)


def bad_request(text: str = "invalid request") -> anthropic.BadRequestError:
    return api_error(anthropic.BadRequestError, 400, text)


def timeout_error() -> anthropic.APITimeoutError:
    """Build the SDK's timeout error without making a request."""
    return anthropic.APITimeoutError(request=_httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
