"""Test doubles: a scripted model, a scripted Anthropic client, and canned stage outputs.

Nothing here touches the network. ``FakeLLM`` stands in for the model at the
``StructuredLLM`` seam the nodes use; ``FakeClient`` stands in for the Anthropic SDK client
underneath ``ClaudeLLM``.
"""

from __future__ import annotations

import copy
import json
import threading
from types import SimpleNamespace
from typing import Any

import anthropic
from pydantic import BaseModel

from gtm_agent.llm import LLMResult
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


class FakeLLM:
    """A ``StructuredLLM`` that answers from a script instead of calling a model.

    ``script`` maps an output model to one answer, or to a list of answers used in order (the
    last one repeats). An answer may be a dict, an exception to raise, or a callable taking
    the user prompt and returning either. Models not in the script get a default answer.
    """

    def __init__(
        self, script: dict[type[BaseModel], Any] | None = None, *, fallback_used: bool = False
    ) -> None:
        self.script = {
            schema: (list(answers) if isinstance(answers, list) else [answers])
            for schema, answers in (script or {}).items()
        }
        self.fallback_used = fallback_used
        self.calls: list[SimpleNamespace] = []
        self._lock = threading.Lock()

    def extract(self, system: str, user: str, schema: type[BaseModel]) -> LLMResult:
        with self._lock:
            self.calls.append(SimpleNamespace(system=system, user=user, schema=schema))
            queue = self.script.get(schema)
            if queue is None:
                answer = DEFAULTS[schema]
            elif len(queue) > 1:
                answer = queue.pop(0)
            else:
                answer = queue[0]
        if callable(answer):
            answer = answer(user)
        if isinstance(answer, BaseException):
            raise answer
        return LLMResult(
            output=copy.deepcopy(answer),
            usage=dict(USAGE_PER_CALL),
            model="fake-model",
            fallback_used=self.fallback_used,
        )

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


def api_error(error_type: type[anthropic.APIStatusError], status: int, text: str = "request failed") -> Any:
    """Build one of the SDK's HTTP status errors without making a request."""
    request = _httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    return error_type(text, response=_httpx.Response(status, request=request), body=None)


def bad_request(text: str = "invalid request") -> anthropic.BadRequestError:
    return api_error(anthropic.BadRequestError, 400, text)


def timeout_error() -> anthropic.APITimeoutError:
    """Build the SDK's timeout error without making a request."""
    return anthropic.APITimeoutError(request=_httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
