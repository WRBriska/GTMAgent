"""OpenTelemetry spans for a run: one per run, per node and per discovery tool call.

The agent always opens these spans. With no tracer provider registered in the process they are
no-ops; register one (your application's own OpenTelemetry setup, or :func:`setup_tracing`) and
they are exported::

    gtm.batch                              a batch of leads, when there is one
      gtm.run                              one run of one lead, or one resumption of it
        gtm.node.intake
        gtm.node.research
          anthropic.messages.create        the Claude SDK's own span, on SDK releases that trace
        gtm.node.qualify
        gtm.node.discovery
        gtm.node.discovery_tools
          gtm.tool get_crm_history
        gtm.node.recommend
        gtm.node.guard

What the spans carry is metadata: node and tool names, the verdict and its two scores, counts,
token usage, cost, timing, and the class of an error. They carry no prompt, no lead or account
data and nothing a model wrote, so a trace backend never holds what a CRM note said. The one
exception is the thread id of a run, exported as you chose it: do not put personal data in one.

The agent's attributes are in a ``gtm.`` namespace. Its token counts are ``gtm.usage.*`` and
not ``gen_ai.usage.*``: the Claude SDK reports usage under ``gen_ai.usage.*`` on its own request
spans, and a backend that sums that attribute would otherwise count every token twice.
"""

from __future__ import annotations

import functools
import os
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any, Protocol

from langgraph.errors import GraphBubbleUp
from langgraph.types import Overwrite
from opentelemetry import trace
from opentelemetry.trace import Span, Status, StatusCode

from . import pricing
from .errors import ConfigError
from .state import GTMState

TRACER_NAME = "gtm_agent"
SERVICE_NAME = "gtm-agent"
EXPORTERS = ("console", "otlp")
ENV_VAR = "GTM_TRACING"
_ON = {"1", "true", "yes", "on"}
_OFF = {"", "0", "false", "no", "off", "none"}

RUN_SPAN = "gtm.run"
BATCH_SPAN = "gtm.batch"
_NODE_SPAN = "gtm.node."
_TOOL_SPAN = "gtm.tool "
# A tool name is text the model wrote. Only these are used as they are; anything else is "other".
_KNOWN_TOOLS = frozenset({"search_transcripts", "get_crm_history", "ask_human"})

_SDK_MISSING = (
    "Tracing needs the OpenTelemetry SDK, which is not installed. Install it with "
    '`pip install "gtm-agent[tracing]"` (from a checkout: `pip install -e ".[tracing]"`).'
)

Attributes = dict[str, "str | bool | int | float"]


def _tracer() -> trace.Tracer:
    """The agent's tracer on the provider registered right now.

    Looked up on every use, so a provider that the application registers after importing this
    package is the one the spans go to.
    """
    from . import __version__

    return trace.get_tracer(TRACER_NAME, __version__)


@contextmanager
def span(name: str, attributes: Mapping[str, Any] | None = None) -> Iterator[Span]:
    """Open a span and make it the current one.

    A failure is recorded as the class of the exception and nothing else: an error message or a
    stack trace can quote account data. LangGraph pauses a run by raising, which is not a
    failure: such a span is marked ``gtm.interrupted`` and its status is left unset.
    """
    with _tracer().start_as_current_span(
        name, attributes=_clean(attributes), record_exception=False, set_status_on_exception=False
    ) as current:
        try:
            yield current
        except GraphBubbleUp:
            current.set_attribute("gtm.interrupted", True)
            raise
        except Exception as exc:
            current.set_attribute("error.type", type(exc).__qualname__)
            current.set_status(Status(StatusCode.ERROR, type(exc).__name__))
            raise


def _clean(attributes: Mapping[str, Any] | None) -> Attributes:
    """Drop the attributes that have no value. OpenTelemetry rejects ``None``."""
    return {key: value for key, value in (attributes or {}).items() if value is not None}


# ── Nodes ────────────────────────────────────────────────────────────────────────────────────
class Node(Protocol):
    """A graph node: it takes the state, by the name LangGraph passes it under, and returns an update."""

    def __call__(self, state: GTMState) -> dict[str, Any]: ...


def traced_node(name: str, node: Node) -> Node:
    """Wrap a graph node so that each execution of it is a ``gtm.node.<name>`` span."""

    @functools.wraps(node)
    def run(state: GTMState) -> dict[str, Any]:
        with span(_NODE_SPAN + name, {"gtm.node": name}) as current:
            update = node(state)
            if current.is_recording():
                current.set_attributes(update_attributes(update))
            return update

    return run


def _plain(value: Any) -> Any:
    return value.value if isinstance(value, Overwrite) else value


def usage_attributes(usage: Any, usage_by_model: Any) -> Attributes:
    """Model calls, tokens and cost as span attributes. Empty when no model was called.

    ``gtm.usage.input_tokens`` is the whole prompt: what the API counts as input plus what it
    read from and wrote to the prompt cache.
    """
    usage = _plain(usage) or {}
    if not usage.get("llm_calls"):
        return {}
    read = int(usage.get("cache_read_input_tokens") or 0)
    written = int(usage.get("cache_creation_input_tokens") or 0)
    attributes: Attributes = {
        "gtm.usage.llm_calls": int(usage["llm_calls"]),
        "gtm.usage.input_tokens": int(usage.get("input_tokens") or 0) + read + written,
        "gtm.usage.output_tokens": int(usage.get("output_tokens") or 0),
        "gtm.usage.cache_read_tokens": read,
        "gtm.usage.cache_write_tokens": written,
    }
    cost = pricing.total_cost(_plain(usage_by_model))
    if cost.known:
        attributes["gtm.cost_usd"] = cost.usd
    return attributes


def _verdict_attributes(verdict: Any) -> Attributes:
    """The status and the two scores of a qualification. None of them is free text."""
    if not isinstance(verdict, Mapping) or not verdict.get("status"):
        return {}
    return _clean(
        {
            "gtm.status": str(verdict["status"]),
            "gtm.fit_score": verdict.get("fit_score"),
            "gtm.intent_score": verdict.get("intent_score"),
        }
    )


def update_attributes(update: Mapping[str, Any]) -> Attributes:
    """What a node's update says about the step, as span attributes."""
    attributes = usage_attributes(update.get("usage"), update.get("usage_by_model"))
    attributes.update(_verdict_attributes(update.get("qualification")))
    events = _plain(update.get("security_events"))
    if events:
        attributes["gtm.security_events"] = len(events)
    review = update.get("review")
    if isinstance(review, Mapping) and "required" in review:
        attributes["gtm.review_required"] = bool(review["required"])
    discovery = update.get("discovery")
    if isinstance(discovery, Mapping) and "new_answers" in discovery:
        attributes["gtm.discovery.new_answers"] = int(discovery["new_answers"])
    if update.get("pending_question"):
        attributes["gtm.question_pending"] = True
    return attributes


def run_attributes(state: Mapping[str, Any], *, waiting: bool) -> Attributes:
    """Where a run ended up, for its ``gtm.run`` span.

    ``waiting`` says that the run stopped to wait for a person's answer.
    """
    attributes = usage_attributes(state.get("usage"), state.get("usage_by_model"))
    attributes.update(_verdict_attributes(state.get("qualification")))
    attributes.update(
        _clean(
            {
                "gtm.stage": state.get("stage") or None,
                "gtm.discovery_rounds": int(state.get("discovery_rounds") or 0),
                "gtm.discovery_lookups": len(state.get("discovery_lookups") or []),
                "gtm.questions_asked": len(state.get("questions_asked") or []),
                "gtm.security_events": len(state.get("security_events") or []),
                "gtm.waiting_for_answer": waiting,
            }
        )
    )
    review = state.get("review")
    if isinstance(review, Mapping) and "required" in review:
        attributes["gtm.review_required"] = bool(review["required"])
    return attributes


# ── Tools ────────────────────────────────────────────────────────────────────────────────────
def tool_span(name: str) -> Any:
    """The span of one discovery tool call, ``gtm.tool <name>``."""
    known = name if name in _KNOWN_TOOLS else "other"
    return span(_TOOL_SPAN + known, {"gtm.tool.name": known})


def lookup_attributes(lookup: Mapping[str, Any]) -> Attributes:
    """What a tool call did, from its lookup record: whether it ran, and counts. No query, no question."""
    return _clean(
        {
            "gtm.tool.ok": bool(lookup.get("ok")),
            "gtm.tool.returned": lookup.get("returned"),
            "gtm.tool.on_file": lookup.get("on_file"),
            "gtm.tool.answered": lookup.get("answered"),
        }
    )


# ── Setup ────────────────────────────────────────────────────────────────────────────────────
def provider_registered() -> bool:
    """True if the process already has a tracer provider, so spans are going somewhere."""
    return not isinstance(trace.get_tracer_provider(), trace.ProxyTracerProvider)


def format_span(finished: Any) -> str:
    """One line for a finished span, for the console exporter.

    ``[trace 1f0c9a2b] gtm.node.qualify 2140 ms gtm.status=qualified ...``: the first eight
    digits of the trace id, the name, how long it took, ``ERROR`` if it failed, the attributes.
    A span is printed when it ends, so a node's line comes before the line of its run.
    """
    trace_id = f"{finished.get_span_context().trace_id:032x}"[:8]
    milliseconds = (finished.end_time - finished.start_time) / 1_000_000
    failed = " ERROR" if finished.status.status_code is StatusCode.ERROR else ""
    # The node's name is in the span's name already.
    shown = sorted(item for item in (finished.attributes or {}).items() if item[0] != "gtm.node")
    attributes = "".join(f" {key}={value}" for key, value in shown)
    return f"[trace {trace_id}] {finished.name} {milliseconds:.0f} ms{failed}{attributes}\n"


def exporter_from_env(env: Mapping[str, str] | None = None) -> str | None:
    """The exporter ``GTM_TRACING`` asks for, or ``None`` when it is unset or off.

    ``console`` or ``otlp`` name the exporter; ``1``, ``true``, ``yes`` and ``on`` mean
    ``console``. The command line reads this. A program that imports the package decides for
    itself and calls :func:`setup_tracing`, or registers its own tracer provider.
    """
    value = ((os.environ if env is None else env).get(ENV_VAR) or "").strip().lower()
    if value in _OFF:
        return None
    if value in _ON:
        return EXPORTERS[0]
    if value in EXPORTERS:
        return value
    raise ConfigError(f"{ENV_VAR} must be one of {', '.join(EXPORTERS)} or off; got {value!r}.")


def setup_tracing(exporter: str = "console") -> bool:
    """Register a tracer provider that exports the spans. Returns False if one is already registered.

    For the command line and for scripts with no OpenTelemetry setup of their own. An
    application that registers a tracer provider needs none of this: the spans go to it.

    ``console`` prints one line per finished span to standard error. ``otlp`` sends spans over
    OTLP/HTTP to the endpoint in ``OTEL_EXPORTER_OTLP_ENDPOINT`` (a local collector by default),
    with the headers in ``OTEL_EXPORTER_OTLP_HEADERS``. The service is named ``gtm-agent`` unless
    ``OTEL_SERVICE_NAME`` says otherwise.

    Raises:
        ConfigError: ``exporter`` is not one of :data:`EXPORTERS`, or the OpenTelemetry SDK (or
            the OTLP exporter) is not installed.
    """
    if exporter not in EXPORTERS:
        raise ConfigError(f"The trace exporter must be one of {', '.join(EXPORTERS)}; got {exporter!r}.")
    if provider_registered():
        return False
    try:
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import (
            BatchSpanProcessor,
            ConsoleSpanExporter,
            SimpleSpanProcessor,
        )
    except ImportError as exc:
        raise ConfigError(_SDK_MISSING) from exc

    resource = Resource.create({} if os.getenv("OTEL_SERVICE_NAME") else {"service.name": SERVICE_NAME})
    provider = TracerProvider(resource=resource)
    if exporter == "console":
        # Standard error, like the progress lines: standard output is the report.
        provider.add_span_processor(
            SimpleSpanProcessor(ConsoleSpanExporter(out=sys.stderr, formatter=format_span))
        )
    else:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        except ImportError as exc:
            raise ConfigError(_SDK_MISSING) from exc
        # Batched, and flushed when the process exits.
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    return True
