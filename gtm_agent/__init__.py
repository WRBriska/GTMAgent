"""
Go To Market (GTM) Agent — a self-contained LangGraph + Claude agent.

A go-to-market workflow built as a LangGraph ``StateGraph``:

    intake → research → qualify → (discovery ↔ qualify loop) → recommend → guard

Given a lead it researches the account, scores it against an ideal customer profile, closes
information gaps, and drafts the next best action. Closing the gaps is the agentic step: the
model chooses among tools that search the call transcripts, pull older CRM history, or put a
question to a person (a LangGraph interrupt). Account data is untrusted input throughout: it
is sanitized, fenced, and the drafted outreach is checked before a run is reported as safe
to act on.

The external systems (CRM, firmographic enrichment, buying-signal feeds, call transcripts)
are mocked in :mod:`gtm_agent.mock_data`, so the graph runs anywhere with Anthropic
credentials. Implement :class:`AccountDataProvider` to connect real ones.

Typical use::

    from gtm_agent import run_gtm_agent

    state = run_gtm_agent({"company": "Northwind Logistics", "contact_name": "Jordan Rivera"})
    print(state["qualification"]["status"], state["review"]["required"])
"""

from .batch import BatchResult, load_leads, rank_results, run_batch
from .config import Settings
from .errors import GTMAgentError
from .graph import build_graph, resume_gtm_agent, run_gtm_agent
from .llm import ClaudeLLM, LLMResult, LLMTurn, StructuredLLM, ToolCall, ToolSpec
from .state import GTMState
from .tools import AccountDataProvider, CRMHistoryProvider, MockProvider
from .tracing import setup_tracing

__version__ = "0.3.0"

__all__ = [
    "AccountDataProvider",
    "BatchResult",
    "CRMHistoryProvider",
    "ClaudeLLM",
    "GTMAgentError",
    "GTMState",
    "LLMResult",
    "LLMTurn",
    "MockProvider",
    "Settings",
    "StructuredLLM",
    "ToolCall",
    "ToolSpec",
    "__version__",
    "build_graph",
    "load_leads",
    "rank_results",
    "resume_gtm_agent",
    "run_batch",
    "run_gtm_agent",
    "setup_tracing",
]
