"""The graph state shared across all GTM nodes.

LangGraph merges each node's returned dict into this state. Most channels are
overwrite-on-write. ``log`` and ``security_events`` append, and ``usage`` sums, so every node
can contribute without clobbering earlier entries. The ``intake`` node resets all of them at
the start of a run, which is what makes a ``thread_id`` safe to reuse for another lead.
"""

from __future__ import annotations

import operator
from collections.abc import Mapping
from typing import Annotated, Any, TypedDict


def merge_usage(current: Mapping[str, int] | None, update: Mapping[str, int] | None) -> dict[str, int]:
    """Reducer for ``usage``: add the counters of ``update`` to ``current``, key by key."""
    merged = dict(current or {})
    for key, value in (update or {}).items():
        merged[key] = merged.get(key, 0) + int(value or 0)
    return merged


class GTMState(TypedDict, total=False):
    """State for the go-to-market agent.

    Keys are populated progressively as the lead moves through the pipeline.
    ``total=False`` means every key is optional — only ``lead`` must be provided
    as input.
    """

    # ── Input ────────────────────────────────────────────────────────────────
    lead: dict[str, Any]
    """The lead/account: e.g. {company, domain, contact_name, title, email, source}.

    Needs a ``company`` or a ``domain``. After ``intake`` this is the sanitized copy.
    """

    # ── Stage outputs ────────────────────────────────────────────────────────
    research: dict[str, Any]
    """Enriched account research: LLM summary + raw firmographics/signals/CRM under ``raw``."""

    qualification: dict[str, Any]
    """Qualification verdict: status, fit_score, intent_score, rationale, missing_info."""

    discovery: dict[str, Any]
    """Discovery results: captured Q&A, open_questions, summary, new_answers (last round)."""

    recommendation: dict[str, Any]
    """Next-best-action + outreach draft + talking points, after the output guard. Empty when disqualified."""

    review: dict[str, Any]
    """Human-review verdict: ``{"required": bool, "reasons": [str, ...]}``."""

    # ── Control / bookkeeping ────────────────────────────────────────────────
    stage: str
    """Name of the most recently completed pipeline stage."""

    discovery_rounds: int
    """How many discovery passes have run (bounds the discovery↔qualify loop)."""

    log: Annotated[list[str], operator.add]
    """Append-only narrative of what each node did. Lines starting ``[!]`` are security notices."""

    security_events: Annotated[list[dict[str, str]], operator.add]
    """Append-only record of injection signals: ``{stage, source, detector, detail}``."""

    usage: Annotated[dict[str, int], merge_usage]
    """Model usage summed over the run: llm_calls, input_tokens, output_tokens, cache counters."""
