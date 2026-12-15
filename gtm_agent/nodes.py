"""The GTM graph nodes.

Each node reads from :class:`~gtm_agent.state.GTMState`, calls the account-data tools and/or
the model, and returns a partial state update. Nodes hold no per-run state, so one
:class:`GTMNodes` (and the graph built from it) can serve many runs at once.

Everything a node puts in a prompt goes through :func:`gtm_agent.security.untrusted_block`,
including what earlier stages wrote: a summary distilled from poisoned notes is not more
trustworthy than the notes.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from langgraph.types import Overwrite
from pydantic import BaseModel

from . import prompts, security
from .config import Settings
from .errors import LeadValidationError
from .llm import StructuredLLM, validate_output
from .schemas import DiscoveryResult, Qualification, Recommendation, ResearchBrief
from .state import GTMState, merge_usage
from .tools import Toolkit, ToolResult

_LOG_ACTION_WIDTH = 160
_NO_TRANSCRIPTS_SUMMARY = (
    "No call transcripts are on file for this account, so none of the open items could be "
    "answered from existing evidence."
)


def _identifier(lead: Mapping[str, Any]) -> str:
    """The provider lookup key: the lead's domain if it has one, else its company name."""
    return str(lead.get("domain") or lead.get("company") or "").strip()


def _summary(research: Mapping[str, Any]) -> dict[str, Any]:
    """The model-written part of the research, without the raw provider data."""
    return {key: value for key, value in research.items() if key != "raw"}


def _fence(*blocks: tuple[str, Any]) -> str:
    return "\n\n".join(security.untrusted_block(label, payload) for label, payload in blocks)


def _already_reported(state: Mapping[str, Any]) -> list[tuple[str, Any]]:
    """The block listing the manipulation attempts earlier stages reported, if there are any.

    The security directive tells each stage to report only what this block does not cover.
    """
    reports = security.reported_attempts(state.get("security_events", []))
    return [(prompts.ALREADY_REPORTED_LABEL, reports)] if reports else []


def _shorten(text: Any, width: int) -> str:
    """Collapse ``text`` to one line of at most ``width`` characters."""
    flat = " ".join(str(text).split())
    return flat if len(flat) <= width else flat[: width - 1].rstrip() + "…"


def _question_key(question: Any) -> str:
    """Normalize a discovery question so rewordings in case, spacing or punctuation match."""
    return re.sub(r"[^a-z0-9]+", " ", str(question).lower()).strip()


def _merge_answers(
    prior: list[dict[str, Any]], captured: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], int]:
    """Append answers to questions not already captured. Returns ``(merged, number_added)``."""
    seen = {_question_key(item.get("question", "")) for item in prior}
    merged = list(prior)
    for item in captured:
        key = _question_key(item.get("question", ""))
        if key and key not in seen:
            seen.add(key)
            merged.append(item)
    return merged, len(merged) - len(prior)


class _Notes:
    """What one node adds to the append-only channels: log lines, security events, usage."""

    def __init__(self, stage: str) -> None:
        self.stage = stage
        self.log: list[str] = []
        self.events: list[dict[str, str]] = []
        self.usage: dict[str, int] = {}

    def sanitized(self, source: str, flags: list[str]) -> None:
        """Record what the sanitizer changed in ``source``."""
        if not flags:
            return
        self.events.extend(security.sanitizer_events(self.stage, source, flags))
        if security.REVIEW_FLAGS.intersection(flags):
            self.log.append(f"[!] Sanitized suspicious content in {source}: {', '.join(flags)}.")
        else:
            self.log.append(f"Cleaned up {source}: {', '.join(flags)}.")

    def tool(self, result: ToolResult) -> ToolResult:
        self.sanitized(result.source, result.flags)
        return result

    def update(self, headline: str | None = None) -> dict[str, Any]:
        """The node's contribution to ``log``, ``security_events`` and ``usage``."""
        log = [headline, *self.log] if headline else list(self.log)
        return {"log": log, "security_events": self.events, "usage": self.usage}


class GTMNodes:
    """The pipeline's nodes and routers, bound to one configuration."""

    def __init__(self, settings: Settings, toolkit: Toolkit, llm: StructuredLLM) -> None:
        self.settings = settings
        self.toolkit = toolkit
        self.llm = llm
        self._research_system = prompts.research_system()
        self._qualify_system = prompts.qualify_system(settings.icp)
        self._discovery_system = prompts.discovery_system()
        self._recommend_system = prompts.recommend_system(settings.icp, settings.allowed_link_domains)

    def _ask(self, notes: _Notes, system: str, user: str, schema: type[BaseModel]) -> dict[str, Any]:
        """Run one model call and return its output without ``manipulation_attempts``.

        The attempts the model reported become security events. The output is validated here as
        well as in the model client, so the nodes can rely on its shape whichever
        :class:`~gtm_agent.llm.StructuredLLM` was injected.
        """
        result = self.llm.extract(system, user, schema)
        output = validate_output(schema, result.output)
        reported = security.model_events(notes.stage, output.pop("manipulation_attempts", None))
        if reported:
            notes.events.extend(reported)
            notes.log.append(
                f"[!] Model reported {len(reported)} manipulation attempt(s) in the {notes.stage} inputs."
            )
        if result.fallback_used:
            notes.log.append(
                f"The primary model declined the {notes.stage} request; "
                f"{result.model or 'a fallback model'} answered instead (refusal fallback)."
            )
        notes.usage = merge_usage(notes.usage, result.usage)
        return output

    # ── Nodes ────────────────────────────────────────────────────────────────────────────────
    def intake(self, state: GTMState) -> dict[str, Any]:
        """Validate and sanitize the lead, and clear whatever an earlier run left on this thread."""
        raw = state.get("lead")
        if not isinstance(raw, Mapping):
            raise LeadValidationError("A lead must be a mapping with at least a 'company' or a 'domain'.")
        # The lead is outside input too (a web form, a CSV row): sanitize it before it reaches a
        # prompt and keep the cleaned copy for every later node.
        lead, flags = security.sanitize_value(
            {str(key): value for key, value in raw.items() if value is not None and value != ""}
        )
        if not _identifier(lead):
            raise LeadValidationError("A lead needs a non-empty 'company' or 'domain'.")

        notes = _Notes("intake")
        notes.sanitized("lead input", flags)
        return {
            "lead": lead,
            "research": {},
            "qualification": {},
            "discovery": {},
            "recommendation": {},
            "review": {},
            "discovery_rounds": 0,
            "stage": "intake",
            # Overwrite bypasses the append/sum reducers, so a reused thread starts clean.
            "log": Overwrite(notes.log),
            "security_events": Overwrite(notes.events),
            "usage": Overwrite({}),
        }

    def research(self, state: GTMState) -> dict[str, Any]:
        """Pull account data from the provider and distill it into a research brief."""
        lead = state["lead"]
        ident = _identifier(lead)
        notes = _Notes("research")

        firmographics = notes.tool(self.toolkit.enrich_account(ident))
        signals = notes.tool(self.toolkit.search_buying_signals(ident))
        crm = notes.tool(self.toolkit.get_crm_record(ident))

        user = "Produce the research brief from the account data below.\n\n" + _fence(
            ("lead", lead),
            (firmographics.source, firmographics.data),
            (signals.source, signals.data),
            (crm.source, crm.data),
        )
        brief = self._ask(notes, self._research_system, user, ResearchBrief)

        research = {
            **brief,
            "raw": {"firmographics": firmographics.data, "signals": signals.data, "crm": crm.data},
        }
        enriched_name = firmographics.data.get("company") if isinstance(firmographics.data, Mapping) else None
        company = lead.get("company") or enriched_name or lead.get("domain") or "the account"
        # Counts the provider's records; the brief's own list of signals can differ.
        headline = f"Researched {company}: {len(signals.data)} buying-signal record(s) on file."
        return {"research": research, "stage": "research", **notes.update(headline)}

    def qualify(self, state: GTMState) -> dict[str, Any]:
        """Score the account against the ICP, using discovery answers when there are any."""
        research = state.get("research", {})
        discovery = state.get("discovery", {})
        notes = _Notes("qualify")

        user = "Qualify this account.\n\n" + _fence(
            ("research_summary", _summary(research)),
            ("raw_account_data", research.get("raw", {})),
            ("discovery_answers", discovery.get("captured", [])),
            *_already_reported(state),
        )
        verdict = self._ask(notes, self._qualify_system, user, Qualification)

        headline = (
            f"Qualification: {verdict['status']} "
            f"(fit={verdict['fit_score']}, intent={verdict['intent_score']})."
        )
        return {"qualification": verdict, "stage": "qualify", **notes.update(headline)}

    def discovery(self, state: GTMState) -> dict[str, Any]:
        """Answer the qualifier's open questions from call transcripts."""
        notes = _Notes("discovery")
        transcripts = notes.tool(self.toolkit.get_call_transcripts(_identifier(state["lead"])))
        missing = list(state.get("qualification", {}).get("missing_info", []))
        prior = list(state.get("discovery", {}).get("captured", []))
        rounds = state.get("discovery_rounds", 0) + 1

        if not transcripts.data:
            # Nothing to search, so nothing to ask the model.
            discovery = {
                "captured": prior,
                "open_questions": missing,
                "summary": _NO_TRANSCRIPTS_SUMMARY,
                "new_answers": 0,
            }
            headline = (
                f"Discovery round {rounds}: no call transcripts on file; {len(missing)} item(s) still open."
            )
        else:
            user = "Capture every answer supported by the evidence and list what remains open.\n\n" + _fence(
                ("open_items_from_qualification", missing),
                ("research_summary", _summary(state.get("research", {}))),
                ("already_captured_answers", prior),
                (transcripts.source, transcripts.data),
                *_already_reported(state),
            )
            result = self._ask(notes, self._discovery_system, user, DiscoveryResult)
            merged, added = _merge_answers(prior, result["captured"])
            discovery = {
                "captured": merged,
                "open_questions": result["open_questions"],
                "summary": result["summary"],
                "new_answers": added,
            }
            headline = (
                f"Discovery round {rounds}: captured {added} new answer(s), "
                f"{len(discovery['open_questions'])} still open."
            )

        return {
            "discovery": discovery,
            "discovery_rounds": rounds,
            "stage": "discovery",
            **notes.update(headline),
        }

    def recommend(self, state: GTMState) -> dict[str, Any]:
        """Produce the next best action and the outreach draft."""
        notes = _Notes("recommend")
        discovery = state.get("discovery", {})

        user = "Recommend the next best action and draft the outreach.\n\n" + _fence(
            ("research_summary", _summary(state.get("research", {}))),
            ("qualification", state.get("qualification", {})),
            (
                "discovery",
                {
                    key: discovery[key]
                    for key in ("captured", "open_questions", "summary")
                    if key in discovery
                },
            ),
            ("lead_contact", state.get("lead", {})),
            *_already_reported(state),
        )
        recommendation = self._ask(notes, self._recommend_system, user, Recommendation)

        # The full action is in the recommendation; the log keeps one scannable line.
        action = _shorten(recommendation["next_best_action"], _LOG_ACTION_WIDTH)
        headline = f"Recommendation [priority={recommendation['priority']}]: {action}"
        return {"recommendation": recommendation, "stage": "recommend", **notes.update(headline)}

    def guard(self, state: GTMState) -> dict[str, Any]:
        """Check the draft's links and addresses, then decide whether a person must review the run.

        Always the last node. It leaves ``stage`` alone, so that still names the last pipeline
        stage: ``recommend``, or ``qualify`` for a disqualified account.
        """
        notes = _Notes("guard")
        update: dict[str, Any] = {}

        recommendation = state.get("recommendation") or {}
        if recommendation:
            # The lead's own address is the one the outreach goes to, so it may appear in the draft.
            clean, findings = security.review_outreach(
                recommendation,
                allowed_domains=self.settings.allowed_link_domains,
                allowed_emails=[state.get("lead", {}).get("email", "")],
            )
            if findings:
                update["recommendation"] = clean
                notes.events.extend(security.guard_events("guard", findings))
                notes.log.append(
                    f"[!] Output guard removed {len(findings)} unapproved link(s) or address(es) "
                    "from the draft."
                )

        review = security.build_review([*state.get("security_events", []), *notes.events])
        if review["required"]:
            notes.log.append(f"[!] Human review required: {len(review['reasons'])} reason(s).")
        return {**update, "review": review, **notes.update()}

    # ── Routers ──────────────────────────────────────────────────────────────────────────────
    def route_after_qualify(self, state: GTMState) -> str:
        """Where to go once the account has a verdict."""
        status = state.get("qualification", {}).get("status", "needs_discovery")
        if status == "disqualified":
            return "guard"
        if status == "qualified":
            return "recommend"
        # needs_discovery, unless the discovery budget is spent.
        if state.get("discovery_rounds", 0) >= self.settings.max_discovery_rounds:
            return "recommend"
        return "discovery"

    def route_after_discovery(self, state: GTMState) -> str:
        """Re-qualify only if discovery learned something; the same evidence gives the same verdict."""
        return "qualify" if state.get("discovery", {}).get("new_answers", 0) > 0 else "recommend"
