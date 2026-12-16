"""The GTM graph nodes.

Each node reads from :class:`~gtm_agent.state.GTMState`, calls the account-data tools and/or
the model, and returns a partial state update. Nodes hold no per-run state, so one
:class:`GTMNodes` (and the graph built from it) can serve many runs at once.

Research has its own model client. Distilling records into a brief is extraction, which a
small model does at a fraction of the price; the verdict, discovery and the draft stay on the
main model, and qualification reads the raw records next to the brief.

Everything a node puts in a prompt goes through :func:`gtm_agent.security.untrusted_block`,
including what earlier stages wrote: a summary distilled from poisoned notes is not more
trustworthy than the notes.

Discovery is the one stage where the model chooses what to read. It is a conversation: the
``discovery`` node takes the model's turns, and ``discovery_tools`` runs the lookups the model
asked for in between. The conversation is kept in the state, so a run can stop and continue
between any two steps of it. One of the tools asks a person: ``discovery_tools`` then
interrupts the run, and the run goes on from there once it is resumed with the answer.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from langgraph.types import Overwrite, interrupt
from pydantic import BaseModel

from . import discovery as lookups
from . import pricing, prompts, security, tracing
from .config import Settings
from .errors import LeadValidationError, LLMRefusalError
from .llm import LLMResult, LLMTurn, StructuredLLM, ToolSpec, tool_calls_in, validate_output
from .schemas import DiscoveryResult, Qualification, Recommendation, ResearchBrief
from .state import GTMState, merge_usage
from .tools import Toolkit, ToolResult

_LOG_ACTION_WIDTH = 160
_NOTHING_ON_FILE_SUMMARY = (
    "Nothing is on file for this account beyond its current CRM record: no call transcripts and "
    "no CRM history. None of the open items could be answered from existing evidence."
)
_NO_ACCOUNT_NAME = "this account"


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
    """What one node adds to the append-only channels: log lines, security events, usage.

    ``known`` holds the security events the run already has. Discovery reads the same records
    more than once (to see what is on file, then for each lookup, then again next round), and
    what the sanitizer found in them is worth recording once.
    """

    def __init__(self, stage: str, known: Iterable[Mapping[str, str]] = ()) -> None:
        self.stage = stage
        self.log: list[str] = []
        self.events: list[dict[str, str]] = []
        self.usage: dict[str, int] = {}
        self.by_model: dict[str, dict[str, Any]] = {}
        self._known = [dict(event) for event in known]

    def sanitized(self, source: str, flags: list[str]) -> None:
        """Record what the sanitizer changed in ``source``, unless the run already has it on record."""
        events = [
            event
            for event in security.sanitizer_events(self.stage, source, flags)
            if event not in self._known and event not in self.events
        ]
        if not events:
            return
        self.events.extend(events)
        found = [event["detail"] for event in events]
        if security.REVIEW_FLAGS.intersection(found):
            self.log.append(f"[!] Sanitized suspicious content in {source}: {', '.join(found)}.")
        else:
            self.log.append(f"Cleaned up {source}: {', '.join(found)}.")

    def tool(self, result: ToolResult) -> ToolResult:
        self.sanitized(result.source, result.flags)
        return result

    def spent(self, usage: Mapping[str, int], attempts: Iterable[Mapping[str, Any]]) -> None:
        """Add one model call: its summed ``usage``, and each of its ``attempts`` under its model."""
        self.usage = merge_usage(self.usage, usage)
        for attempt in attempts:
            model, entry = pricing.attempt_record(attempt)
            self.by_model = pricing.merge_usage_by_model(self.by_model, {model: entry})

    def update(self, headline: str | None = None) -> dict[str, Any]:
        """The node's contribution to ``log``, ``security_events``, ``usage`` and ``usage_by_model``."""
        log = [headline, *self.log] if headline else list(self.log)
        return {
            "log": log,
            "security_events": self.events,
            "usage": self.usage,
            "usage_by_model": self.by_model,
        }


class GTMNodes:
    """The pipeline's nodes and routers, bound to one configuration."""

    def __init__(
        self,
        settings: Settings,
        toolkit: Toolkit,
        llm: StructuredLLM,
        research_llm: StructuredLLM | None = None,
    ) -> None:
        self.settings = settings
        self.toolkit = toolkit
        self.llm = llm
        # The research step's client. The same object as ``llm`` when one model does everything.
        self.research_llm = research_llm if research_llm is not None else llm
        self._research_system = prompts.research_system()
        self._qualify_system = prompts.qualify_system(settings.icp)
        self._discovery_system = prompts.discovery_system()
        self._recommend_system = prompts.recommend_system(settings.icp, settings.allowed_link_domains)

    def _ask(
        self,
        notes: _Notes,
        system: str,
        user: str,
        schema: type[BaseModel],
        *,
        llm: StructuredLLM | None = None,
    ) -> dict[str, Any]:
        """Run one model call and return its output without ``manipulation_attempts``.

        The attempts the model reported become security events. The output is validated here as
        well as in the model client, so the nodes can rely on its shape whichever
        :class:`~gtm_agent.llm.StructuredLLM` was injected. ``llm`` is the client to ask; the
        main one unless given.
        """
        result = (llm if llm is not None else self.llm).extract(system, user, schema)
        output = self._accept(notes, schema, result.output)
        self._account(notes, result)
        return output

    def _research_brief(self, notes: _Notes, user: str) -> dict[str, Any]:
        """Ask the research model for the brief, and the main model if the research model declines.

        The API re-runs a declined request on another model only for some models, and a small
        research model may not be one of them. Account notes are outside text and can trip a
        safety classifier, so without this a run could fail at its first step on an account
        the main model would have handled. What the declined call used is still counted.
        """
        if self.research_llm is self.llm:
            return self._ask(notes, self._research_system, user, ResearchBrief)
        try:
            return self._ask(notes, self._research_system, user, ResearchBrief, llm=self.research_llm)
        except LLMRefusalError as declined:
            notes.spent(pricing.call_usage(declined.attempts), declined.attempts)
            notes.log.append(
                "The research model declined the request; the main model answered instead (refusal fallback)."
            )
            return self._ask(notes, self._research_system, user, ResearchBrief)

    def _converse(
        self,
        notes: _Notes,
        system: str,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[ToolSpec],
        schema: type[BaseModel],
        *,
        allow_tools: bool,
    ) -> tuple[LLMTurn, dict[str, Any] | None]:
        """Run one turn of a tool-using conversation.

        Returns the turn and, when the model answered instead of calling a tool, its output
        handled as :meth:`_ask` handles one.
        """
        turn = self.llm.converse(system, messages, tools, schema, allow_tools=allow_tools)
        output = None if turn.tool_calls else self._accept(notes, schema, turn.output)
        self._account(notes, turn)
        return turn, output

    @staticmethod
    def _accept(notes: _Notes, schema: type[BaseModel], raw: Any) -> dict[str, Any]:
        """Validate a stage output and move the attempts the model reported into the security events."""
        output = validate_output(schema, raw)
        reported = security.model_events(notes.stage, output.pop("manipulation_attempts", None))
        if reported:
            notes.events.extend(reported)
            notes.log.append(
                f"[!] Model reported {len(reported)} manipulation attempt(s) in the {notes.stage} inputs."
            )
        return output

    @staticmethod
    def _account(notes: _Notes, result: LLMResult | LLMTurn) -> None:
        """Add a model call's usage to the node's notes, and say so if a fallback model answered."""
        if result.fallback_used:
            notes.log.append(
                f"The primary model declined the {notes.stage} request; "
                f"{result.model or 'a fallback model'} answered instead (refusal fallback)."
            )
        # A client that does not list its attempts made one, on the model it names.
        attempts = getattr(result, "attempts", None) or ({"model": result.model, **result.usage},)
        notes.spent(result.usage, attempts)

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
            "ask_human": bool(state.get("ask_human")),
            "research": {},
            "qualification": {},
            "discovery": {},
            "recommendation": {},
            "review": {},
            "discovery_rounds": 0,
            "discovery_messages": [],
            "discovery_toolset": [],
            "pending_question": "",
            "stage": "intake",
            # Overwrite bypasses the append/sum reducers, so a reused thread starts clean.
            "log": Overwrite(notes.log),
            "security_events": Overwrite(notes.events),
            "discovery_lookups": Overwrite([]),
            "questions_asked": Overwrite([]),
            "usage": Overwrite({}),
            "usage_by_model": Overwrite({}),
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
        brief = self._research_brief(notes, user)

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
        """Take the model's next turn in the discovery conversation.

        The first turn of a round opens the conversation: it checks what is on file for the
        account, offers the tools that have something to return, and shows the model the open
        items. Each turn then either asks for lookups, which ``discovery_tools`` runs before
        the model's next turn, or reports what was captured, which ends the round. With nothing
        on file and nobody to ask there is nothing to do, and the round ends without a model
        call.
        """
        notes = _Notes("discovery", state.get("security_events", []))
        missing = list(state.get("qualification", {}).get("missing_info", []))
        prior = list(state.get("discovery", {}).get("captured", []))
        rounds = state.get("discovery_rounds", 0) + 1
        messages = list(state.get("discovery_messages") or [])
        offered = list(state.get("discovery_toolset") or [])

        if not messages:
            offered, opening = self._open_discovery(notes, state, missing, prior)
            if not offered:
                nothing = {"captured": [], "open_questions": missing, "summary": _NOTHING_ON_FILE_SUMMARY}
                headline = (
                    f"Discovery round {rounds}: nothing on file to look through; "
                    f"{len(missing)} item(s) still open."
                )
                return self._close_discovery(notes, rounds, prior, nothing, headline)
            messages = [{"role": "user", "content": opening}]

        # On the last turn the round allows, the model has to answer with what it has.
        allow_tools = lookups.turns_taken(messages) + 1 < lookups.MAX_TURNS
        turn, result = self._converse(
            notes,
            self._discovery_system,
            messages,
            lookups.specs(offered),
            DiscoveryResult,
            allow_tools=allow_tools,
        )
        messages.append(turn.message)
        if result is None:
            # A question for a person is put in the state as well, so that a run which stops to
            # wait for the answer says what it is waiting for.
            ask = lookups.question_to_ask(turn.tool_calls, offered, self._questions_left(state))
            return {
                "discovery_messages": messages,
                "discovery_toolset": offered,
                "pending_question": lookups.question_of(ask) if ask is not None else "",
                "stage": "discovery",
                **notes.update(),
            }
        return self._close_discovery(notes, rounds, prior, result)

    def _questions_left(self, state: GTMState) -> int:
        """How many more questions this run may put to a person. Zero in a run that may not ask."""
        if not state.get("ask_human"):
            return 0
        return max(0, self.settings.max_human_questions - len(state.get("questions_asked") or []))

    def _open_discovery(
        self, notes: _Notes, state: GTMState, missing: list[Any], prior: list[dict[str, Any]]
    ) -> tuple[list[str], str]:
        """See what is on file for the account. Returns the tools to offer and the opening message.

        Both sources are read here whichever tools the model goes on to call, so what the
        sanitizer finds in them is on record either way.
        """
        ident = _identifier(state["lead"])
        transcripts = notes.tool(self.toolkit.get_call_transcripts(ident))
        history = notes.tool(self.toolkit.get_crm_history(ident))
        on_file = {
            "call_transcript_passages": len(transcripts.data),
            "crm_history_entries": history.data["entries_on_file"],
        }
        offered = lookups.tools_on_offer(
            passages=on_file["call_transcript_passages"],
            history_entries=on_file["crm_history_entries"],
            ask_human=self._questions_left(state) > 0,
        )
        opening = (
            lookups.TASK
            + "\n\n"
            + _fence(
                ("open_items_from_qualification", missing),
                ("research_summary", _summary(state.get("research", {}))),
                ("already_captured_answers", prior),
                ("on_file_for_this_account", on_file),
                *_already_reported(state),
            )
        )
        return offered, opening

    @staticmethod
    def _close_discovery(
        notes: _Notes,
        rounds: int,
        prior: list[dict[str, Any]],
        result: Mapping[str, Any],
        headline: str | None = None,
    ) -> dict[str, Any]:
        """End a discovery round: merge what it captured and clear the conversation."""
        merged, added = _merge_answers(prior, list(result["captured"]))
        discovery = {
            "captured": merged,
            "open_questions": list(result["open_questions"]),
            "summary": result["summary"],
            "new_answers": added,
        }
        headline = headline or (
            f"Discovery round {rounds}: captured {added} new answer(s), "
            f"{len(discovery['open_questions'])} still open."
        )
        return {
            "discovery": discovery,
            "discovery_rounds": rounds,
            "discovery_messages": [],
            "discovery_toolset": [],
            "stage": "discovery",
            **notes.update(headline),
        }

    def discovery_tools(self, state: GTMState) -> dict[str, Any]:
        """Run the tool calls of the model's last turn and hand it the results.

        Every call gets a result, in one message, so the conversation stays well formed
        whatever the model asked for: a call that cannot be run comes back as an error it can
        read.

        A question for a person interrupts the run here, before anything is looked up. When the
        run is resumed with the answer this node starts over, the interrupt returns the answer,
        and the lookups of the same turn run then, once.
        """
        notes = _Notes("discovery", state.get("security_events", []))
        messages = list(state.get("discovery_messages") or [])
        offered = list(state.get("discovery_toolset") or [])
        lead = state["lead"]
        ident = _identifier(lead)
        rounds = state.get("discovery_rounds", 0) + 1
        calls = tool_calls_in(messages[-1]) if messages else ()

        left = self._questions_left(state)
        ask = lookups.question_to_ask(calls, offered, left)
        reply = None
        if ask is not None:
            account = lead.get("company") or lead.get("domain") or _NO_ACCOUNT_NAME
            reply = interrupt({"question": lookups.question_of(ask), "account": str(account)})

        results: list[dict[str, Any]] = []
        records: list[dict[str, Any]] = []
        exchanges: list[dict[str, Any]] = []
        for call in calls:
            with tracing.tool_span(call.name) as tool_span:
                if call is ask:
                    outcome = lookups.asked(call, reply)
                elif call.name == lookups.ASK_HUMAN and lookups.ASK_HUMAN in offered:
                    # With one question asked in this turn, the run has one fewer left for the others.
                    outcome = lookups.unasked(call, left - (1 if ask is not None else 0))
                else:
                    outcome = lookups.run_tool(self.toolkit, ident, call, offered)
                tool_span.set_attributes(tracing.lookup_attributes(outcome.lookup))
            if outcome.result is not None:
                notes.tool(outcome.result)
            notes.log.append(f"Discovery {outcome.log}")
            results.append(lookups.result_block(call, outcome))
            records.append({"round": rounds, **outcome.lookup})
            if outcome.exchange is not None:
                exchanges.append({"round": rounds, **outcome.exchange})
        messages.append({"role": "user", "content": results})
        return {
            "discovery_messages": messages,
            "discovery_lookups": records,
            "questions_asked": exchanges,
            "pending_question": "",
            **notes.update(),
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
        """Run the lookups the model asked for, or leave the round when it has reported.

        After a round, re-qualify only if it learned something: the same evidence gives the
        same verdict.
        """
        if state.get("discovery_messages"):
            return "discovery_tools"
        return "qualify" if state.get("discovery", {}).get("new_answers", 0) > 0 else "recommend"
