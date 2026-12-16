"""Render run results for people and programs: terminal text, Markdown and JSON.

Every renderer takes the final state returned by :func:`gtm_agent.run_gtm_agent` (or the
results of :func:`gtm_agent.run_batch`) and returns a string. Much of what they print was
written by a model reading third-party data, so the text and Markdown renderers strip
control characters, and the Markdown renderer escapes the characters that could turn that
text into a link, an image or HTML when the report is viewed.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from typing import Any

from . import pricing
from .batch import BatchResult, rank_results

_RULE = "─" * 72
# Control characters other than newline and tab: keeps terminal escape sequences out of a report.
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_MD_ESCAPE = str.maketrans(
    {"\\": "\\\\", "[": "\\[", "]": "\\]", "`": "\\`", "|": "\\|", "<": "&lt;", ">": "&gt;"}
)
_ACTION_WIDTH = 60
_NO_ANSWER = "(no answer)"


# ── Shared helpers ───────────────────────────────────────────────────────────────────────────
def company_name(state: Mapping[str, Any]) -> str:
    """The best available name for the account a state is about."""
    lead = state.get("lead") or {}
    raw = (state.get("research") or {}).get("raw") or {}
    return str(
        lead.get("company")
        or (raw.get("firmographics") or {}).get("company")
        or lead.get("domain")
        or "Unknown"
    )


def format_usage(usage: Mapping[str, Any] | None) -> str:
    """One line of model usage, or an empty string when nothing was recorded."""
    if not usage or not usage.get("llm_calls"):
        return ""
    # The API counts the part of a prompt that went through the prompt cache separately.
    # The line gives the whole prompt, so runs with and without caching compare.
    read = int(usage.get("cache_read_input_tokens") or 0)
    written = int(usage.get("cache_creation_input_tokens") or 0)
    prompt = int(usage.get("input_tokens") or 0) + read + written
    line = (
        f"{usage['llm_calls']} model call(s), "
        f"{prompt:,} input + {usage.get('output_tokens', 0):,} output tokens"
    )
    if not (read or written):
        return line
    return f"{line} (of the input, {read:,} read from the prompt cache and {written:,} written to it)"


def format_cost(
    usage_by_model: Mapping[str, Mapping[str, Any]] | None, *, leads: int = 0, not_counted: int = 0
) -> str:
    """One line on what the model calls cost, or an empty string when none were recorded.

    The figure is an estimate at list prices (:mod:`gtm_agent.pricing`). ``leads`` adds the
    average for each lead of a batch, and ``not_counted`` says how many runs failed and so
    left no usage behind.
    """
    cost = pricing.total_cost(usage_by_model)
    if not cost.known and not cost.unpriced:
        return ""
    if not cost.known:
        return f"not estimated: no list price on file for {', '.join(cost.unpriced)}"
    line = f"about {pricing.format_usd(cost.usd)} at list prices"
    if leads:
        line += f", {pricing.format_usd(cost.usd / leads)} a lead"
    if len(cost.by_model) == 1:
        line += f" ({next(iter(cost.by_model))})"
    else:
        shares = (f"{model} {pricing.format_usd(usd)}" for model, usd in cost.by_model.items())
        line += f" ({', '.join(shares)})"
    if cost.unpriced:
        line += f"; not counting {', '.join(cost.unpriced)} (no price on file)"
    if not_counted:
        line += f"; {not_counted} failed run(s) not counted"
    return line


def _lead_cost(state: Mapping[str, Any]) -> str:
    """What one lead of a batch cost, for a table cell."""
    cost = pricing.total_cost(state.get("usage_by_model"))
    return pricing.format_usd(cost.usd) if cost.known else "-"


def summarize(state: Mapping[str, Any]) -> str:
    """One line on where a run ended up: verdict, scores, priority, and whether it needs review."""
    qualification = state.get("qualification") or {}
    recommendation = state.get("recommendation") or {}
    parts = [
        f"{qualification.get('status', 'no verdict')} "
        f"(fit {qualification.get('fit_score', '?')}, intent {qualification.get('intent_score', '?')})"
    ]
    if recommendation.get("priority"):
        parts.append(f"priority {recommendation['priority']}")
    if state.get("pending_question"):
        parts.append("WAITING FOR AN ANSWER")
    if (state.get("review") or {}).get("required"):
        parts.append("REVIEW REQUIRED")
    return ", ".join(parts)


def _sum_usage(results: Iterable[BatchResult]) -> dict[str, int]:
    totals: dict[str, int] = {}
    for result in results:
        for key, value in ((result.state or {}).get("usage") or {}).items():
            totals[key] = totals.get(key, 0) + int(value or 0)
    return totals


def _sum_usage_by_model(results: Iterable[BatchResult]) -> dict[str, dict[str, Any]]:
    totals: dict[str, dict[str, Any]] = {}
    for result in results:
        totals = pricing.merge_usage_by_model(totals, (result.state or {}).get("usage_by_model"))
    return totals


def _batch_cost(ranked: list[BatchResult]) -> str:
    """The cost line of a batch: the total, and the average over the leads that finished."""
    finished = sum(1 for result in ranked if result.ok)
    return format_cost(_sum_usage_by_model(ranked), leads=finished, not_counted=len(ranked) - finished)


def _batch_headline(results: list[BatchResult]) -> str:
    succeeded = sum(1 for result in results if result.ok)
    review = sum(
        1 for result in results if result.ok and ((result.state or {}).get("review") or {}).get("required")
    )
    headline = f"{len(results)} lead(s): {succeeded} succeeded, {len(results) - succeeded} failed"
    return f"{headline}, {review} flagged for human review" if review else headline


def _shorten(text: Any, width: int) -> str:
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= width else flat[: width - 1].rstrip() + "…"


def _result_name(result: BatchResult) -> str:
    if result.state:
        return company_name(result.state)
    return str(result.lead.get("company") or result.lead.get("domain") or f"lead #{result.index + 1}")


# ── Terminal text ────────────────────────────────────────────────────────────────────────────
def render_text(state: Mapping[str, Any]) -> str:
    """The full report for one run, for a terminal."""
    research = state.get("research") or {}
    qual = state.get("qualification") or {}
    disc = state.get("discovery") or {}
    rec = state.get("recommendation") or {}
    review = state.get("review") or {}
    asked = state.get("questions_asked") or []
    pending = state.get("pending_question")

    out = ["", _RULE, f"GTM AGENT REPORT — {company_name(state)}", _RULE]

    if pending:
        out += ["", "[?] WAITING FOR AN ANSWER. This run stopped to ask a person:", f"   • {pending}"]

    if review.get("required"):
        out += ["", "[!] HUMAN REVIEW REQUIRED before anyone acts on this report:"]
        out += [f"   • {reason}" for reason in review.get("reasons", [])]

    out += [
        "",
        "[Research]",
        f"  Industry : {research.get('industry', '?')}",
        f"  Size     : {research.get('estimated_size', '?')}",
        f"  Overview : {research.get('company_overview', '')}",
    ]
    out += [f"   • signal: {signal}" for signal in research.get("buying_signals", [])]

    out += [
        "",
        "[Qualification]",
        f"  Status   : {qual.get('status', '?')}",
        f"  Fit      : {qual.get('fit_score', '?')}/100   Intent: {qual.get('intent_score', '?')}/100",
        f"  Rationale: {qual.get('rationale', '')}",
    ]

    if disc or asked:
        out += ["", "[Discovery]"]
        if disc:
            out.append(f"  {disc.get('summary', '')}")
        out += [f"   ✓ {item.get('question')} → {item.get('answer')}" for item in disc.get("captured", [])]
        out += [f"   ? open: {question}" for question in disc.get("open_questions", [])]
        out += [
            f"   » asked the rep: {item.get('question')} → {item.get('answer') or _NO_ANSWER}"
            for item in asked
        ]

    out += ["", "[Recommendation]"]
    if rec:
        out += [
            f"  Priority : {rec.get('priority', '?')}",
            f"  Action   : {rec.get('next_best_action', '')}",
            f"  Channel  : {rec.get('outreach_channel', '')}",
            "",
            f"  Draft outreach — Subject: {rec.get('outreach_subject', '')}",
        ]
        out += [f"  {line}" for line in str(rec.get("outreach_body", "")).splitlines()]
        if rec.get("talking_points"):
            out += ["", "  Talking points:"]
            out += [f"   • {point}" for point in rec["talking_points"]]
    elif qual.get("status") == "disqualified":
        out.append("  None — account was disqualified.")
    elif pending:
        out.append("  None yet — the run is waiting for an answer.")
    else:
        out.append("  None.")

    out += ["", _RULE, "RUN LOG", _RULE]
    out += [f"  · {line}" for line in state.get("log", [])]
    usage = format_usage(state.get("usage"))
    if usage:
        out += ["", f"  Usage: {usage}"]
    cost = format_cost(state.get("usage_by_model"))
    if cost:
        out.append(f"  Cost : {cost}")

    return _CONTROL.sub("", "\n".join(out)) + "\n"


def render_batch_text(results: Iterable[BatchResult]) -> str:
    """A ranked table of batch results, for a terminal."""
    ranked = rank_results(results)
    succeeded = [result for result in ranked if result.ok]
    failed = [result for result in ranked if not result.ok]

    out = ["", _RULE, f"GTM AGENT BATCH — {_batch_headline(ranked)}", _RULE]
    if succeeded:
        rows = []
        for rank, result in enumerate(succeeded, start=1):
            state = result.state or {}
            qual = state.get("qualification") or {}
            rec = state.get("recommendation") or {}
            rows.append(
                (
                    str(rank),
                    _shorten(company_name(state), 28),
                    str(qual.get("status", "?")),
                    str(qual.get("fit_score", "?")),
                    str(qual.get("intent_score", "?")),
                    str(rec.get("priority") or "-"),
                    "YES" if (state.get("review") or {}).get("required") else "",
                    _lead_cost(state),
                    _shorten(rec.get("next_best_action") or "-", _ACTION_WIDTH),
                )
            )
        header = (
            "#",
            "Company",
            "Status",
            "Fit",
            "Intent",
            "Priority",
            "Review",
            "Cost",
            "Next best action",
        )
        widths = [max(len(header[col]), *(len(row[col]) for row in rows)) for col in range(len(header))]
        numeric = {0, 3, 4, 7}

        def _line(cells: tuple[str, ...]) -> str:
            padded = [
                cell.rjust(widths[col]) if col in numeric else cell.ljust(widths[col])
                for col, cell in enumerate(cells)
            ]
            return ("  " + "  ".join(padded)).rstrip()

        out += ["", _line(header)]
        out += [_line(row) for row in rows]

    if failed:
        out += ["", "Failed:"]
        out += [f"  · {_result_name(result)}: {result.error}" for result in failed]

    usage = format_usage(_sum_usage(ranked))
    if usage:
        out += ["", f"Usage: {usage}"]
    cost = _batch_cost(ranked)
    if cost:
        out.append(f"Cost : {cost}")
    return _CONTROL.sub("", "\n".join(out)) + "\n"


# ── Markdown ─────────────────────────────────────────────────────────────────────────────────
def _md(text: Any) -> str:
    """Escape one value for inline Markdown: a single line that cannot form a link, image or HTML."""
    return " ".join(str(text if text is not None else "").split()).translate(_MD_ESCAPE)


def _md_block(text: Any) -> list[str]:
    """A multi-line value as a fenced block that its content cannot close."""
    body = str(text or "").replace("~~~", "~ ~ ~")
    return ["~~~text", *body.splitlines(), "~~~"]


def render_markdown(state: Mapping[str, Any]) -> str:
    """The full report for one run, as Markdown."""
    research = state.get("research") or {}
    qual = state.get("qualification") or {}
    disc = state.get("discovery") or {}
    rec = state.get("recommendation") or {}
    review = state.get("review") or {}
    asked = state.get("questions_asked") or []
    pending = state.get("pending_question")

    out = [f"# GTM agent report: {_md(company_name(state))}", ""]

    if pending:
        out += [
            "> **Waiting for an answer.** This run stopped to ask a person:",
            ">",
            f"> - {_md(pending)}",
            "",
        ]

    if review.get("required"):
        out += ["> **Human review required** before anyone acts on this report.", ">"]
        out += [f"> - {_md(reason)}" for reason in review.get("reasons", [])]
        out.append("")

    out += [
        "## Research",
        "",
        f"- **Industry:** {_md(research.get('industry', '?'))}",
        f"- **Size:** {_md(research.get('estimated_size', '?'))}",
        f"- **Overview:** {_md(research.get('company_overview', ''))}",
    ]
    if research.get("buying_signals"):
        out.append("- **Buying signals:**")
        out += [f"  - {_md(signal)}" for signal in research["buying_signals"]]

    out += [
        "",
        "## Qualification",
        "",
        f"- **Status:** {_md(qual.get('status', '?'))}",
        f"- **Fit:** {_md(qual.get('fit_score', '?'))}/100",
        f"- **Intent:** {_md(qual.get('intent_score', '?'))}/100",
        f"- **Rationale:** {_md(qual.get('rationale', ''))}",
    ]

    if disc or asked:
        out += ["", "## Discovery"]
        if disc:
            out += ["", _md(disc.get("summary", ""))]
        if disc.get("captured"):
            out += ["", "**Captured**", ""]
            out += [f"- {_md(item.get('question'))}: {_md(item.get('answer'))}" for item in disc["captured"]]
        if disc.get("open_questions"):
            out += ["", "**Still open**", ""]
            out += [f"- {_md(question)}" for question in disc["open_questions"]]
        if asked:
            out += ["", "**Asked the rep**", ""]
            out += [
                f"- {_md(item.get('question'))}: {_md(item.get('answer') or _NO_ANSWER)}" for item in asked
            ]

    out += ["", "## Recommendation", ""]
    if rec:
        out += [
            f"- **Priority:** {_md(rec.get('priority', '?'))}",
            f"- **Next best action:** {_md(rec.get('next_best_action', ''))}",
            f"- **Channel:** {_md(rec.get('outreach_channel', ''))}",
            "",
            "### Draft outreach",
            "",
            f"**Subject:** {_md(rec.get('outreach_subject', ''))}",
            "",
            *_md_block(rec.get("outreach_body", "")),
        ]
        if rec.get("talking_points"):
            out += ["", "### Talking points", ""]
            out += [f"- {_md(point)}" for point in rec["talking_points"]]
    elif qual.get("status") == "disqualified":
        out.append("None. The account was disqualified.")
    elif pending:
        out.append("None yet. The run is waiting for an answer.")
    else:
        out.append("None.")

    out += ["", "## Run log", ""]
    out += [f"- {_md(line)}" for line in state.get("log", [])]
    usage = format_usage(state.get("usage"))
    if usage:
        out += ["", f"Usage: {usage}"]
    cost = format_cost(state.get("usage_by_model"))
    if cost:
        out += ["", f"Cost: {_md(cost)}"]

    return _CONTROL.sub("", "\n".join(out)) + "\n"


def render_batch_markdown(results: Iterable[BatchResult]) -> str:
    """A ranked table of batch results, as Markdown."""
    ranked = rank_results(results)
    succeeded = [result for result in ranked if result.ok]
    failed = [result for result in ranked if not result.ok]

    out = ["# GTM agent batch", "", _batch_headline(ranked) + "."]
    if succeeded:
        out += [
            "",
            "| # | Company | Status | Fit | Intent | Priority | Review | Cost | Next best action |",
            "|--:|---------|--------|----:|-------:|----------|--------|-----:|------------------|",
        ]
        for rank, result in enumerate(succeeded, start=1):
            state = result.state or {}
            qual = state.get("qualification") or {}
            rec = state.get("recommendation") or {}
            cells = [
                str(rank),
                _md(company_name(state)),
                _md(qual.get("status", "?")),
                _md(qual.get("fit_score", "?")),
                _md(qual.get("intent_score", "?")),
                _md(rec.get("priority") or "-"),
                "**yes**" if (state.get("review") or {}).get("required") else "",
                _lead_cost(state),
                _md(rec.get("next_best_action") or "-"),
            ]
            out.append("| " + " | ".join(cells) + " |")
    if failed:
        out += ["", "## Failed", ""]
        out += [f"- {_md(_result_name(result))}: {_md(result.error)}" for result in failed]

    usage = format_usage(_sum_usage(ranked))
    if usage:
        out += ["", f"Usage: {usage}"]
    cost = _batch_cost(ranked)
    if cost:
        out += ["", f"Cost: {_md(cost)}"]
    return _CONTROL.sub("", "\n".join(out)) + "\n"


# ── JSON ─────────────────────────────────────────────────────────────────────────────────────
def _cost_or_none(state: Mapping[str, Any] | None) -> float | None:
    cost = pricing.total_cost((state or {}).get("usage_by_model"))
    return cost.usd if cost.known else None


def _dumps(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n"


def render_json(state: Mapping[str, Any]) -> str:
    """The final state of one run, as JSON, with the ``cost`` estimated from its ``usage_by_model``."""
    return _dumps({**state, "cost": pricing.total_cost(state.get("usage_by_model")).as_dict()})


def render_batch_json(results: Iterable[BatchResult]) -> str:
    """Batch results as JSON, in ranked order."""
    ranked = rank_results(results)
    by_model = _sum_usage_by_model(ranked)
    finished = sum(1 for result in ranked if result.ok)
    cost = pricing.total_cost(by_model)
    return _dumps(
        {
            "summary": {
                "leads": len(ranked),
                "succeeded": sum(1 for result in ranked if result.ok),
                "failed": sum(1 for result in ranked if not result.ok),
                "review_required": sum(
                    1
                    for result in ranked
                    if result.ok and ((result.state or {}).get("review") or {}).get("required")
                ),
                "usage": _sum_usage(ranked),
                "usage_by_model": by_model,
                # Over the runs that finished: a failed run leaves no usage behind.
                "cost": {
                    **cost.as_dict(),
                    "per_lead_usd": round(cost.usd / finished, 6) if finished and cost.known else None,
                },
            },
            "results": [
                {
                    "rank": rank,
                    "index": result.index,
                    "company": _result_name(result),
                    "ok": result.ok,
                    "error": result.error,
                    "thread_id": result.thread_id,
                    "lead": result.lead,
                    "cost_usd": _cost_or_none(result.state),
                    "state": result.state,
                }
                for rank, result in enumerate(ranked, start=1)
            ],
        }
    )
