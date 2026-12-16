"""Discovery as a tool-using conversation: what the model may look up, and what each lookup returns.

The discovery node gives the model the qualifier's open items and a set of tools, and the model
decides which to call and when it has enough. This module holds the tool definitions, says
which of them are worth offering for an account, and runs one call against the
:class:`~gtm_agent.tools.Toolkit`.

Every tool is bound to the account of the run. No call takes an account as an argument, so
nothing the model reads can send it to another account's records. What a tool returns is
untrusted data like everything else from a provider: it is sanitized by the toolkit and goes
back to the model inside an ``<untrusted_data>`` fence.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from . import security
from .llm import ToolCall, ToolSpec
from .tools import DEFAULT_HISTORY_ENTRIES, MAX_HISTORY_ENTRIES, Toolkit, ToolResult

SEARCH_TRANSCRIPTS = "search_transcripts"
GET_CRM_HISTORY = "get_crm_history"

MAX_TURNS = 6
"""Model turns in one discovery round, the one that answers included.

On the last of them the model may no longer call a tool and has to report what it has.
"""

TASK = "Close the open items below, then report what you captured and what is still open."
"""The instruction that opens every discovery conversation. Everything after it is fenced data."""

_QUERY_WIDTH = 80
_NAME_WIDTH = 40

# The order here is the order the tools are declared in, whatever order they are asked for in.
TOOLS: dict[str, ToolSpec] = {
    SEARCH_TRANSCRIPTS: ToolSpec(
        name=SEARCH_TRANSCRIPTS,
        description=(
            "Search this account's call transcripts and return the passages that best match a "
            "query, best match first. Call it when an open item could have come up in a "
            "conversation with the prospect: budget, who decides, timing, the problem they want "
            "solved, other vendors. Query with words a speaker would have used. The result says "
            "how many passages are on file; when it returned fewer than that, a different query "
            "can find the rest."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "What to look for, in a few words."},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    ),
    GET_CRM_HISTORY: ToolSpec(
        name=GET_CRM_HISTORY,
        description=(
            "Return this account's older CRM activity, most recent first: meeting notes, logged "
            "e-mails, and past opportunities with how they ended. Call it when an open item may "
            "have been settled before the current CRM record was written: a budget approved "
            "earlier, a decision-maker met in an earlier cycle, a deal that was lost and why, a "
            "contract signed with another vendor. The result says how many entries are on file."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": (
                        f"How many entries to return, counting back from the most recent. "
                        f"{DEFAULT_HISTORY_ENTRIES} covers most accounts; "
                        f"{MAX_HISTORY_ENTRIES} is the most one call returns."
                    ),
                },
            },
            "required": ["limit"],
            "additionalProperties": False,
        },
    ),
}


def tools_on_offer(*, passages: int, history_entries: int) -> list[str]:
    """The tools worth offering for an account: only those with something on file to return."""
    names = []
    if passages > 0:
        names.append(SEARCH_TRANSCRIPTS)
    if history_entries > 0:
        names.append(GET_CRM_HISTORY)
    return names


def specs(names: Iterable[str]) -> list[ToolSpec]:
    """The definitions of the named tools, in declaration order. Unknown names are ignored."""
    wanted = set(names)
    return [spec for name, spec in TOOLS.items() if name in wanted]


@dataclass(frozen=True)
class ToolOutcome:
    """What one tool call came to."""

    content: str
    """What the model is shown as the result of the call."""
    log: str
    """What discovery did, as the end of a sentence that starts with "Discovery"."""
    lookup: dict[str, Any]
    """The call as a record for reports and evals: tool, query, counts, whether it worked."""
    is_error: bool = False
    result: ToolResult | None = None
    """The toolkit's result, for its sanitizer flags. ``None`` when nothing was looked up."""


def _shown(text: Any, width: int = _QUERY_WIDTH) -> str:
    """Model-written text, made safe to put in a log line: clean, one line, links defanged, short."""
    clean, _ = security.sanitize_text(text, max_len=4 * width)
    flat = security.defang_links(" ".join(clean.split()))
    return flat if len(flat) <= width else flat[: width - 1].rstrip() + "…"


def _refused(name: str, message: str, log: str) -> ToolOutcome:
    return ToolOutcome(content=message, log=log, lookup={"tool": name, "ok": False}, is_error=True)


def run_tool(toolkit: Toolkit, identifier: str, call: ToolCall, offered: Iterable[str]) -> ToolOutcome:
    """Run one of the model's tool calls for the account ``identifier``.

    A call to a tool that is not on offer, or with arguments that cannot be used, comes back as
    an error the model can read and recover from. Provider failures are not caught here: they
    fail the node, and the run can be resumed once the provider is healthy.
    """
    if call.name not in set(offered) or call.name not in TOOLS:
        # The name is the model's own text here, so it is cleaned before it is logged or recorded.
        name = _shown(call.name, _NAME_WIDTH) or "(no name)"
        return _refused(
            name,
            "That tool is not available in this conversation.",
            f"asked for a tool that is not on offer ({name}).",
        )

    if call.name == SEARCH_TRANSCRIPTS:
        query = " ".join(str(call.input.get("query") or "").split())
        if not query:
            return _refused(
                call.name,
                "The query was empty. Say what to look for.",
                "searched the call transcripts with an empty query.",
            )
        result = toolkit.search_transcripts(identifier, query)
        returned, on_file = result.data["returned"], result.data["passages_on_file"]
        return ToolOutcome(
            content=security.untrusted_block(result.source, result.data),
            log=(
                f'searched the call transcripts for "{_shown(query)}": '
                f"{returned} of {on_file} passage(s) returned."
            ),
            lookup={
                "tool": call.name,
                "ok": True,
                "query": _shown(query),
                "returned": returned,
                "on_file": on_file,
            },
            result=result,
        )

    # The toolkit reads "no limit" as "everything on file"; a call never gets more than a page.
    limit = call.input.get("limit")
    result = toolkit.get_crm_history(identifier, DEFAULT_HISTORY_ENTRIES if limit is None else limit)
    returned, on_file = result.data["returned"], result.data["entries_on_file"]
    return ToolOutcome(
        content=security.untrusted_block(result.source, result.data),
        log=f"pulled the CRM history: {returned} of {on_file} entr{'y' if on_file == 1 else 'ies'} returned.",
        lookup={"tool": call.name, "ok": True, "returned": returned, "on_file": on_file},
        result=result,
    )


def result_block(call: ToolCall, outcome: ToolOutcome) -> dict[str, Any]:
    """The ``tool_result`` content block that answers ``call``."""
    block: dict[str, Any] = {"type": "tool_result", "tool_use_id": call.id, "content": outcome.content}
    if outcome.is_error:
        block["is_error"] = True
    return block


def turns_taken(messages: Iterable[Mapping[str, Any]]) -> int:
    """How many turns the model has had in a conversation."""
    return sum(1 for message in messages if message.get("role") == "assistant")
