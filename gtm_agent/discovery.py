"""Discovery as a tool-using conversation: what the model may look up, and what each lookup returns.

The discovery node gives the model the qualifier's open items and a set of tools, and the model
decides which to call and when it has enough. This module holds the tool definitions, says
which of them are worth offering for an account, and runs one call against the
:class:`~gtm_agent.tools.Toolkit`.

Every tool is bound to the account of the run. No call takes an account as an argument, so
nothing the model reads can send it to another account's records. What a tool returns is
untrusted data like everything else from a provider: it is sanitized by the toolkit and goes
back to the model inside an ``<untrusted_data>`` fence.

The third tool asks a person. It is offered only in a run whose caller can deliver an answer,
and a run may use it a limited number of times. The question is the model's own text and the
model has been reading untrusted data, so the question is cleaned and its links are defanged
before anyone sees it. The answer is treated like every other tool result: sanitized, fenced,
and read as evidence.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from . import security
from .llm import ToolCall, ToolSpec
from .tools import DEFAULT_HISTORY_ENTRIES, MAX_HISTORY_ENTRIES, Toolkit, ToolResult

SEARCH_TRANSCRIPTS = "search_transcripts"
GET_CRM_HISTORY = "get_crm_history"
ASK_HUMAN = "ask_human"

SOURCE_REP = "rep_answer"
"""The fence label, and the source in security events, of what a person answered."""

MAX_TURNS = 6
"""Model turns in one discovery round, the one that answers included.

On the last of them the model may no longer call a tool and has to report what it has.
"""

TASK = "Close the open items below, then report what you captured and what is still open."
"""The instruction that opens every discovery conversation. Everything after it is fenced data."""

_QUERY_WIDTH = 80
_NAME_WIDTH = 40
QUESTION_WIDTH = 500
"""The longest question a person is shown. The tool's description tells the model the limit."""
MAX_ANSWER_LEN = 2000
"""The most of a person's answer that is kept."""
_LOGGED_QUESTION_WIDTH = 120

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
    ASK_HUMAN: ToolSpec(
        name=ASK_HUMAN,
        description=(
            "Put one question to the sales rep who owns this account and wait for the answer. "
            "The rep knows things that were never written down: what was said off the record, "
            "who really decides, whether money has been set aside. A person's time costs more "
            "than a lookup, and a run may ask only a few questions, so call this only for an "
            "open item that would change the verdict and that the records cannot settle; look "
            "in the transcripts and the CRM history first when they are on offer. Ask one "
            "specific question that can be answered in a sentence or two, with enough context "
            "to answer it cold. The rep may give no answer."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": (
                        "The question, as you would put it to a colleague. No links. Keep it "
                        f"short: anything past {QUESTION_WIDTH} characters is cut off."
                    ),
                },
            },
            "required": ["question"],
            "additionalProperties": False,
        },
    ),
}


def tools_on_offer(*, passages: int, history_entries: int, ask_human: bool = False) -> list[str]:
    """The tools worth offering for an account.

    The lookups are offered only when there is something on file for them to return, and the
    question to a person only in a run that can still deliver an answer.
    """
    names = []
    if passages > 0:
        names.append(SEARCH_TRANSCRIPTS)
    if history_entries > 0:
        names.append(GET_CRM_HISTORY)
    if ask_human:
        names.append(ASK_HUMAN)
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
    exchange: dict[str, Any] | None = None
    """For a question that was put to a person: ``{question, answer}``, ``answer`` ``None`` if none came."""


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
    if call.name not in set(offered) or call.name not in (SEARCH_TRANSCRIPTS, GET_CRM_HISTORY):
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


def question_of(call: ToolCall) -> str:
    """The question in an ``ask_human`` call, made fit to show a person: clean, one line, no live links."""
    return _shown(call.input.get("question") or "", QUESTION_WIDTH)


def question_to_ask(
    calls: Sequence[ToolCall], offered: Iterable[str], questions_left: int
) -> ToolCall | None:
    """The call whose question goes to a person after this turn, if any.

    That is the first ``ask_human`` call with a question in it, as long as the tool is on offer
    and the run may still ask. One turn puts at most one question to a person.
    """
    if ASK_HUMAN not in set(offered) or questions_left <= 0:
        return None
    return next((call for call in calls if call.name == ASK_HUMAN and question_of(call)), None)


def asked(call: ToolCall, reply: Any) -> ToolOutcome:
    """What came of a question that was put to a person.

    ``reply`` is what the run was resumed with: the answer as text, or a mapping with an
    ``answer``. No answer is an outcome, not an error: the model is told and goes on.
    """
    question = question_of(call)
    logged = _shown(question, _LOGGED_QUESTION_WIDTH)
    raw = reply.get("answer") if isinstance(reply, Mapping) else reply
    answer, flags = security.sanitize_text(raw or "", max_len=MAX_ANSWER_LEN)
    answer = answer.strip()
    lookup = {"tool": ASK_HUMAN, "ok": True, "question": question, "answered": bool(answer)}
    if not answer:
        return ToolOutcome(
            content="The rep gave no answer. Go on with what is on file.",
            log=f'asked the rep "{logged}" and got no answer.',
            lookup=lookup,
            exchange={"question": question, "answer": None},
        )
    return ToolOutcome(
        content=security.untrusted_block(SOURCE_REP, {"question": question, "answer": answer}),
        log=f'asked the rep "{logged}" and got an answer.',
        lookup=lookup,
        result=ToolResult(source=SOURCE_REP, data=answer, flags=flags),
        exchange={"question": question, "answer": answer},
    )


def unasked(call: ToolCall, questions_left: int) -> ToolOutcome:
    """Why an ``ask_human`` call was not put to a person, as an error the model can read."""
    if not question_of(call):
        message = "The question was empty. Say what you need to know."
        log = "tried to ask the rep an empty question."
    elif questions_left <= 0:
        message = "No more questions can be put to the rep in this run. Go on with what is on file."
        log = "wanted to ask the rep another question, and this run has none left."
    else:
        message = (
            "Only one question goes to the rep at a time, and another one from this turn was asked. "
            "Ask this one in a later turn if you still need it."
        )
        log = "asked the rep two questions in one turn; only the first was put to them."
    return ToolOutcome(content=message, log=log, lookup={"tool": ASK_HUMAN, "ok": False}, is_error=True)


def result_block(call: ToolCall, outcome: ToolOutcome) -> dict[str, Any]:
    """The ``tool_result`` content block that answers ``call``."""
    block: dict[str, Any] = {"type": "tool_result", "tool_use_id": call.id, "content": outcome.content}
    if outcome.is_error:
        block["is_error"] = True
    return block


def turns_taken(messages: Iterable[Mapping[str, Any]]) -> int:
    """How many turns the model has had in a conversation."""
    return sum(1 for message in messages if message.get("role") == "assistant")
