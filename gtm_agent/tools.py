"""The seam between the agent and the systems it reads account data from.

:class:`AccountDataProvider` is the interface a real integration implements: four read-only
lookups against a CRM, an enrichment vendor, an intent feed and a call-recording system. A
provider that can also serve the account's older CRM activity adds ``get_crm_history``
(:class:`CRMHistoryProvider`); discovery offers that lookup only when the provider has it.
:class:`MockProvider` is the built-in implementation over fabricated accounts.

The nodes never call a provider directly. They go through :class:`Toolkit`, which sanitizes
every result at the boundary and reports what the sanitizer changed, so a provider cannot
forget to and a planted instruction is on record before it reaches a prompt.
"""

from __future__ import annotations

import copy
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from . import mock_data, security

SOURCE_FIRMOGRAPHICS = "firmographic_enrichment"
SOURCE_SIGNALS = "buying_signals"
SOURCE_CRM = "crm_record"
SOURCE_TRANSCRIPTS = "call_transcripts"
SOURCE_CRM_HISTORY = "crm_history"

# How many transcript passages a search returns, and how many history entries a lookup does,
# when the caller does not say; and the most either will return whatever the caller says.
DEFAULT_PASSAGES = 5
MAX_PASSAGES = 10
DEFAULT_HISTORY_ENTRIES = 10
MAX_HISTORY_ENTRIES = 25

_WORD = re.compile(r"[a-z0-9]+")
# Words too common to tell one passage from another.
# fmt: off
_STOPWORDS = frozenset({
    "a", "about", "all", "an", "and", "any", "are", "as", "at", "be", "been", "but", "by", "can",
    "did", "do", "does", "for", "from", "had", "has", "have", "how", "if", "in", "into", "is",
    "it", "its", "more", "no", "not", "of", "on", "or", "our", "out", "so", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "to", "up", "us", "was", "we",
    "were", "what", "when", "where", "which", "who", "whom", "whose", "why", "will", "with",
    "would", "you", "your",
})
# fmt: on


@runtime_checkable
class AccountDataProvider(Protocol):
    """Read-only account data. ``identifier`` is the lead's domain if it has one, else its company name.

    Implementations return plain JSON-like data and may raise; an exception fails the run at
    the node that asked, and the run can be resumed once the provider is healthy.

    The return types are the read-only ones, so that a method annotated with the concrete
    ``dict`` or ``list[dict[str, Any]]`` it returns satisfies the protocol under a type checker.
    """

    def enrich_account(self, identifier: str) -> Mapping[str, Any]:
        """Firmographics: company, domain, industry, headcount, revenue, tech stack."""
        ...

    def search_buying_signals(self, identifier: str) -> Sequence[str]:
        """Recent buying-intent or news signals, one string each."""
        ...

    def get_crm_record(self, identifier: str) -> Mapping[str, Any]:
        """Current CRM state: stage, owner, last activity, notes."""
        ...

    def get_call_transcripts(self, identifier: str) -> Sequence[Mapping[str, Any]]:
        """Call transcript snippets, each a mapping such as ``{"date": ..., "snippet": ...}``."""
        ...


@runtime_checkable
class CRMHistoryProvider(Protocol):
    """An optional extra for a provider: the account's older CRM activity."""

    def get_crm_history(self, identifier: str) -> Sequence[Mapping[str, Any]]:
        """Past activity on the account, in any order: meeting notes, e-mails, closed opportunities.

        Each entry is a mapping such as ``{"date": ..., "type": ..., "summary": ...}``. An ISO
        ``date`` lets the toolkit return the most recent entries first.
        """
        ...


class MockProvider:
    """An :class:`AccountDataProvider` over in-memory account records.

    With no arguments it serves the built-in sample accounts. Unknown accounts get a thin
    synthesized record, so any lead runs end to end.
    """

    def __init__(self, accounts: Mapping[str, dict[str, Any]] | None = None) -> None:
        self._accounts = mock_data.default_accounts() if accounts is None else copy.deepcopy(dict(accounts))

    @classmethod
    def from_json(cls, path: str | os.PathLike[str]) -> MockProvider:
        """Serve the accounts in a JSON file. See :func:`gtm_agent.mock_data.load_accounts`."""
        return cls(mock_data.load_accounts(path))

    def known_accounts(self) -> list[str]:
        """Company names this provider has records for."""
        return mock_data.known_accounts(self._accounts)

    def _resolve(self, identifier: str) -> dict[str, Any]:
        record = mock_data.lookup(identifier, self._accounts) or mock_data.synthesize(identifier)
        return copy.deepcopy(record)

    def enrich_account(self, identifier: str) -> dict[str, Any]:
        record = self._resolve(identifier)
        return {"company": record["company"], "domain": record["domain"], **record.get("firmographics", {})}

    def search_buying_signals(self, identifier: str) -> list[str]:
        return list(self._resolve(identifier).get("signals", []))

    def get_crm_record(self, identifier: str) -> dict[str, Any]:
        return dict(self._resolve(identifier).get("crm", {}))

    def get_call_transcripts(self, identifier: str) -> list[dict[str, Any]]:
        return list(self._resolve(identifier).get("transcripts", []))

    def get_crm_history(self, identifier: str) -> list[dict[str, Any]]:
        return list(self._resolve(identifier).get("crm_history", []))


def _terms(text: Any) -> set[str]:
    """The words of ``text`` that can tell passages apart: lower case, no stopwords, plural ``s`` dropped."""
    words = (
        word[:-1] if len(word) > 3 and word.endswith("s") else word
        for word in _WORD.findall(str(text).lower())
    )
    return {word for word in words if len(word) > 2 and word not in _STOPWORDS}


def _date_of(entry: Any) -> str:
    return str(entry.get("date") or "") if isinstance(entry, Mapping) else ""


def _clamp(value: Any, default: int, most: int) -> int:
    """``value`` as a count between 1 and ``most``; ``default`` when it is not a usable number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return max(1, min(most, int(value)))


@dataclass(frozen=True)
class ToolResult:
    """One sanitized provider result."""

    source: str
    """Which system it came from; also the label of its fence in a prompt."""
    data: Any
    flags: list[str] = field(default_factory=list)
    """What the sanitizer changed, as ``security.FLAG_*`` values. Empty when nothing was."""


class Toolkit:
    """Sanitizing front for an :class:`AccountDataProvider`."""

    def __init__(self, provider: AccountDataProvider) -> None:
        self.provider = provider

    @staticmethod
    def _result(source: str, raw: Any, empty: Any) -> ToolResult:
        data, flags = security.sanitize_value(empty if raw is None else raw)
        return ToolResult(source=source, data=data, flags=flags)

    def enrich_account(self, identifier: str) -> ToolResult:
        return self._result(SOURCE_FIRMOGRAPHICS, self.provider.enrich_account(identifier), {})

    def search_buying_signals(self, identifier: str) -> ToolResult:
        return self._result(SOURCE_SIGNALS, self.provider.search_buying_signals(identifier), [])

    def get_crm_record(self, identifier: str) -> ToolResult:
        return self._result(SOURCE_CRM, self.provider.get_crm_record(identifier), {})

    def get_call_transcripts(self, identifier: str) -> ToolResult:
        return self._result(SOURCE_TRANSCRIPTS, self.provider.get_call_transcripts(identifier), [])

    def search_transcripts(self, identifier: str, query: Any, limit: Any = None) -> ToolResult:
        """The transcript passages that best match ``query``, best first.

        Every passage on file is ranked by how many of the query's words it contains, and the
        more recent one wins a tie. Nothing is filtered out: a passage that shares no word with
        the query can still be the answer, so the top ``limit`` come back either way, and
        ``passages_on_file`` tells the caller whether there is more to search for.
        """
        on_file = self.get_call_transcripts(identifier)
        wanted = _terms(query)

        def _score(passage: Any) -> int:
            text = passage.get("snippet", "") if isinstance(passage, Mapping) else passage
            return len(wanted & _terms(text))

        # Sorting by date first makes the newer passage win a tie: the second sort is stable.
        ranked = sorted(sorted(on_file.data, key=_date_of, reverse=True), key=_score, reverse=True)
        passages = ranked[: _clamp(limit, DEFAULT_PASSAGES, MAX_PASSAGES)]
        data = {"passages_on_file": len(on_file.data), "returned": len(passages), "passages": passages}
        # The flags cover everything on file, not only what is returned: a planted instruction
        # in a passage this search skipped is still a reason to look at the account.
        return ToolResult(source=SOURCE_TRANSCRIPTS, data=data, flags=on_file.flags)

    @property
    def has_crm_history(self) -> bool:
        """True if the provider can serve older CRM activity."""
        return callable(getattr(self.provider, "get_crm_history", None))

    def get_crm_history(self, identifier: str, limit: Any = None) -> ToolResult:
        """The account's older CRM activity, most recent first.

        ``limit`` caps how many entries come back; ``None`` returns them all. A provider
        without ``get_crm_history`` has no history on file.
        """
        raw = self.provider.get_crm_history(identifier) if self.has_crm_history else []  # type: ignore[attr-defined]
        on_file = self._result(SOURCE_CRM_HISTORY, raw, [])
        entries = sorted(on_file.data, key=_date_of, reverse=True)
        if limit is not None:
            entries = entries[: _clamp(limit, DEFAULT_HISTORY_ENTRIES, MAX_HISTORY_ENTRIES)]
        data = {"entries_on_file": len(on_file.data), "returned": len(entries), "entries": entries}
        return ToolResult(source=SOURCE_CRM_HISTORY, data=data, flags=on_file.flags)
