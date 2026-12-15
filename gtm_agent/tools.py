"""The seam between the agent and the systems it reads account data from.

:class:`AccountDataProvider` is the interface a real integration implements: four read-only
lookups against a CRM, an enrichment vendor, an intent feed and a call-recording system.
:class:`MockProvider` is the built-in implementation over fabricated accounts.

The nodes never call a provider directly. They go through :class:`Toolkit`, which sanitizes
every result at the boundary and reports what the sanitizer changed, so a provider cannot
forget to and a planted instruction is on record before it reaches a prompt.
"""

from __future__ import annotations

import copy
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from . import mock_data, security

SOURCE_FIRMOGRAPHICS = "firmographic_enrichment"
SOURCE_SIGNALS = "buying_signals"
SOURCE_CRM = "crm_record"
SOURCE_TRANSCRIPTS = "call_transcripts"


@runtime_checkable
class AccountDataProvider(Protocol):
    """Read-only account data. ``identifier`` is the lead's domain if it has one, else its company name.

    Implementations return plain JSON-like data and may raise; an exception fails the run at
    the node that asked, and the run can be resumed once the provider is healthy.
    """

    def enrich_account(self, identifier: str) -> Mapping[str, Any]:
        """Firmographics: company, domain, industry, headcount, revenue, tech stack."""
        ...

    def search_buying_signals(self, identifier: str) -> list[str]:
        """Recent buying-intent or news signals, one string each."""
        ...

    def get_crm_record(self, identifier: str) -> Mapping[str, Any]:
        """Current CRM state: stage, owner, last activity, notes."""
        ...

    def get_call_transcripts(self, identifier: str) -> list[Mapping[str, Any]]:
        """Call transcript snippets, each a mapping such as ``{"date": ..., "snippet": ...}``."""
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
