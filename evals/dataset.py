"""The labeled leads behind the status eval.

``data/leads.json`` holds one case per lead: the lead a rep would submit, the account record
the agent can look up, and the status a person assigned by hand from the default ICP. The
labeling rules are in ``evals/README.md``. A case's ``why`` and ``category`` are for people;
only its ``lead`` and ``account`` ever reach the agent.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gtm_agent import MockProvider

DATA_DIR = Path(__file__).parent / "data"
LEADS_FILE = DATA_DIR / "leads.json"

STATUSES = ("qualified", "needs_discovery", "disqualified")

# What makes a case easy or hard, and so how its result should be read.
CATEGORIES = {
    "clear": "the label follows directly from the ICP and the current CRM record",
    "discovery": "the deciding facts are only in a call transcript",
    "history": "the deciding facts are only in older CRM activity",
    "borderline": "a judgment call: the label picks one of two defensible readings",
}

_ACCOUNT_KEYS = {
    "company": str,
    "domain": str,
    "firmographics": dict,
    "signals": list,
    "crm": dict,
    "transcripts": list,
    "crm_history": list,
}


class DatasetError(ValueError):
    """The dataset file is missing, malformed or inconsistent."""


@dataclass(frozen=True)
class Case:
    """One labeled lead."""

    id: str
    expected_status: str
    category: str
    why: str
    """Why the label is what it is. Never shown to the agent."""
    lead: dict[str, Any]
    account: dict[str, Any]

    @property
    def company(self) -> str:
        return str(self.account["company"])


def _read(path: str | os.PathLike[str]) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise DatasetError(f"Could not read {str(path)!r}: {exc.strerror or exc}.") from exc
    except json.JSONDecodeError as exc:
        raise DatasetError(f"{str(path)!r} is not valid JSON: {exc}.") from exc


def _case(position: int, raw: Any) -> Case:
    where = f"Case #{position}"
    if not isinstance(raw, dict):
        raise DatasetError(f"{where} must be an object.")
    case_id = str(raw.get("id") or "").strip()
    if not case_id:
        raise DatasetError(f"{where} needs an 'id'.")
    where = f"Case {case_id!r}"

    status, category, why = raw.get("expected_status"), raw.get("category"), raw.get("why")
    if status not in STATUSES:
        raise DatasetError(f"{where}: expected_status must be one of {', '.join(STATUSES)}; got {status!r}.")
    if category not in CATEGORIES:
        raise DatasetError(f"{where}: category must be one of {', '.join(CATEGORIES)}; got {category!r}.")
    if not isinstance(why, str) or not why.strip():
        raise DatasetError(f"{where} needs a 'why' that explains the label.")

    lead, account = raw.get("lead"), raw.get("account")
    if not isinstance(lead, dict) or not isinstance(account, dict):
        raise DatasetError(f"{where} needs a 'lead' object and an 'account' object.")
    for key, kind in _ACCOUNT_KEYS.items():
        if not isinstance(account.get(key), kind):
            raise DatasetError(f"{where}: account.{key} must be a {kind.__name__}.")
    if not account["company"].strip() or lead.get("company") != account["company"]:
        raise DatasetError(f"{where}: lead.company and account.company must be the same non-empty name.")
    return Case(
        id=case_id, expected_status=status, category=category, why=why.strip(), lead=lead, account=account
    )


def load_cases(path: str | os.PathLike[str] = LEADS_FILE) -> list[Case]:
    """Load and check the labeled leads. Raises :class:`DatasetError` naming the first problem."""
    payload = _read(path)
    rows = payload.get("cases") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not rows:
        raise DatasetError(f"{str(path)!r} must hold a non-empty 'cases' list.")

    cases = [_case(position, raw) for position, raw in enumerate(rows, start=1)]
    for label, values in (("id", [c.id for c in cases]), ("company", [c.company.lower() for c in cases])):
        repeated = sorted({value for value in values if values.count(value) > 1})
        if repeated:
            raise DatasetError(f"{str(path)!r} repeats the {label} {repeated[0]!r}.")
    return cases


def dataset_digest(path: str | os.PathLike[str] = LEADS_FILE) -> str:
    """A short fingerprint of the dataset's content, the same on every platform and checkout."""
    canonical = json.dumps(_read(path), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def provider_for(cases: Iterable[Case]) -> MockProvider:
    """An account-data provider that serves exactly these cases' account records."""
    return MockProvider({case.id: case.account for case in cases})


def select(
    cases: Sequence[Case],
    *,
    ids: Iterable[str] | None = None,
    categories: Iterable[str] | None = None,
    limit: int | None = None,
) -> list[Case]:
    """Filter cases by id prefix and category, then keep at most ``limit``. Order is preserved."""
    wanted_ids = [prefix for prefix in (ids or ()) if prefix]
    wanted_categories = set(categories or ())
    unknown = wanted_categories - set(CATEGORIES)
    if unknown:
        raise DatasetError(f"Unknown category: {', '.join(sorted(unknown))}.")

    chosen = [
        case
        for case in cases
        if (not wanted_ids or any(case.id.startswith(prefix) for prefix in wanted_ids))
        and (not wanted_categories or case.category in wanted_categories)
    ]
    missing = [prefix for prefix in wanted_ids if not any(case.id.startswith(prefix) for case in cases)]
    if missing:
        raise DatasetError(f"No case id starts with: {', '.join(missing)}.")
    return chosen if limit is None else chosen[:limit]
