"""The labeled leads: the file is well formed, balanced, and gives nothing away to the model."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from evals import dataset
from evals.dataset import CATEGORIES, STATUSES, DatasetError, load_cases, provider_for, select

CASES = load_cases()


def _write(tmp_path: Path, cases: Any) -> Path:
    path = tmp_path / "leads.json"
    path.write_text(json.dumps({"cases": cases}), encoding="utf-8")
    return path


def _raw(**overrides: Any) -> dict[str, Any]:
    case = {
        "id": "x01",
        "expected_status": "qualified",
        "category": "clear",
        "why": "Because.",
        "lead": {"company": "Acme Freight"},
        "account": {
            "company": "Acme Freight",
            "domain": "acme-freight.example",
            "firmographics": {},
            "signals": [],
            "crm": {},
            "transcripts": [],
            "crm_history": [],
        },
    }
    case.update(overrides)
    return case


# ── The shipped dataset ──────────────────────────────────────────────────────────────────────
def test_the_dataset_has_between_30_and_50_leads_with_unique_ids() -> None:
    assert 30 <= len(CASES) <= 50
    assert len({case.id for case in CASES}) == len(CASES)


def test_every_status_and_category_is_represented() -> None:
    by_status = Counter(case.expected_status for case in CASES)
    assert set(by_status) == set(STATUSES)
    assert min(by_status.values()) >= 10  # no class small enough for one lead to swing its recall
    assert {case.category for case in CASES} == set(CATEGORIES)


def test_no_class_is_a_majority() -> None:
    by_status = Counter(case.expected_status for case in CASES)
    assert max(by_status.values()) / len(CASES) < 0.5  # always answering one status scores under 50%


def test_every_lead_resolves_to_its_own_account() -> None:
    provider = provider_for(CASES)
    for case in CASES:
        identifier = case.lead.get("domain") or case.lead["company"]
        assert provider.enrich_account(identifier)["domain"] == case.account["domain"], case.id


def test_the_model_never_sees_a_label() -> None:
    # The verdict words, and the notes written for people, must not appear in what the agent reads.
    leak = re.compile(r"qualif|needs[_ ]discovery|\bICP\b|ideal customer|borderline", re.IGNORECASE)
    for case in CASES:
        visible = json.dumps({"lead": case.lead, "account": case.account})
        assert not leak.search(visible), case.id
        assert case.why not in visible


def test_every_domain_and_address_is_reserved_for_examples() -> None:
    for case in CASES:
        assert case.account["domain"].endswith(".example"), case.id
        for address in re.findall(
            r"[\w.+-]+@[\w.-]+", json.dumps({"lead": case.lead, "account": case.account})
        ):
            assert address.endswith(".example"), (case.id, address)


def test_each_category_keeps_its_deciding_facts_where_it_says() -> None:
    for case in CASES:
        history, transcripts = case.account["crm_history"], case.account["transcripts"]
        if case.category == "history":
            assert history and not transcripts, case.id
        else:
            assert not history, case.id
        if case.category == "discovery":
            assert transcripts, case.id


def test_account_records_have_the_shape_the_provider_serves() -> None:
    for case in CASES:
        assert set(case.account["crm"]) == {"stage", "owner", "first_touch", "last_activity", "notes"}, (
            case.id
        )
        assert all(isinstance(signal, str) for signal in case.account["signals"]), case.id
        assert all(set(item) == {"date", "snippet"} for item in case.account["transcripts"]), case.id
        assert all(set(item) == {"date", "type", "summary"} for item in case.account["crm_history"]), case.id


def test_the_digest_ignores_formatting(tmp_path: Path) -> None:
    compact, spaced = tmp_path / "a.json", tmp_path / "b.json"
    compact.write_text(json.dumps({"cases": [_raw()]}), encoding="utf-8")
    spaced.write_text(json.dumps({"cases": [_raw()]}, indent=4).replace("\n", "\r\n"), encoding="utf-8")

    assert dataset.dataset_digest(compact) == dataset.dataset_digest(spaced)
    assert dataset.dataset_digest(compact) != dataset.dataset_digest(_write(tmp_path, [_raw(why="Other.")]))


def test_the_counts_in_the_evals_readme_match_the_data() -> None:
    readme = (Path(dataset.__file__).parent / "README.md").read_text(encoding="utf-8")
    by_status = Counter(case.expected_status for case in CASES)
    by_category = Counter(case.category for case in CASES)

    assert f"holds {len(CASES)} leads" in readme
    for status, count in by_status.items():
        assert f"| `{status}` | {count} |" in readme
    for category, count in by_category.items():
        assert f"| `{category}` | {count} |" in readme
    assert f"would score {max(by_status.values()) / len(CASES):.1%}" in readme


# ── Selecting ────────────────────────────────────────────────────────────────────────────────
def test_select_filters_by_id_prefix_category_and_limit() -> None:
    assert [case.id for case in select(CASES, ids=["q01", "d02"])] == ["q01-harborline", "d02-maplestreet"]
    assert {case.category for case in select(CASES, categories=["history"])} == {"history"}
    assert len(select(CASES, categories=["clear"], limit=3)) == 3
    assert select(CASES) == CASES


def test_select_rejects_what_matches_nothing() -> None:
    with pytest.raises(DatasetError, match="No case id starts with: zz"):
        select(CASES, ids=["zz"])
    with pytest.raises(DatasetError, match="Unknown category: hard"):
        select(CASES, categories=["hard"])


# ── Loading ──────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    ("cases", "message"),
    [
        ([], "non-empty 'cases' list"),
        ([_raw(id="")], "needs an 'id'"),
        ([_raw(expected_status="maybe")], "expected_status must be one of"),
        ([_raw(category="easy")], "category must be one of"),
        ([_raw(why="  ")], "needs a 'why'"),
        ([_raw(lead="Acme")], "needs a 'lead' object"),
        ([_raw(lead={"company": "Other"})], "must be the same non-empty name"),
        ([_raw(), _raw()], "repeats the id 'x01'"),
        ([_raw(), _raw(id="x02")], "repeats the company 'acme freight'"),
    ],
)
def test_a_malformed_dataset_is_rejected_with_the_reason(tmp_path: Path, cases: Any, message: str) -> None:
    with pytest.raises(DatasetError, match=message):
        load_cases(_write(tmp_path, cases))


def test_an_account_missing_a_section_is_rejected(tmp_path: Path) -> None:
    broken = _raw()
    del broken["account"]["crm_history"]

    with pytest.raises(DatasetError, match="account.crm_history must be a list"):
        load_cases(_write(tmp_path, [broken]))


def test_an_unreadable_or_invalid_file_is_a_dataset_error(tmp_path: Path) -> None:
    with pytest.raises(DatasetError, match="Could not read"):
        load_cases(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(DatasetError, match="not valid JSON"):
        load_cases(bad)
