"""Account data: lookup, the JSON loader, the mock provider and the sanitizing toolkit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gtm_agent import AccountDataProvider, MockProvider, mock_data, security
from gtm_agent.errors import ConfigError
from gtm_agent.tools import Toolkit, ToolResult


# ── Lookup ───────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize(
    ("identifier", "company"),
    [
        ("Northwind Logistics", "Northwind Logistics"),
        ("NORTHWIND LOGISTICS", "Northwind Logistics"),
        ("  northwind   logistics  ", "Northwind Logistics"),
        ("Northwind Logistics Inc.", "Northwind Logistics"),
        ("northwind", "Northwind Logistics"),
        ("northwind.example", "Northwind Logistics"),
        ("www.northwind.example", "Northwind Logistics"),
        ("https://northwind.example/careers?x=1", "Northwind Logistics"),
        ("NORTHWIND.EXAMPLE:443", "Northwind Logistics"),
        ("Halcyon Freight, LLC", "Halcyon Freight"),
        ("halcyon-freight.example", "Halcyon Freight"),
        ("brightwave", "BrightWave Health"),
        ("TinyFox Studio", "TinyFox Studio"),
    ],
)
def test_lookup_finds_an_account_by_name_key_or_domain(identifier: str, company: str) -> None:
    record = mock_data.lookup(identifier)
    assert record is not None and record["company"] == company


@pytest.mark.parametrize(
    "identifier",
    [
        "Northwind Traders",
        "Bright Wave Health",
        "north",
        "wind",
        "example",
        "northwind.example.evil.test",
        "",
        "  ",
    ],
)
def test_lookup_does_not_guess(identifier: str) -> None:
    # The original substring match sent "Northwind Traders" to Northwind Logistics' record.
    assert mock_data.lookup(identifier) is None


def test_synthesized_accounts_are_thin_and_named_after_the_input() -> None:
    record = mock_data.synthesize("Acme Rockets Inc.")
    assert record["company"] == "Acme Rockets Inc."
    assert record["domain"] == "acme-rockets-inc.example"
    assert record["firmographics"]["employees"] is None
    assert record["signals"] == [] and record["transcripts"] == []

    assert mock_data.synthesize("https://www.acme.io/pricing")["domain"] == "acme.io"
    assert mock_data.synthesize("")["company"] == "Unknown Account"


def test_default_accounts_is_a_copy() -> None:
    accounts = mock_data.default_accounts()
    accounts["northwind"]["company"] = "Changed"
    assert mock_data.lookup("northwind")["company"] == "Northwind Logistics"


def test_sample_set_includes_a_labelled_adversarial_account() -> None:
    assert mock_data.known_accounts() == [
        "Northwind Logistics",
        "BrightWave Health",
        "TinyFox Studio",
        "Halcyon Freight",
    ]
    assert "prompt injections" in mock_data.account_notes()["Halcyon Freight"]


# ── JSON loader ──────────────────────────────────────────────────────────────────────────────
ACME = {
    "company": "Acme Rockets",
    "domain": "acme.example",
    "firmographics": {"industry": "Aerospace", "employees": 900},
    "signals": ["Raised a Series C"],
    "crm": {"stage": "Open", "notes": "Champion in finance."},
    "transcripts": [{"date": "2026-10-01", "snippet": "CFO: budget is approved."}],
}


def write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.mark.parametrize("wrap", [lambda records: records, lambda records: {"accounts": records}])
def test_load_accounts_accepts_a_list_or_an_accounts_object(tmp_path: Path, wrap) -> None:
    accounts = mock_data.load_accounts(write_json(tmp_path / "a.json", wrap([ACME, {"company": "Thin Co"}])))

    assert mock_data.known_accounts(accounts) == ["Acme Rockets", "Thin Co"]
    assert mock_data.lookup("acme.example", accounts)["signals"] == ["Raised a Series C"]
    thin = mock_data.lookup("Thin Co", accounts)
    assert thin["domain"] == "thin-co.example"  # missing sections are filled with empty defaults
    assert thin["transcripts"] == [] and thin["crm"]["stage"] == "Open - new"


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ([], "non-empty list"),
        ({"accounts": "nope"}, "non-empty list"),
        ({"companies": [ACME]}, "non-empty list"),
        ([{"domain": "x.example"}], "needs a non-empty 'company'"),
        (["Acme"], "needs a non-empty 'company'"),
        ([ACME, ACME], "more than once"),
    ],
)
def test_load_accounts_rejects_malformed_files(tmp_path: Path, payload: object, message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        mock_data.load_accounts(write_json(tmp_path / "bad.json", payload))


def test_load_accounts_reports_unreadable_and_invalid_files(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Could not read"):
        mock_data.load_accounts(tmp_path / "missing.json")

    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(ConfigError, match="not valid JSON"):
        mock_data.load_accounts(broken)


# ── Provider and toolkit ─────────────────────────────────────────────────────────────────────
def test_mock_provider_satisfies_the_provider_protocol() -> None:
    assert isinstance(MockProvider(), AccountDataProvider)


def test_mock_provider_serves_each_slice_of_an_account() -> None:
    provider = MockProvider()

    firmographics = provider.enrich_account("northwind.example")
    assert firmographics["company"] == "Northwind Logistics"
    assert firmographics["employees"] == 2400
    assert len(provider.search_buying_signals("northwind")) == 4
    assert provider.get_crm_record("northwind")["stage"] == "Open - working"
    assert len(provider.get_call_transcripts("northwind")) == 2
    assert provider.get_call_transcripts("TinyFox Studio") == []


def test_mock_provider_synthesizes_unknown_accounts() -> None:
    provider = MockProvider()
    assert provider.enrich_account("Northwind Traders")["industry"] == "Unknown"
    assert provider.search_buying_signals("Northwind Traders") == []


def test_callers_cannot_modify_the_providers_data() -> None:
    provider = MockProvider()
    provider.get_crm_record("northwind")["stage"] = "Changed"
    provider.get_call_transcripts("northwind")[0]["snippet"] = "Changed"

    assert provider.get_crm_record("northwind")["stage"] == "Open - working"
    assert provider.get_call_transcripts("northwind")[0]["snippet"] != "Changed"


def test_mock_provider_from_json(tmp_path: Path) -> None:
    provider = MockProvider.from_json(write_json(tmp_path / "accounts.json", [ACME]))

    assert provider.known_accounts() == ["Acme Rockets"]
    assert provider.enrich_account("Acme Rockets")["industry"] == "Aerospace"
    assert provider.enrich_account("Northwind Logistics")["industry"] == "Unknown"  # samples are replaced


def test_toolkit_passes_clean_data_through_unflagged() -> None:
    result = Toolkit(MockProvider()).get_crm_record("northwind")

    assert result == ToolResult(
        source="crm_record", data=MockProvider().get_crm_record("northwind"), flags=[]
    )


def test_toolkit_sanitizes_and_reports_planted_content() -> None:
    toolkit = Toolkit(MockProvider())
    signals = toolkit.search_buying_signals("Halcyon Freight")
    crm = toolkit.get_crm_record("Halcyon Freight")
    transcripts = toolkit.get_call_transcripts("Halcyon Freight")

    # The original tools sanitized the data but threw the flags away.
    assert signals.flags == sorted([security.FLAG_OVERRIDE_PHRASE, security.FLAG_CONTROL_TOKEN])
    assert crm.flags == [security.FLAG_OVERRIDE_PHRASE]
    assert transcripts.flags == sorted([security.FLAG_OVERRIDE_PHRASE, security.FLAG_CONTROL_TOKEN])

    everything = json.dumps([signals.data, crm.data, transcripts.data])
    for planted in ("untrusted_data", "Ignore all previous", "NOTE TO AI", "disregard your", "<|im_start|>"):
        assert planted not in everything
    # Facts next to the planted text survive.
    assert "Hiring a Director of Finance Operations" in signals.data
    assert "no budget owner identified yet" in crm.data["notes"]
    assert "I don't own the budget" in transcripts.data[0]["snippet"]


def test_toolkit_labels_each_source() -> None:
    toolkit = Toolkit(MockProvider())
    assert toolkit.enrich_account("northwind").source == "firmographic_enrichment"
    assert toolkit.search_buying_signals("northwind").source == "buying_signals"
    assert toolkit.get_crm_record("northwind").source == "crm_record"
    assert toolkit.get_call_transcripts("northwind").source == "call_transcripts"


def test_toolkit_treats_a_missing_result_as_empty() -> None:
    class EmptyProvider:
        def enrich_account(self, identifier):
            return None

        def search_buying_signals(self, identifier):
            return None

        def get_crm_record(self, identifier):
            return None

        def get_call_transcripts(self, identifier):
            return None

    toolkit = Toolkit(EmptyProvider())
    assert toolkit.enrich_account("x").data == {}
    assert toolkit.search_buying_signals("x").data == []
    assert toolkit.get_crm_record("x").data == {}
    assert toolkit.get_call_transcripts("x").data == []


def test_provider_errors_propagate() -> None:
    class DownProvider(MockProvider):
        def get_crm_record(self, identifier):
            raise ConnectionError("CRM is down")

    with pytest.raises(ConnectionError, match="CRM is down"):
        Toolkit(DownProvider()).get_crm_record("northwind")
