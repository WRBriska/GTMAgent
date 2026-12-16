"""The files under examples/ stay loadable and consistent with the built-in sample accounts."""

from __future__ import annotations

from pathlib import Path

from gtm_agent import MockProvider, config, load_leads, mock_data, run_batch
from tests.fakes import FakeLLM

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def test_example_leads_cover_the_sample_accounts() -> None:
    leads = load_leads(EXAMPLES / "leads.csv")

    assert [lead["company"] for lead in leads] == mock_data.known_accounts()
    assert leads[0] == {
        "company": "Northwind Logistics",
        "domain": "northwind.example",
        "contact_name": "Jordan Rivera",
        "title": "Director of RevOps",
        "email": "jordan@northwind.example",
        "source": "Inbound demo request",
    }
    # Every example lead resolves to a real sample record, not a synthesized one.
    for lead in leads:
        assert mock_data.lookup(lead.get("domain") or lead["company"]) is not None


def test_example_accounts_load_and_run() -> None:
    provider = MockProvider.from_json(EXAMPLES / "accounts.json")
    assert provider.known_accounts() == ["Acme Rockets", "Lumen Dental Group"]
    assert len(provider.get_crm_history("Lumen Dental Group")) == 2

    leads = [{"company": name} for name in provider.known_accounts()]
    results = run_batch(leads, provider=provider, llm=FakeLLM())
    assert all(result.ok for result in results)
    assert results[0].state["research"]["raw"]["firmographics"]["employees"] == 900


def test_example_icp_is_usable() -> None:
    assert config.read_icp_file(EXAMPLES / "icp.txt").startswith("Ideal Customer Profile (ICP):")
