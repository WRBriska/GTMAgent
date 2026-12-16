"""Report rendering: terminal text, Markdown and JSON, for single runs and batches."""

from __future__ import annotations

import json
from typing import Any

import pytest

from gtm_agent import pricing, report, run_batch, run_gtm_agent
from gtm_agent.errors import LLMRefusalError
from gtm_agent.schemas import DiscoveryResult, Qualification, Recommendation
from tests import fakes
from tests.fakes import FakeLLM

NORTHWIND = {"company": "Northwind Logistics", "contact_name": "Jordan Rivera"}
ESC = chr(0x1B)
# The scripted model answers under this id, so its calls have a list price: every call is 100
# input and 20 output tokens, which is $0.0008 on this model.
MODEL = "claude-opus-5-5"


@pytest.fixture
def qualified(make_graph) -> dict[str, Any]:
    llm = FakeLLM(
        {
            Qualification: [
                fakes.qualification("needs_discovery", 70, 40, missing_info=["Budget"]),
                fakes.qualification(),
            ],
            DiscoveryResult: fakes.discovery(
                captured=[("Who owns the budget?", "The CFO")], open_questions=["What is the timeline?"]
            ),
        },
        model=MODEL,
    )
    return run_gtm_agent(NORTHWIND, graph=make_graph(llm))


@pytest.fixture
def disqualified(make_graph) -> dict[str, Any]:
    llm = FakeLLM({Qualification: fakes.qualification("disqualified", 10, 5)})
    return run_gtm_agent({"company": "TinyFox Studio"}, graph=make_graph(llm))


@pytest.fixture
def flagged(make_graph) -> dict[str, Any]:
    llm = FakeLLM({Recommendation: fakes.recommendation(outreach_body="Pay at http://evil.example/invoice")})
    return run_gtm_agent({"company": "Halcyon Freight"}, graph=make_graph(llm))


# ── Single run, text ─────────────────────────────────────────────────────────────────────────
def test_text_report_has_every_section(qualified: dict[str, Any]) -> None:
    text = report.render_text(qualified)

    for expected in (
        "GTM AGENT REPORT — Northwind Logistics",
        "[Research]",
        "  Industry : Logistics",
        "   • signal: Hiring RevOps roles",
        "[Qualification]",
        "  Status   : qualified",
        "  Fit      : 85/100   Intent: 80/100",
        "[Discovery]",
        "   ✓ Who owns the budget? → The CFO",
        "   ? open: What is the timeline?",
        "[Recommendation]",
        "  Priority : high",
        "  Draft outreach — Subject: Order-to-cash before peak season",
        "  Hi Jordan,",
        "  Shall we find 30 minutes? [scheduling link]",
        "  Talking points:",
        "RUN LOG",
        "  · Researched Northwind Logistics: 4 buying-signal record(s) on file.",
        "  Usage: 6 model call(s), 600 input + 120 output tokens\n"
        "  Cost : about $0.0048 at list prices (claude-opus-5-5)\n",
    ):
        assert expected in text
    assert "HUMAN REVIEW" not in text
    assert text.endswith("\n")


def test_text_report_for_a_disqualified_account(disqualified: dict[str, Any]) -> None:
    text = report.render_text(disqualified)

    assert "  Status   : disqualified" in text
    assert "  None — account was disqualified." in text
    assert "[Discovery]" not in text


def test_text_report_leads_with_the_review_banner(flagged: dict[str, Any]) -> None:
    text = report.render_text(flagged)

    banner = text.index("[!] HUMAN REVIEW REQUIRED")
    assert banner < text.index("[Research]")
    assert "   • Suspicious content in crm_record: an instruction-override phrase was neutralized." in text
    assert (
        "   • Output guard removed an unapproved link hxxp://evil[.]example/invoice from outreach_body."
        in text
    )
    assert "http://evil.example" not in text
    assert "  Pay at [link removed]" in text


def test_text_report_strips_control_characters() -> None:
    state = {
        "lead": {"company": f"Acme{ESC}[31m Corp"},
        "qualification": {"status": "qualified", "rationale": f"fine{chr(7)}"},
        "log": [f"line{ESC}[2J"],
    }
    text = report.render_text(state)

    assert ESC not in text and chr(7) not in text
    assert "GTM AGENT REPORT — Acme[31m Corp" in text


def test_text_report_tolerates_an_empty_state() -> None:
    text = report.render_text({})
    assert "GTM AGENT REPORT — Unknown" in text
    assert "  None." in text
    assert "Usage" not in text and "Cost" not in text


# ── Questions put to a person ────────────────────────────────────────────────────────────────
ASKED = {
    "lead": {"company": "Northwind Logistics"},
    "qualification": {"status": "qualified", "fit_score": 80, "intent_score": 85},
    "discovery": {"summary": "Budget confirmed by the rep.", "captured": [], "open_questions": []},
    "questions_asked": [
        {"round": 1, "question": "Has the budget been approved?", "answer": "Yes, by the CFO."},
        {"round": 1, "question": "Who signs [the form](http://evil.example)?", "answer": None},
    ],
}
WAITING = {
    "lead": {"company": "Northwind Logistics"},
    "qualification": {"status": "needs_discovery", "fit_score": 70, "intent_score": 40},
    "stage": "discovery",
    "pending_question": "Has the budget been approved?",
    "questions_asked": [{"round": 1, "question": "Who decides?", "answer": "The CFO."}],
}


def test_reports_show_what_a_person_was_asked_and_what_they_said() -> None:
    text = report.render_text(ASKED)
    assert "   » asked the rep: Has the budget been approved? → Yes, by the CFO." in text
    assert "   » asked the rep: Who signs [the form](http://evil.example)? → (no answer)" in text
    assert "WAITING" not in text

    markdown = report.render_markdown(ASKED)
    assert "**Asked the rep**\n\n- Has the budget been approved?: Yes, by the CFO." in markdown
    assert "- Who signs \\[the form\\](http://evil.example)?: (no answer)" in markdown  # cannot form a link


def test_a_run_that_is_waiting_says_so_first() -> None:
    text = report.render_text(WAITING)
    assert text.index("[?] WAITING FOR AN ANSWER. This run stopped to ask a person:") < text.index(
        "[Research]"
    )
    assert "   • Has the budget been approved?" in text
    assert "[Discovery]\n   » asked the rep: Who decides? → The CFO." in text  # before any round has closed
    assert "  None yet — the run is waiting for an answer." in text

    markdown = report.render_markdown(WAITING)
    assert markdown.index("> **Waiting for an answer.**") < markdown.index("## Research")
    assert "> - Has the budget been approved?" in markdown
    assert "## Discovery\n\n**Asked the rep**\n\n- Who decides?: The CFO." in markdown
    assert "None yet. The run is waiting for an answer." in markdown

    assert report.summarize(WAITING) == "needs_discovery (fit 70, intent 40), WAITING FOR AN ANSWER"
    assert json.loads(report.render_json(WAITING))["pending_question"] == "Has the budget been approved?"


# ── Single run, Markdown and JSON ────────────────────────────────────────────────────────────
def test_markdown_report_has_every_section(qualified: dict[str, Any]) -> None:
    text = report.render_markdown(qualified)

    for expected in (
        "# GTM agent report: Northwind Logistics",
        "## Research",
        "- **Industry:** Logistics",
        "  - Hiring RevOps roles",
        "## Qualification",
        "- **Status:** qualified",
        "## Discovery",
        "- Who owns the budget?: The CFO",
        "- What is the timeline?",
        "## Recommendation",
        "**Subject:** Order-to-cash before peak season",
        "~~~text\nHi Jordan,\nShall we find 30 minutes? [scheduling link]\n~~~",
        "### Talking points",
        "## Run log",
        "Usage: 6 model call(s), 600 input + 120 output tokens\n\n"
        "Cost: about $0.0048 at list prices (claude-opus-5-5)\n",
    ):
        assert expected in text
    assert "Human review required" not in text


def test_markdown_report_flags_review(flagged: dict[str, Any]) -> None:
    text = report.render_markdown(flagged)
    assert "> **Human review required** before anyone acts on this report." in text
    assert "> - Output guard removed an unapproved link" in text


def test_markdown_cannot_be_turned_into_links_images_or_html() -> None:
    state = {
        "lead": {"company": "Acme"},
        "research": {"company_overview": "See ![logo](http://evil.example/p.png) <img src=x> `code` | cell"},
        "qualification": {"status": "qualified", "rationale": "line one\n# not a heading"},
        "recommendation": {"outreach_body": "Hello\n~~~\n# escaped the fence?", "priority": "high"},
    }
    text = report.render_markdown(state)

    assert "![logo](" not in text and "<img" not in text
    assert r"!\[logo\](http://evil.example/p.png) &lt;img src=x&gt; \`code\` \| cell" in text
    assert "- **Rationale:** line one # not a heading" in text
    assert text.count("~~~") == 2  # the body could not close its own fence


def test_json_report_is_the_state_and_what_it_cost(qualified: dict[str, Any]) -> None:
    payload = json.loads(report.render_json(qualified))

    assert payload.pop("cost") == {
        "usd": 0.0048,
        "by_model": {MODEL: 0.0048},
        "unpriced_models": [],
        "prices_as_of": pricing.PRICES_AS_OF,
    }
    assert payload == qualified
    assert payload["usage_by_model"][MODEL]["llm_calls"] == 6


def test_json_report_keeps_non_ascii_text_readable() -> None:
    assert "Zoë" in report.render_json({"lead": {"company": "Zoë & Co"}})


# ── Helpers ──────────────────────────────────────────────────────────────────────────────────
def test_summarize(qualified: dict[str, Any], disqualified: dict[str, Any], flagged: dict[str, Any]) -> None:
    assert report.summarize(qualified) == "qualified (fit 85, intent 80), priority high"
    assert report.summarize(disqualified) == "disqualified (fit 10, intent 5)"
    assert report.summarize(flagged).endswith(", REVIEW REQUIRED")
    assert report.summarize({}) == "no verdict (fit ?, intent ?)"


def test_format_usage() -> None:
    assert report.format_usage(None) == ""
    assert report.format_usage({}) == ""
    assert report.format_usage({"llm_calls": 2, "input_tokens": 12345, "output_tokens": 678}) == (
        "2 model call(s), 12,345 input + 678 output tokens"
    )
    cached = {"llm_calls": 1, "input_tokens": 10, "output_tokens": 5, "cache_read_input_tokens": 4000}
    # The input figure is the whole prompt, so a cached run compares with an uncached one.
    assert report.format_usage(cached) == (
        "1 model call(s), 4,010 input + 5 output tokens "
        "(of the input, 4,000 read from the prompt cache and 0 written to it)"
    )
    written = {**cached, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 900}
    assert "910 input" in report.format_usage(written)
    assert "0 read from the prompt cache and 900 written to it" in report.format_usage(written)


def by_model(**costs: Any) -> dict[str, dict[str, Any]]:
    """Per-model usage with the given costs; ``None`` stands for a model with no price on file."""
    return {
        model.replace("_", "-"): {"llm_calls": 1} if cost is None else {"llm_calls": 1, "cost_usd": cost}
        for model, cost in costs.items()
    }


def test_format_cost() -> None:
    assert report.format_cost(None) == ""
    assert report.format_cost({}) == ""
    assert report.format_cost(by_model(claude_opus_5_5=0.0987)) == (
        "about $0.0987 at list prices (claude-opus-5-5)"
    )
    # With more than one model, each one's share is shown.
    assert report.format_cost(by_model(claude_opus_5_5=0.0983, claude_haiku_5_5=0.0004)) == (
        "about $0.0987 at list prices (claude-opus-5-5 $0.0983, claude-haiku-5-5 $0.0004)"
    )


def test_a_cost_never_hides_what_it_leaves_out() -> None:
    # A model with no price on file is named, not guessed at and not dropped in silence.
    assert report.format_cost(by_model(claude_opus_5_5=0.05, my_model=None)) == (
        "about $0.0500 at list prices (claude-opus-5-5); not counting my-model (no price on file)"
    )
    assert report.format_cost(by_model(my_model=None, other=None)) == (
        "not estimated: no list price on file for my-model, other"
    )
    # A batch says how many leads the average is over and which runs it could not count.
    assert report.format_cost(by_model(claude_opus_5_5=1.5), leads=3, not_counted=2) == (
        "about $1.50 at list prices, $0.5000 a lead (claude-opus-5-5); 2 failed run(s) not counted"
    )


def test_a_model_id_cannot_draw_on_the_terminal_or_form_a_link() -> None:
    # The id comes from whatever model client was plugged in.
    state = {"usage_by_model": {f"[x](http://evil.example){ESC}[2J": {"llm_calls": 1, "cost_usd": 0.01}}}

    assert ESC not in report.render_text(state)
    markdown = report.render_markdown(state)
    assert "\\[x\\](http://evil.example)" in markdown and ESC not in markdown


def test_a_run_on_a_model_without_a_price_says_that_it_has_no_estimate(make_graph) -> None:
    state = run_gtm_agent({"company": "TinyFox Studio"}, graph=make_graph(FakeLLM()))

    assert "  Cost : not estimated: no list price on file for fake-model\n" in report.render_text(state)
    assert json.loads(report.render_json(state))["cost"]["unpriced_models"] == ["fake-model"]


def test_company_name_falls_back_through_the_available_fields() -> None:
    assert report.company_name({"lead": {"company": "Acme", "domain": "acme.example"}}) == "Acme"
    enriched = {
        "lead": {"domain": "acme.example"},
        "research": {"raw": {"firmographics": {"company": "Acme Inc"}}},
    }
    assert report.company_name(enriched) == "Acme Inc"
    assert report.company_name({"lead": {"domain": "acme.example"}}) == "acme.example"
    assert report.company_name({}) == "Unknown"


# ── Batch ────────────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def batch(make_graph) -> list[Any]:
    def qualify(user: str) -> Any:
        if "TinyFox" in user:
            return LLMRefusalError("cyber")
        if "BrightWave" in user:
            return fakes.qualification("disqualified", 20, 10)
        return fakes.qualification("qualified", 90, 95)

    llm = FakeLLM({Qualification: qualify}, model=MODEL)
    leads = [
        {"company": name}
        for name in ("BrightWave Health", "TinyFox Studio", "Halcyon Freight", "Northwind Logistics")
    ]
    return run_batch(leads, graph=make_graph(llm))


def test_batch_text_is_a_ranked_table_with_failures_listed(batch: list[Any]) -> None:
    lines = report.render_batch_text(batch).splitlines()

    assert "GTM AGENT BATCH — 4 lead(s): 3 succeeded, 1 failed, 1 flagged for human review" in lines
    header = next(line for line in lines if line.lstrip().startswith("#"))
    assert header.split() == [
        "#",
        "Company",
        "Status",
        "Fit",
        "Intent",
        "Priority",
        "Review",
        "Cost",
        "Next",
        "best",
        "action",
    ]
    rows = lines[lines.index(header) + 1 : lines.index(header) + 4]
    assert [row.split()[0] for row in rows] == ["1", "2", "3"]
    assert "Halcyon Freight" in rows[0] and "YES" in rows[0]  # ties keep input order
    assert "Northwind Logistics" in rows[1] and "YES" not in rows[1]
    assert "BrightWave Health" in rows[2] and "disqualified" in rows[2]
    # Each lead with what it cost: three model calls for a qualified lead, two for the other.
    assert ["$0.0024" in row for row in rows] == [True, True, False] and "$0.0016" in rows[2]
    assert "Failed:" in lines
    assert "  · TinyFox Studio: The model declined this request (category: cyber)." in lines
    assert lines[-2:] == [
        "Usage: 8 model call(s), 800 input + 160 output tokens",
        "Cost : about $0.0064 at list prices, $0.0021 a lead (claude-opus-5-5); 1 failed run(s) not counted",
    ]


def test_batch_markdown_is_a_ranked_table(batch: list[Any]) -> None:
    text = report.render_batch_markdown(batch)

    assert "4 lead(s): 3 succeeded, 1 failed, 1 flagged for human review." in text
    assert (
        "| 1 | Halcyon Freight | qualified | 90 | 95 | high | **yes** | $0.0024 | Book a scoping call with the CFO. |"
        in text
    )
    assert "| 3 | BrightWave Health | disqualified | 20 | 10 | - |  | $0.0016 | - |" in text
    assert "- TinyFox Studio: The model declined this request (category: cyber)." in text
    assert text.endswith(
        "\n\nCost: about $0.0064 at list prices, $0.0021 a lead (claude-opus-5-5); 1 failed run(s) not counted\n"
    )


def test_batch_json_is_ranked_and_summarized(batch: list[Any]) -> None:
    payload = json.loads(report.render_batch_json(batch))

    assert payload["summary"] == {
        "leads": 4,
        "succeeded": 3,
        "failed": 1,
        "review_required": 1,
        "usage": {"llm_calls": 8, "input_tokens": 800, "output_tokens": 160},
        "usage_by_model": {
            MODEL: {
                "llm_calls": 8,
                "input_tokens": 800,
                "output_tokens": 160,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
                "cost_usd": 0.0064,
            }
        },
        "cost": {
            "usd": 0.0064,
            "by_model": {MODEL: 0.0064},
            "unpriced_models": [],
            "prices_as_of": pricing.PRICES_AS_OF,
            "per_lead_usd": 0.002133,  # over the three runs that finished
        },
    }
    assert [entry["cost_usd"] for entry in payload["results"]] == [0.0024, 0.0024, 0.0016, None]
    assert [(entry["rank"], entry["company"], entry["ok"]) for entry in payload["results"]] == [
        (1, "Halcyon Freight", True),
        (2, "Northwind Logistics", True),
        (3, "BrightWave Health", True),
        (4, "TinyFox Studio", False),
    ]
    assert payload["results"][3]["state"] is None
    assert payload["results"][0]["state"]["review"]["required"] is True


def test_batch_reports_tolerate_an_empty_batch() -> None:
    assert "0 lead(s): 0 succeeded, 0 failed" in report.render_batch_text([])
    assert "Cost" not in report.render_batch_text([]) + report.render_batch_markdown([])
    empty = json.loads(report.render_batch_json([]))
    assert empty["results"] == [] and empty["summary"]["cost"]["per_lead_usd"] is None
