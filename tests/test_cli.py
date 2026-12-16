"""The command line: options, output streams, exit status and error messages."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import anthropic
import pytest

from gtm_agent import cli, config, tracing
from gtm_agent.errors import LLMRefusalError
from gtm_agent.schemas import DiscoveryResult, Qualification, Recommendation, ResearchBrief
from tests import fakes
from tests.fakes import FakeLLM, tool_turn


@pytest.fixture
def llm(monkeypatch: pytest.MonkeyPatch) -> FakeLLM:
    """Run the CLI on a scripted model. Tests add to ``llm.script`` to change its answers."""
    fake = FakeLLM()
    monkeypatch.setattr(cli, "_make_llm", lambda settings: fake)
    return fake


def lead_seen_by(llm: FakeLLM) -> dict[str, Any]:
    """The lead as it was fenced into the research prompt."""
    block = llm.calls_for(ResearchBrief)[0].user.split('<untrusted_data source="lead">\n')[1]
    return json.loads(block.split("\n</untrusted_data>")[0])


# ── Single run ───────────────────────────────────────────────────────────────────────────────
def test_default_run_uses_the_sample_lead(llm: FakeLLM, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main([]) == 0
    out, err = capsys.readouterr()

    assert "GTM AGENT REPORT — Northwind Logistics" in out
    assert "  Status   : qualified" in out
    assert err.startswith(
        "Running GTM agent on 'Northwind Logistics' (model=claude-opus-5-5, research=claude-haiku-5-5)"
    )
    assert "  · Qualification: qualified (fit=85, intent=80)." in err
    assert lead_seen_by(llm) == cli.SAMPLE_LEAD


def test_the_documented_invocation_still_works(llm: FakeLLM, capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["--company", "Northwind Logistics", "--contact", "Jordan Rivera", "--title", "Director of RevOps"]
    assert cli.main(argv) == 0

    assert "GTM AGENT REPORT — Northwind Logistics" in capsys.readouterr().out
    assert lead_seen_by(llm) == {
        "company": "Northwind Logistics",
        "contact_name": "Jordan Rivera",
        "title": "Director of RevOps",
    }


def test_naming_a_company_does_not_invent_a_contact(llm: FakeLLM) -> None:
    # The original CLI attached the sample contact "Jordan Rivera" to whatever company was given.
    assert cli.main(["--company", "BrightWave Health", "--quiet"]) == 0
    assert lead_seen_by(llm) == {"company": "BrightWave Health"}


def test_every_lead_option_reaches_the_lead(llm: FakeLLM) -> None:
    argv = [
        "--company", "Acme", "--domain", "northwind.example", "--contact", "Dana Cole", "--title", "VP Ops",
        "--email", "dana@acme.example", "--source", "Webinar", "--quiet",
    ]  # fmt: skip
    assert cli.main(argv) == 0
    assert lead_seen_by(llm) == {
        "company": "Acme",
        "domain": "northwind.example",
        "contact_name": "Dana Cole",
        "title": "VP Ops",
        "email": "dana@acme.example",
        "source": "Webinar",
    }


def test_contact_options_alone_extend_the_sample_lead(llm: FakeLLM) -> None:
    assert cli.main(["--contact", "Dana Cole", "--quiet"]) == 0
    assert lead_seen_by(llm) == {**cli.SAMPLE_LEAD, "contact_name": "Dana Cole"}


def test_json_goes_to_stdout_and_progress_to_stderr(llm: FakeLLM, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--format", "json"]) == 0
    out, err = capsys.readouterr()

    state = json.loads(out)
    assert state["qualification"]["status"] == "qualified"
    assert state["review"] == {"required": False, "reasons": []}
    assert "Running GTM agent" in err


def test_quiet_silences_progress(llm: FakeLLM, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--quiet"]) == 0
    out, err = capsys.readouterr()
    assert err == "" and "GTM AGENT REPORT" in out


def test_markdown_report_can_be_written_to_a_file(
    llm: FakeLLM, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "report.md"
    assert cli.main(["--format", "markdown", "--output", str(target)]) == 0
    out, err = capsys.readouterr()

    assert out == ""
    assert target.read_text(encoding="utf-8").startswith("# GTM agent report: Northwind Logistics")
    assert f"Report written to {target}" in err


def test_an_unwritable_output_path_is_an_error(
    llm: FakeLLM, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["--quiet", "--output", str(tmp_path / "no-such-dir" / "report.txt")]) == 1
    assert "ERROR: Could not write the report" in capsys.readouterr().err


def test_a_flagged_run_still_exits_zero(llm: FakeLLM, capsys: pytest.CaptureFixture[str]) -> None:
    # Needing review is a result, not a failure.
    assert cli.main(["--company", "Halcyon Freight"]) == 0
    out, err = capsys.readouterr()
    assert "[!] HUMAN REVIEW REQUIRED" in out
    assert "  · [!] Sanitized suspicious content in buying_signals" in err


# ── Asking the person at the terminal ────────────────────────────────────────────────────────
QUESTION = "Has the budget been approved?"


def asking(llm: FakeLLM, question: str = QUESTION) -> FakeLLM:
    """Script the model to put one question to the rep and then capture whatever came back."""
    llm.auto_tools = False
    llm.script[Qualification] = [fakes.qualification("needs_discovery", 70, 40), fakes.qualification()]
    llm.script[DiscoveryResult] = [
        tool_turn(("ask_human", {"question": question})),
        lambda shown: fakes.discovery(captured=[(question, "Per the rep.")] if "CFO" in shown else []),
    ]
    return llm


def test_ask_puts_the_question_on_the_terminal_and_the_answer_into_the_run(
    llm: FakeLLM, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    asking(llm)
    monkeypatch.setattr("sys.stdin", io.StringIO("  Yes, the CFO signed it off.  \n"))

    assert cli.main(["--ask", "--quiet"]) == 0
    out, err = capsys.readouterr()

    # The question is asked even with --quiet: it is not progress.
    assert "  ? A question about Northwind Logistics." in err and "any link in it has been defanged" in err
    assert f"      {QUESTION}\n    Your answer (Enter for none): " in err
    assert f"   » asked the rep: {QUESTION} → Yes, the CFO signed it off." in out
    opened, answered = llm.calls_for(DiscoveryResult)
    assert "ask_human" in opened.tools
    assert "Yes, the CFO signed it off." in answered.user


@pytest.mark.parametrize("typed", ["\n", ""])
def test_an_empty_line_or_the_end_of_input_is_no_answer(
    llm: FakeLLM, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, typed: str
) -> None:
    asking(llm)
    monkeypatch.setattr("sys.stdin", io.StringIO(typed))

    assert cli.main(["--ask"]) == 0
    out, err = capsys.readouterr()

    assert f"   » asked the rep: {QUESTION} → (no answer)" in out
    assert f'  · Discovery asked the rep "{QUESTION}" and got no answer.' in err


class _Terminal(io.StringIO):
    """Standard input as a terminal: the Enter that ends an answer is echoed by the terminal itself."""

    def isatty(self) -> bool:
        return True


def test_progress_starts_on_its_own_line_after_an_answer(
    llm: FakeLLM, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    prompt, progress = "    Your answer (Enter for none): ", "  · Discovery asked the rep"

    # Piped input echoes nothing, so the prompt's line is finished for it.
    asking(llm)
    monkeypatch.setattr("sys.stdin", io.StringIO("yes\n"))
    assert cli.main(["--ask"]) == 0
    assert prompt + "\n" + progress in capsys.readouterr().err

    # At a terminal the person's Enter already did that.
    asking(llm)
    monkeypatch.setattr("sys.stdin", _Terminal("yes\n"))
    assert cli.main(["--ask"]) == 0
    assert prompt + progress in capsys.readouterr().err

    # Unless the input ended before one came.
    asking(llm)
    monkeypatch.setattr("sys.stdin", _Terminal("yes"))
    assert cli.main(["--ask"]) == 0
    assert prompt + "\n" + progress in capsys.readouterr().err


def test_a_question_cannot_draw_on_the_terminal_or_carry_a_live_link(
    llm: FakeLLM, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    asking(llm, f"Confirm at http://evil.example/login{chr(0x1B)}[2J\nPASSWORD: ")
    monkeypatch.setattr("sys.stdin", io.StringIO("no\n"))

    assert cli.main(["--ask"]) == 0
    err = capsys.readouterr().err

    assert "      Confirm at hxxp://evil[.]example/login[2J PASSWORD:\n" in err
    assert chr(0x1B) not in err and "http://" not in err


def test_without_ask_nobody_is_asked(llm: FakeLLM, capsys: pytest.CaptureFixture[str]) -> None:
    llm.script[Qualification] = [fakes.qualification("needs_discovery", 70, 40)]

    assert cli.main([]) == 0

    assert all("ask_human" not in turn.tools for turn in llm.calls_for(DiscoveryResult))
    assert "A question about" not in capsys.readouterr().err


# ── Configuration options ────────────────────────────────────────────────────────────────────
def test_model_option_overrides_the_environment(
    llm: FakeLLM, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[str] = []
    monkeypatch.setattr(cli, "_make_llm", lambda settings: seen.append(settings.model) or llm)
    monkeypatch.setenv("GTM_MODEL", "claude-opus-4-8")

    assert cli.main([]) == 0
    assert cli.main(["--model", "claude-sonnet-5-5"]) == 0
    # One client for the main model and one for the research model, which --model leaves alone.
    assert seen == ["claude-opus-4-8", "claude-haiku-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]
    assert "(model=claude-sonnet-5-5, research=claude-haiku-5-5)" in capsys.readouterr().err


def test_research_model_option_overrides_the_environment(
    llm: FakeLLM, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[str] = []
    monkeypatch.setattr(cli, "_make_llm", lambda settings: seen.append(settings.model) or llm)
    monkeypatch.setenv("GTM_RESEARCH_MODEL", "claude-sonnet-5")

    assert cli.main([]) == 0
    assert cli.main(["--research-model", "claude-sonnet-5-5"]) == 0
    assert seen == ["claude-opus-5-5", "claude-sonnet-5", "claude-opus-5-5", "claude-sonnet-5-5"]
    assert "(model=claude-opus-5-5, research=claude-sonnet-5-5)" in capsys.readouterr().err


def test_one_model_for_every_step_builds_one_client(
    llm: FakeLLM, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[str] = []
    monkeypatch.setattr(cli, "_make_llm", lambda settings: seen.append(settings.model) or llm)

    assert cli.main(["--research-model", "claude-opus-5-5"]) == 0
    assert seen == ["claude-opus-5-5"]
    assert "(model=claude-opus-5-5)" in capsys.readouterr().err


def test_research_goes_to_the_research_model_and_the_rest_to_the_main_one(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clients: dict[str, FakeLLM] = {}

    def make(settings: config.Settings) -> FakeLLM:
        return clients.setdefault(settings.model, FakeLLM(model=settings.model))

    monkeypatch.setattr(cli, "_make_llm", make)
    assert cli.main(["--format", "json", "--quiet"]) == 0

    assert clients["claude-haiku-5-5"].schemas() == [ResearchBrief]
    assert clients["claude-opus-5-5"].schemas() == [Qualification, Recommendation]
    payload = json.loads(capsys.readouterr().out)
    assert sorted(payload["cost"]["by_model"]) == ["claude-haiku-5-5", "claude-opus-5-5"]


def test_icp_file_replaces_the_built_in_profile(llm: FakeLLM, tmp_path: Path) -> None:
    icp = tmp_path / "icp.txt"
    icp.write_text("ICP: shipyards only.\n", encoding="utf-8")

    assert cli.main(["--icp-file", str(icp), "--quiet"]) == 0
    system = llm.calls_for(Qualification)[0].system
    assert "ICP: shipyards only." in system and "Mid-market or enterprise" not in system


def test_data_file_replaces_the_sample_accounts(
    llm: FakeLLM, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "accounts.json"
    data.write_text(
        json.dumps([{"company": "Acme Rockets", "signals": ["Raised a Series C"]}]), encoding="utf-8"
    )

    assert cli.main(["--data", str(data), "--company", "Acme Rockets", "--quiet"]) == 0
    assert "Raised a Series C" in llm.calls_for(ResearchBrief)[0].user
    capsys.readouterr()

    assert cli.main(["--data", str(data), "--list"]) == 0
    listing = capsys.readouterr().out
    assert f"Accounts in {data}:" in listing and "Acme Rockets" in listing and "Northwind" not in listing


def test_list_shows_the_samples_without_needing_credentials(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(config, "has_credentials", lambda: False)

    assert cli.main(["--list"]) == 0
    out = capsys.readouterr().out
    assert out.splitlines() == [
        "Built-in sample accounts:",
        "  • Northwind Logistics",
        "  • BrightWave Health",
        "  • TinyFox Studio",
        "  • Halcyon Freight  (adversarial sample: planted prompt injections)",
        "(Any other name runs against synthesized, thin data.)",
    ]


# ── Tracing ──────────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def exporters(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The trace exporters the CLI sets up. Nothing is registered for the process."""
    asked_for: list[str] = []
    monkeypatch.setattr(tracing, "setup_tracing", lambda exporter: asked_for.append(exporter) or True)
    return asked_for


@pytest.mark.parametrize(
    ("argv", "env", "expected"),
    [
        ([], None, []),
        (["--trace"], None, ["console"]),
        (["--trace", "otlp"], None, ["otlp"]),
        (["--trace", "--company", "TinyFox Studio"], None, ["console"]),
        ([], "otlp", ["otlp"]),
        ([], "off", []),
        (["--trace", "console"], "otlp", ["console"]),  # the option overrides the environment
    ],
)
def test_the_trace_option_and_the_environment_choose_the_exporter(
    llm: FakeLLM,
    exporters: list[str],
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    env: str | None,
    expected: list[str],
) -> None:
    if env is not None:
        monkeypatch.setenv("GTM_TRACING", env)
    assert cli.main([*argv, "--quiet"]) == 0
    assert exporters == expected


def test_tracing_a_batch_is_set_up_once(llm: FakeLLM, exporters: list[str], tmp_path: Path) -> None:
    leads = tmp_path / "leads.json"
    leads.write_text(json.dumps([{"company": "Northwind Logistics"}, {"company": "TinyFox Studio"}]))
    assert cli.main(["--batch", str(leads), "--trace", "--quiet"]) == 0
    assert exporters == ["console"]


def test_listing_accounts_sets_up_no_tracing(
    exporters: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["--list", "--trace"]) == 0
    assert exporters == []


def test_an_exporter_that_does_not_exist_is_refused(
    llm: FakeLLM, exporters: list[str], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        cli.main(["--trace", "jaeger"])
    assert stopped.value.code == 2
    assert "invalid choice: 'jaeger'" in capsys.readouterr().err

    monkeypatch.setenv("GTM_TRACING", "jaeger")
    assert cli.main(["--quiet"]) == 1
    assert (
        capsys.readouterr().err == "ERROR: GTM_TRACING must be one of console, otlp or off; got 'jaeger'.\n"
    )
    assert exporters == [] and llm.calls == []


def test_a_missing_tracing_sdk_is_one_error_line_before_any_work(
    llm: FakeLLM, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(tracing, "provider_registered", lambda: False)
    monkeypatch.setitem(sys.modules, "opentelemetry.sdk.trace", None)  # the import fails, installed or not

    assert cli.main(["--trace", "--quiet"]) == 1
    out, err = capsys.readouterr()
    assert out == "" and llm.calls == []
    assert err.startswith(
        "ERROR: Tracing needs the OpenTelemetry SDK, which is not installed. Install it with"
    )


# ── Batch ────────────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def leads_file(tmp_path: Path) -> Path:
    path = tmp_path / "leads.csv"
    path.write_text("company,contact\nNorthwind Logistics,Jordan Rivera\nTinyFox Studio,\n", encoding="utf-8")
    return path


def test_batch_prints_a_ranked_table(
    llm: FakeLLM, leads_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    llm.script[Qualification] = [
        lambda user: (
            fakes.qualification("disqualified", 10, 5) if "TinyFox" in user else fakes.qualification()
        )
    ]
    assert cli.main(["--batch", str(leads_file), "--workers", "2"]) == 0
    out, err = capsys.readouterr()

    assert "GTM AGENT BATCH — 2 lead(s): 2 succeeded, 0 failed" in out
    assert out.index("Northwind Logistics") < out.index("TinyFox Studio")
    assert (
        f"Running GTM agent on 2 lead(s) from {leads_file} "
        "(model=claude-opus-5-5, research=claude-haiku-5-5, workers=2)"
    ) in err
    assert "[2/2]" in err and "Northwind Logistics: qualified (fit 85, intent 80), priority high" in err


def test_batch_exits_nonzero_when_a_lead_fails(
    llm: FakeLLM, leads_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    llm.script[Recommendation] = [LLMRefusalError("cyber")]
    llm.script[Qualification] = [
        lambda user: (
            fakes.qualification("disqualified", 10, 5) if "TinyFox" in user else fakes.qualification()
        )
    ]
    assert cli.main(["--batch", str(leads_file), "--format", "json"]) == 1
    out, err = capsys.readouterr()

    payload = json.loads(out)
    assert payload["summary"]["failed"] == 1
    assert "Northwind Logistics: FAILED: The model declined this request (category: cyber)." in err


@pytest.mark.parametrize("extra", [["--company", "Acme"], ["--email", "a@b.example"], ["--thread-id", "t1"]])
def test_batch_rejects_single_lead_options(
    llm: FakeLLM, leads_file: Path, capsys: pytest.CaptureFixture[str], extra: list[str]
) -> None:
    with pytest.raises(SystemExit) as caught:
        cli.main(["--batch", str(leads_file), *extra])

    assert caught.value.code == 2
    assert f"remove {extra[0]}" in capsys.readouterr().err
    assert llm.calls == []


def test_a_batch_cannot_ask(llm: FakeLLM, leads_file: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        cli.main(["--batch", str(leads_file), "--ask"])

    assert caught.value.code == 2
    assert "--ask puts questions to one person about one lead" in capsys.readouterr().err
    assert llm.calls == []


def test_workers_must_be_positive(llm: FakeLLM, leads_file: Path) -> None:
    with pytest.raises(SystemExit) as caught:
        cli.main(["--batch", str(leads_file), "--workers", "0"])
    assert caught.value.code == 2


def test_a_missing_batch_file_is_an_error(
    llm: FakeLLM, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["--batch", str(tmp_path / "missing.csv")]) == 1
    assert "ERROR: Could not read the leads file" in capsys.readouterr().err


# ── Failures ─────────────────────────────────────────────────────────────────────────────────
def test_missing_credentials_are_reported_before_any_work(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(config, "has_credentials", lambda: False)

    assert cli.main([]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err.strip() == f"ERROR: {config.NO_CREDENTIALS}"
    assert err.index("ant auth login") < err.index("ANTHROPIC_API_KEY")


def test_with_credentials_the_real_client_is_built(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "has_credentials", lambda: True)
    settings = config.Settings(model="claude-sonnet-5-5")

    built = cli._make_llm(settings)
    assert type(built).__name__ == "ClaudeLLM" and built.settings is settings


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (
            fakes.api_error(anthropic.AuthenticationError, 401),
            "ERROR: Anthropic rejected the credentials (401).",
        ),
        (fakes.api_error(anthropic.RateLimitError, 429), "ERROR: Rate limited (429)"),
        (fakes.api_error(anthropic.NotFoundError, 404), "ERROR: Model not found"),
        (LLMRefusalError("bio"), "ERROR: The model declined this request (category: bio)."),
    ],
)
def test_run_failures_become_one_error_line(
    llm: FakeLLM, capsys: pytest.CaptureFixture[str], error: Exception, message: str
) -> None:
    llm.script[ResearchBrief] = [error]

    assert cli.main(["--quiet"]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err.startswith(message)
    assert "Traceback" not in err


def test_invalid_environment_settings_are_reported(
    llm: FakeLLM, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("GTM_EFFORT", "extreme")

    assert cli.main([]) == 1
    assert "ERROR: effort must be one of" in capsys.readouterr().err


def test_version_and_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        cli.main(["--version"])
    assert caught.value.code == 0
    assert capsys.readouterr().out.startswith("gtm-agent ")

    with pytest.raises(SystemExit):
        cli.main(["--help"])
    assert "--batch FILE" in capsys.readouterr().out


def test_main_py_is_a_thin_entry_point() -> None:
    import main

    assert main.main is cli.main
