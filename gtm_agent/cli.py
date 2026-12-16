"""Command-line interface for the Go To Market agent.

Examples
--------
    python main.py                                    # the Northwind Logistics sample lead
    python main.py --company "BrightWave Health" --contact "Dana Cole" --title "VP Ops"
    python main.py --company "Halcyon Freight"        # sample with planted prompt injections
    python main.py --company "Lumen Dental Group" --data examples/accounts.json --ask
                                                      # let discovery put questions to you
    python main.py --batch examples/leads.csv         # run a file of leads and rank them
    python main.py --company "Acme" --data examples/accounts.json --format markdown --output acme.md
    python main.py --trace                            # also print a line per span of the run
    python main.py --list                             # show the available sample accounts

The report goes to standard output (or ``--output``); progress goes to standard error, so
``--format json`` can be piped. With ``--ask``, discovery's questions are put on standard error
and the answers are read from standard input, one line each. Exit status is 0 on success and 1
on failure; a batch fails if any lead in it failed.

Credentials come from ``ant auth login`` or ``ANTHROPIC_API_KEY`` (a ``.env`` file works).
"""

from __future__ import annotations

import argparse
import contextlib
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import anthropic

from . import __version__, config, mock_data, report, tracing
from .batch import DEFAULT_WORKERS, BatchResult, load_leads, run_batch
from .config import Settings
from .errors import ConfigError, GTMAgentError, describe_error
from .graph import build_graph, run_gtm_agent
from .llm import ClaudeLLM, StructuredLLM, stage_clients
from .tools import MockProvider

# Used when no lead is given on the command line.
SAMPLE_LEAD = {
    "company": "Northwind Logistics",
    "contact_name": "Jordan Rivera",
    "title": "Director of RevOps",
    "source": "Inbound demo request",
}

_LEAD_FLAGS = {
    "company": "company",
    "domain": "domain",
    "contact": "contact_name",
    "title": "title",
    "email": "email",
    "source": "source",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the Go To Market agent on a lead, or on a file of leads.",
        epilog="With no lead options, the Northwind Logistics sample lead is used.",
    )
    parser.add_argument("--version", action="version", version=f"gtm-agent {__version__}")
    parser.add_argument("--list", action="store_true", help="List the available sample accounts and exit.")

    lead = parser.add_argument_group("lead")
    lead.add_argument("--company", help="Company name (a domain also works).")
    lead.add_argument("--domain", help="Company domain. Used to look the account up when given.")
    lead.add_argument("--contact", help="Contact full name.")
    lead.add_argument("--title", help="Contact job title.")
    lead.add_argument("--email", help="Contact e-mail address.")
    lead.add_argument("--source", help="Lead source, such as 'Inbound demo request'.")
    lead.add_argument("--thread-id", help="Name for the run in the checkpointer. Default: a private one.")
    lead.add_argument(
        "--ask",
        action="store_true",
        help="Let discovery put questions to you here when the records cannot answer an open item.",
    )

    batch = parser.add_argument_group("batch")
    batch.add_argument(
        "--batch", metavar="FILE", help="Run every lead in a .csv or .json file and rank the results."
    )
    batch.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        metavar="N",
        help=f"Leads to run at once in a batch. Default {DEFAULT_WORKERS}.",
    )

    setup = parser.add_argument_group("configuration")
    setup.add_argument(
        "--data", metavar="FILE", help="JSON file of account records to use instead of the samples."
    )
    setup.add_argument("--icp-file", metavar="FILE", help="Text file with your ideal customer profile.")
    setup.add_argument("--model", help="Claude model id. Overrides GTM_MODEL.")
    setup.add_argument(
        "--research-model",
        metavar="MODEL",
        help="Claude model id for the research step. Overrides GTM_RESEARCH_MODEL.",
    )

    output = parser.add_argument_group("output")
    output.add_argument(
        "--format", choices=("text", "json", "markdown"), default="text", help="Report format."
    )
    output.add_argument(
        "--output", metavar="FILE", help="Write the report to FILE instead of standard output."
    )
    output.add_argument("--quiet", action="store_true", help="No progress lines on standard error.")
    output.add_argument(
        "--trace",
        nargs="?",
        const=tracing.EXPORTERS[0],
        choices=tracing.EXPORTERS,
        metavar="EXPORTER",
        help=(
            "Export OpenTelemetry spans of the run (names, timing, token counts and cost; no lead or "
            "model text). 'console', the default, prints a line per span on standard error; 'otlp' "
            f"sends them to an OTLP/HTTP endpoint. Overrides {tracing.ENV_VAR}."
        ),
    )
    return parser


def _make_llm(settings: Settings) -> StructuredLLM:
    """Build a model client for ``settings.model``. The one place the CLI needs credentials."""
    if not config.has_credentials():
        raise ConfigError(config.NO_CREDENTIALS)
    return ClaudeLLM(settings)


def _use_utf8_streams() -> None:
    """Render the report's Unicode glyphs correctly on legacy Windows console code pages."""
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(AttributeError, ValueError, OSError):
            stream.reconfigure(encoding="utf-8")  # type: ignore[union-attr]


def _progress(enabled: bool, message: str) -> None:
    if enabled:
        print(message, file=sys.stderr, flush=True)


def _models(settings: Settings) -> str:
    """The models a run uses, for the progress line."""
    if settings.research_model == settings.model:
        return f"model={settings.model}"
    return f"model={settings.model}, research={settings.research_model}"


def _ask_on_terminal(question: dict[str, Any]) -> str | None:
    """Put one of discovery's questions to whoever is at the terminal, and return what they type.

    An empty line, or no more input, means there is no answer. The prompt goes to standard
    error whatever ``--quiet`` says: it is a question, not progress.
    """
    # A terminal echoes the Enter that ends the answer. Piped input does not, and input that
    # ends without a newline never had one, so in both cases the prompt's line is finished here.
    try:
        echoed = sys.stdin.isatty()
    except (AttributeError, OSError, ValueError):
        echoed = False
    account = question.get("account") or "this account"
    print(
        f"\n  ? A question about {account}. The model wrote it after reading account data, "
        "so any link in it has been defanged:",
        file=sys.stderr,
    )
    print(f"      {question.get('question', '')}", file=sys.stderr)
    print("    Your answer (Enter for none): ", end="", file=sys.stderr, flush=True)
    try:
        line = sys.stdin.readline()
    except (OSError, ValueError):
        line = ""
    if not (echoed and line.endswith("\n")):
        print(file=sys.stderr)
    return line.strip() or None


def _lead_from_args(args: argparse.Namespace) -> dict[str, Any]:
    given = {field: getattr(args, flag) for flag, field in _LEAD_FLAGS.items() if getattr(args, flag)}
    if given.get("company") or given.get("domain"):
        return given
    # No account named: the sample lead, with any contact details from the command line on top.
    return {**SAMPLE_LEAD, **given}


def _emit(text: str, output: str | None, *, verbose: bool) -> None:
    if not output:
        sys.stdout.write(text)
        sys.stdout.flush()
        return
    try:
        Path(output).write_text(text, encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"Could not write the report to {output!r}: {exc.strerror or exc}.") from exc
    _progress(verbose, f"Report written to {output}")


def _list_accounts(provider: MockProvider, data_file: str | None) -> int:
    notes = {} if data_file else mock_data.account_notes()
    print(f"Accounts in {data_file}:" if data_file else "Built-in sample accounts:")
    for name in provider.known_accounts():
        note = notes.get(name)
        print(f"  • {name}  ({note})" if note else f"  • {name}")
    print("(Any other name runs against synthesized, thin data.)")
    return 0


def _run_single(args: argparse.Namespace, graph: Any, settings: Settings) -> int:
    verbose = not args.quiet
    lead = _lead_from_args(args)
    name = lead.get("company") or lead.get("domain")
    _progress(verbose, f"Running GTM agent on '{name}' ({_models(settings)})…")

    def on_update(_node: str, update: dict[str, Any]) -> None:
        for line in update.get("log") or []:
            _progress(verbose, f"  · {line}")

    state = run_gtm_agent(
        lead,
        thread_id=args.thread_id,
        graph=graph,
        on_update=on_update,
        on_question=_ask_on_terminal if args.ask else None,
    )
    renderer = {"text": report.render_text, "json": report.render_json, "markdown": report.render_markdown}
    _emit(renderer[args.format](state), args.output, verbose=verbose)
    return 0


def _run_batch(args: argparse.Namespace, graph: Any, settings: Settings) -> int:
    verbose = not args.quiet
    leads = load_leads(args.batch)
    total = len(leads)
    _progress(
        verbose,
        f"Running GTM agent on {total} lead(s) from {args.batch} "
        f"({_models(settings)}, workers={args.workers})…",
    )
    finished = 0

    def on_result(result: BatchResult) -> None:
        nonlocal finished
        finished += 1
        name = result.lead.get("company") or result.lead.get("domain") or f"lead #{result.index + 1}"
        outcome = report.summarize(result.state) if result.ok and result.state else f"FAILED: {result.error}"
        _progress(verbose, f"  [{finished}/{total}] {name}: {outcome}")

    results = run_batch(leads, graph=graph, max_workers=args.workers, on_result=on_result)
    renderer = {
        "text": report.render_batch_text,
        "json": report.render_batch_json,
        "markdown": report.render_batch_markdown,
    }
    _emit(renderer[args.format](results), args.output, verbose=verbose)
    return 0 if all(result.ok for result in results) else 1


def _dispatch(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    provider = MockProvider.from_json(args.data) if args.data else MockProvider()
    if args.list:
        return _list_accounts(provider, args.data)

    if args.batch:
        clashing = [f"--{flag}" for flag in (*_LEAD_FLAGS, "thread_id") if getattr(args, flag)]
        if clashing:
            parser.error(
                f"--batch reads its leads from the file; remove {', '.join(clashing).replace('_', '-')}."
            )
        if args.ask:
            parser.error("--ask puts questions to one person about one lead; remove it or --batch.")
    if args.workers < 1:
        parser.error("--workers must be at least 1.")

    settings = Settings.from_env().with_overrides(
        model=args.model,
        research_model=args.research_model,
        icp=config.read_icp_file(args.icp_file) if args.icp_file else None,
    )
    llm, research_llm = stage_clients(settings, _make_llm)
    exporter = args.trace or tracing.exporter_from_env()
    if exporter:
        tracing.setup_tracing(exporter)
    graph = build_graph(settings=settings, provider=provider, llm=llm, research_llm=research_llm)
    return _run_batch(args, graph, settings) if args.batch else _run_single(args, graph, settings)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return its exit status."""
    _use_utf8_streams()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _dispatch(args, parser)
    except (GTMAgentError, anthropic.APIError) as exc:
        print(f"ERROR: {describe_error(exc)}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
