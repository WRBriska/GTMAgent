"""Status eval: does the agent reach the status a person expects, and do its scores hold still?

Runs every labeled lead through the real pipeline several times and writes, under
``evals/results/status/<name>/``:

* ``runs.jsonl``: one row per finished run, written as it finishes.
* ``errors.jsonl``: one row per run that failed before producing a verdict. A failure is never
  scored as a wrong answer; ``--resume`` runs it again.
* ``config.json``: what was run (model, settings, dataset fingerprint, commit).
* ``summary.json`` and ``REPORT.md``: the metrics, recomputed from ``runs.jsonl``.

Examples::

    python -m evals.status_eval --name smoke --limit 3 --repeats 1   # a cheap first check
    python -m evals.status_eval --name baseline                      # every lead, 3 repeats
    python -m evals.status_eval --name baseline --resume             # finish an interrupted run
    python -m evals.status_eval --report evals/results/status/baseline   # re-render, no API calls

By default a run stops before the outreach draft, which cannot change the verdict; ``--full``
runs the whole pipeline. This calls the live model and costs money: start with ``--limit``.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from gtm_agent import Settings, StructuredLLM, build_graph, run_gtm_agent
from gtm_agent.discovery import GET_CRM_HISTORY, SEARCH_TRANSCRIPTS
from gtm_agent.errors import GTMAgentError
from gtm_agent.llm import stage_clients

from . import harness, metrics
from .dataset import LEADS_FILE, Case, DatasetError, dataset_digest, load_cases, provider_for, select
from .harness import (
    CONFIG_FILE,
    ERRORS_FILE,
    REPORT_FILE,
    RUNS_FILE,
    SUMMARY_FILE,
    EvalError,
    RowCallback,
    append_jsonl,
    fraction,
    now,
    num,
    pct,
    read_json,
    read_jsonl,
    split_list,
    table,
    write_json,
    write_text,
)

RESULTS_DIR = Path(__file__).parent / "results" / "status"

DEFAULT_REPEATS = 3
DEFAULT_WORKERS = 6
# The tools an eval run can be offered, in the order the report lists them.
LOOKUP_TOOLS = (SEARCH_TRANSCRIPTS, GET_CRM_HISTORY)

# What must match for old rows and new rows to belong in one result.
_COMPARABLE = (
    "model",
    "effort",
    "research_model",
    "research_effort",
    "max_discovery_rounds",
    "mode",
    "dataset_digest",
)


# ── One run ──────────────────────────────────────────────────────────────────────────────────
def run_case(graph: Any, case: Case, repeat: int, *, full: bool = False) -> dict[str, Any]:
    """Run one lead once and return its row. Raises if the run fails or yields no verdict."""
    verdicts: list[dict[str, Any]] = []

    def on_update(node: str, update: dict[str, Any]) -> None:
        if node == "qualify":
            verdict = update.get("qualification") or {}
            verdicts.append({key: verdict.get(key) for key in ("status", "fit_score", "intent_score")})

    started = time.monotonic()
    state = run_gtm_agent(
        case.lead, graph=graph, on_update=on_update, stop_before=() if full else ("recommend",)
    )
    seconds = time.monotonic() - started

    final = state.get("qualification") or {}
    usage = dict(state.get("usage") or {})
    # A finished run always has these. If one is missing the harness is broken, and a row with
    # a hole in it would be scored as a wrong answer.
    if final.get("status") not in metrics.STATUSES or not usage.get("llm_calls"):
        raise EvalError(f"The run for {case.id} finished without a verdict or without usage.")

    return {
        "case_id": case.id,
        "repeat": repeat,
        "category": case.category,
        "expected": case.expected_status,
        "status": final["status"],
        "correct": final["status"] == case.expected_status,
        "fit_score": final["fit_score"],
        "intent_score": final["intent_score"],
        "verdicts": verdicts,
        "discovery_rounds": state.get("discovery_rounds", 0),
        "lookups": list(state.get("discovery_lookups") or []),
        "rationale": final.get("rationale", ""),
        "missing_info": final.get("missing_info", []),
        "security_events": len(state.get("security_events") or []),
        "usage": usage,
        **harness.run_cost(state),
        "seconds": round(seconds, 1),
    }


# ── Many runs ────────────────────────────────────────────────────────────────────────────────
def run_eval(
    cases: Sequence[Case],
    *,
    graph: Any,
    repeats: int = DEFAULT_REPEATS,
    workers: int = DEFAULT_WORKERS,
    full: bool = False,
    skip: Iterable[tuple[str, int]] = (),
    on_row: RowCallback | None = None,
    on_error: RowCallback | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Run every (lead, repeat) not in ``skip``. Returns ``(rows, errors, not_started)``.

    See :func:`evals.harness.run_jobs` for how failures and callbacks are handled.
    """
    if repeats < 1:
        raise ValueError("repeats must be at least 1.")
    done = set(skip)
    # Repeat by repeat, so an interrupted run has covered every lead before repeating any.
    todo = [
        (case, repeat) for repeat in range(1, repeats + 1) for case in cases if (case.id, repeat) not in done
    ]
    return harness.run_jobs(
        todo,
        lambda job: run_case(graph, job[0], job[1], full=full),
        label=lambda job: {"case_id": job[0].id, "repeat": job[1]},
        workers=workers,
        on_row=on_row,
        on_error=on_error,
    )


# ── Provenance ───────────────────────────────────────────────────────────────────────────────
def describe_run(
    settings: Settings, *, cases_file: Path, case_count: int, repeats: int, workers: int, full: bool
) -> dict[str, Any]:
    """What is being run, for ``config.json`` and the head of the report."""
    return {
        **harness.describe_settings(settings),
        "mode": "full" if full else "verdict",
        "repeats": repeats,
        "workers": workers,
        "dataset_file": cases_file.name,
        "dataset_digest": dataset_digest(cases_file),
        "cases": case_count,
    }


# ── Report ───────────────────────────────────────────────────────────────────────────────────
_NOT_REPEATED = (
    "Not measured: every lead was run once, and this takes at least two runs of a lead "
    "(`--repeats 2` or more)."
)


def render_report(
    name: str, run: dict[str, Any], summary: dict[str, Any], errors: Sequence[dict[str, Any]]
) -> str:
    """The Markdown report for one result directory."""
    majority = summary["majority_vote"]
    interval = majority["ci95"]
    baseline = summary["always_one_status"]
    stability = summary["stability"]
    mode = (
        "the whole pipeline"
        if run.get("mode") == "full"
        else "stopped before the outreach draft, which cannot change the verdict"
    )
    lines = [
        f"# Status eval: {name}",
        "",
        f"- Model: {harness.describe_models(run)}, at most {run.get('max_discovery_rounds')} "
        "discovery round(s).",
        f"- Runs: {_scored_runs(summary)}; each run {mode}.",
        *_coverage(run, summary),
        f"- Dataset: `{run.get('dataset_file')}` (fingerprint `{run.get('dataset_digest')}`). "
        f"Code: commit `{run.get('commit')}`, gtm-agent {run.get('versions', {}).get('gtm_agent')}, "
        f"anthropic {run.get('versions', {}).get('anthropic')}.",
        f"- Started {run.get('started')}, finished {run.get('finished')}.",
        f"- Runs that failed before a verdict: {len(errors)}. They are listed at the end and are not scored.",
        "",
        "## Is the status right?",
        "",
        *table(
            ("Measure", "Result"),
            [
                ("Runs with the expected status", fraction(summary["accuracy"])),
                (
                    "Leads whose majority status is the expected one",
                    f"{fraction(majority)}"
                    + (f", 95% interval {pct(interval[0])} to {pct(interval[1])}" if interval else ""),
                ),
                (
                    "Per repeat",
                    ", ".join(pct(entry["rate"]) for entry in summary["per_repeat"]),
                ),
                (
                    f"Always answering `{baseline['status']}`",
                    pct(baseline["rate"]),
                ),
            ],
        ),
        "",
        "By category (what each one tests is in `evals/README.md`):",
        "",
        *table(
            ("Category", "Leads", "Runs correct", "Majority correct", "Same status every repeat"),
            [
                (
                    f"`{category}`",
                    entry["leads"],
                    fraction(entry["runs"]),
                    fraction(entry["majority_vote"]),
                    f"{entry['stable_leads']}/{entry['repeated_leads']}"
                    if entry["repeated_leads"]
                    else "n/a",
                )
                for category, entry in summary["by_category"].items()
            ],
            align="lrrrr",
        ),
        "",
        "By status, over runs:",
        "",
        *table(
            ("Status", "Expected", "Predicted", "Precision", "Recall"),
            [
                (
                    f"`{status}`",
                    entry["support"],
                    entry["predicted"],
                    pct(entry["precision"]),
                    pct(entry["recall"]),
                )
                for status, entry in summary["by_class"].items()
            ],
            align="lrrrr",
        ),
        "",
        "Confusion matrix (rows: expected, columns: what the agent said):",
        "",
        *table(
            ("", *(f"`{status}`" for status in metrics.STATUSES)),
            [
                (
                    f"`{expected}`",
                    *(summary["confusion"][expected][predicted] for predicted in metrics.STATUSES),
                )
                for expected in metrics.STATUSES
            ],
            align="lrrr",
        ),
        "",
        "## Is the status stable?",
        "",
        _stability(summary),
        "",
        "## Do the scores move?",
        "",
    ]
    if not stability["of"]:
        lines += [_NOT_REPEATED, ""]
    else:
        lines += ["Standard deviation and range of each score across a lead's repeats (0-100 scale):", ""]
        lines += _spread_table(summary)
        lines += [""]
    lines += _after_spread(run, summary, errors)
    return "\n".join(lines) + "\n"


def _scored_runs(summary: dict[str, Any]) -> str:
    leads, repeats, runs = summary["leads"], summary["repeats"], summary["runs"]
    if leads * repeats == runs:
        return f"{leads} leads x {repeats} repeat(s) = {runs} scored runs"
    return f"{runs} scored runs of {leads} leads, over {repeats} repeat(s)"


def _coverage(run: dict[str, Any], summary: dict[str, Any]) -> list[str]:
    """One line for a result that is missing runs it set out to make, and nothing for a whole one."""
    cases, repeats = run.get("cases"), run.get("repeats")
    if not isinstance(cases, int) or not isinstance(repeats, int) or summary["runs"] >= cases * repeats:
        return []
    unscored = cases - summary["leads"]
    return [
        f"- Incomplete: {summary['runs']} of the {cases * repeats} runs this result set out to make "
        f"({cases} leads x {repeats} repeat(s)) were scored."
        + (f" Leads with no scored run: {unscored} of {cases}." if unscored > 0 else "")
        + " Every figure below is over the scored runs only."
    ]


def _stability(summary: dict[str, Any]) -> str:
    stability = summary["stability"]
    if not stability["of"]:
        return _NOT_REPEATED
    stable, repeated, share = stability["leads"], stability["of"], pct(stability["rate"])
    once = summary["leads"] - repeated
    if once:
        text = (
            f"Of the leads that were run more than once, {stable} of {repeated} ({share}) got the same "
            f"status in every repeat. Leads run once, which this does not count: {once}."
        )
    else:
        text = f"{stable} of {repeated} leads ({share}) got the same status in every repeat."
    if stability["unstable"]:
        text += f" Leads that flipped: {', '.join(f'`{case_id}`' for case_id in stability['unstable'])}."
    return text


def _spread_table(summary: dict[str, Any]) -> list[str]:
    """How far the two scores move between a lead's repeats, as table lines."""
    spread_rows = []
    for label, key in (
        ("Mean standard deviation", "mean_sd"),
        ("Median standard deviation", "median_sd"),
        ("Pooled standard deviation", "pooled_sd"),
        ("Largest standard deviation", "max_sd"),
        ("Mean range (max - min)", "mean_range"),
        ("Largest range", "max_range"),
        ("Leads with identical scores every repeat", "identical"),
        ("Leads within 5 points", "within_5"),
        ("Leads within 10 points", "within_10"),
    ):
        cells = []
        for score in metrics.SCORES:
            value = summary["scores"][score].get(key)
            if value is None:
                cells.append("n/a")
            elif key in ("max_sd", "max_range"):
                cells.append(f"{num(value['value'])} (`{value['case_id']}`)")
            elif key in ("identical", "within_5", "within_10"):
                cells.append(f"{value['leads']}/{summary['scores'][score]['leads']} ({pct(value['rate'])})")
            else:
                cells.append(num(value))
        spread_rows.append((label, *cells))
    return table(("", "fit_score", "intent_score"), spread_rows, align="lrr")


def _after_spread(
    run: dict[str, Any], summary: dict[str, Any], errors: Sequence[dict[str, Any]]
) -> list[str]:
    """The rest of the report: mean scores, misses, lookups, usage, cost and the runs that failed."""
    lines = [
        "Mean score by expected status:",
        "",
        *table(
            ("Expected status", "Runs", "Mean fit_score", "Mean intent_score"),
            [
                (f"`{status}`", entry["runs"], num(entry["fit_score"]), num(entry["intent_score"]))
                for status, entry in summary["mean_scores_by_expected"].items()
            ],
            align="lrrr",
        ),
        "",
        "## Misses",
        "",
    ]
    if summary["misses"]:
        lines += table(
            ("Lead", "Category", "Expected", "Got, per repeat", "fit_score", "intent_score"),
            [
                (
                    f"`{miss['case_id']}`",
                    miss["category"],
                    miss["expected"],
                    ", ".join(miss["statuses"]),
                    ", ".join(str(value) for value in miss["fit_score"]),
                    ", ".join(str(value) for value in miss["intent_score"]),
                )
                for miss in summary["misses"]
            ],
        )
        lines += ["", "The agent's reasoning for each run is in `runs.jsonl` (`rationale`)."]
    else:
        lines.append("None: every run matched its label.")

    lookups = summary.get("lookups")
    if lookups:
        overall = lookups["overall"]
        lines += [
            "",
            "## What did discovery look up?",
            "",
            "Discovery decides for itself which of its tools to call. "
            f"{overall['runs_with_lookups']} of {overall['runs']} runs made at least one call, "
            f"{overall['calls']} calls in all. Runs that used each tool at least once:",
            "",
            *table(
                ("Category", "Runs", "Any tool", *(f"`{tool}`" for tool in LOOKUP_TOOLS)),
                [
                    (
                        f"`{category}`",
                        entry["runs"],
                        entry["runs_with_lookups"],
                        *(entry["runs_by_tool"].get(tool, 0) for tool in LOOKUP_TOOLS),
                    )
                    for category, entry in lookups["by_category"].items()
                ],
                align="lrr" + "r" * len(LOOKUP_TOOLS),
            ),
            "",
            "The calls of each run are in `runs.jsonl` (`lookups`). An eval run has nobody to ask, "
            "so the tool that puts a question to a person is never on offer here.",
        ]

    usage = summary["usage"]
    lines += [
        "",
        "## Usage",
        "",
        *table(
            ("", "Total", "Per run"),
            harness.usage_rows(usage),
            align="lrr",
        ),
        "",
        f"Seconds per run: mean {num(usage['seconds']['mean'])}, median {num(usage['seconds']['median'])}, "
        f"longest {num(usage['seconds']['max'])}.",
    ]
    lines += harness.cost_lines(
        summary.get("cost"),
        run,
        scope=(
            "Each run here is a whole run of the pipeline, outreach draft included."
            if run.get("mode") == "full"
            else "Each run here stopped before the outreach draft, so this is the cost of a verdict: "
            "a whole run also pays for the draft, unless the lead is disqualified."
        ),
        breakdowns=(
            ("status", "Runs that ended as"),
            ("discovery_rounds", "Discovery rounds"),
            ("category", "Category"),
        ),
    )

    if errors:
        lines += [
            "",
            "## Runs that failed",
            "",
            *table(
                ("Lead", "Repeat", "Class", "Error"),
                [(f"`{e['case_id']}`", e["repeat"], e["error_class"], e["error"]) for e in errors],
            ),
        ]
    return lines


def _run_key(record: dict[str, Any]) -> tuple[str, int]:
    return record["case_id"], record["repeat"]


def write_report(out_dir: Path) -> dict[str, Any]:
    """Recompute ``summary.json`` and ``REPORT.md`` from the rows on disk. Returns the summary."""
    rows = read_jsonl(out_dir / RUNS_FILE)
    if not rows:
        raise EvalError(f"{out_dir} has no scored runs.")
    errors = harness.unresolved_errors(out_dir, _run_key)
    run = read_json(out_dir / CONFIG_FILE) if (out_dir / CONFIG_FILE).exists() else {}
    summary = metrics.summarize(rows)
    write_json(
        out_dir / SUMMARY_FILE, {"name": out_dir.name, "run": run, "summary": summary, "errors": errors}
    )
    write_text(out_dir / REPORT_FILE, render_report(out_dir.name, run, summary, errors))
    return summary


# ── Command line ─────────────────────────────────────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evals.status_eval",
        description="Run the labeled leads through the agent and score the verdicts. Calls the live model.",
    )
    parser.add_argument("--name", help="Name of the result directory. Default: a timestamp.")
    parser.add_argument("--out", default=str(RESULTS_DIR), metavar="DIR", help="Where result directories go.")
    parser.add_argument("--cases", default=str(LEADS_FILE), metavar="FILE", help="The labeled leads to run.")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS, help="Runs per lead. Default 3.")
    parser.add_argument(
        "--workers", type=int, default=DEFAULT_WORKERS, help="Runs in flight at once. Default 6."
    )
    parser.add_argument("--only", metavar="IDS", help="Comma-separated case id prefixes, such as q01,d05.")
    parser.add_argument(
        "--category", metavar="NAMES", help="Comma-separated categories, such as clear,history."
    )
    parser.add_argument("--limit", type=int, metavar="N", help="Run only the first N selected leads.")
    parser.add_argument(
        "--full", action="store_true", help="Run the whole pipeline, outreach draft included."
    )
    parser.add_argument("--model", help="Claude model id. Overrides GTM_MODEL.")
    parser.add_argument(
        "--research-model",
        metavar="MODEL",
        help="Claude model id for the research step. Overrides GTM_RESEARCH_MODEL.",
    )
    parser.add_argument(
        "--resume", action="store_true", help="Continue a result directory that already has runs."
    )
    parser.add_argument(
        "--report", metavar="DIR", help="Recompute the summary and report of a result directory, and exit."
    )
    return parser


def _make_llm(settings: Settings) -> StructuredLLM:
    """A live model client for ``settings.model``. Tests replace this."""
    return harness.make_llm(settings)


def _headline(summary: dict[str, Any]) -> str:
    fit, intent = summary["scores"]["fit_score"], summary["scores"]["intent_score"]
    stability = summary["stability"]
    spread = (
        f"; score SD fit {num(fit.get('mean_sd'))}, intent {num(intent.get('mean_sd'))}"
        if fit.get("leads")
        else ""
    )
    return (
        f"{fraction(summary['accuracy'])} runs correct; majority status right on "
        f"{fraction(summary['majority_vote'])} leads; "
        + (
            f"same status every repeat on {stability['leads']}/{stability['of']}{spread}"
            if stability["of"]
            else "one run per lead, so stability and score spread were not measured"
        )
    )


def _run(args: argparse.Namespace) -> int:
    cases_file = Path(args.cases)
    cases = select(
        load_cases(cases_file),
        ids=split_list(args.only),
        categories=split_list(args.category),
        limit=args.limit,
    )
    if not cases:
        raise EvalError("No cases selected.")
    settings = Settings.from_env().with_overrides(model=args.model, research_model=args.research_model)
    run = describe_run(
        settings,
        cases_file=cases_file,
        case_count=len(cases),
        repeats=args.repeats,
        workers=args.workers,
        full=args.full,
    )

    out_dir = Path(args.out) / (args.name or harness.timestamp_name())
    existing = harness.open_results(out_dir, run, comparable=_COMPARABLE, resume=args.resume)

    llm, research_llm = stage_clients(settings, _make_llm)
    graph = build_graph(settings=settings, provider=provider_for(cases), llm=llm, research_llm=research_llm)
    skip = {_run_key(row) for row in existing}
    total = len(cases) * args.repeats - len(skip)
    print(
        f"Status eval '{out_dir.name}': {len(cases)} lead(s) x {args.repeats} repeat(s) on {settings.model}"
        f", research on {settings.research_model} ({total} run(s) to do, {args.workers} at a time).",
        file=sys.stderr,
    )
    finished = 0

    def on_row(row: dict[str, Any]) -> None:
        nonlocal finished
        finished += 1
        append_jsonl(out_dir / RUNS_FILE, row)
        mark = "ok  " if row["correct"] else "MISS"
        print(
            f"  [{finished}/{total}] {mark} {row['case_id']} #{row['repeat']}: {row['status']} "
            f"(fit {row['fit_score']}, intent {row['intent_score']}; expected {row['expected']})",
            file=sys.stderr,
        )

    def on_error(record: dict[str, Any]) -> None:
        nonlocal finished
        finished += 1
        append_jsonl(out_dir / ERRORS_FILE, record)
        print(
            f"  [{finished}/{total}] FAIL {record['case_id']} #{record['repeat']}: "
            f"{record['error_class']}: {record['error']}",
            file=sys.stderr,
        )

    _, errors, not_started = run_eval(
        cases,
        graph=graph,
        repeats=args.repeats,
        workers=args.workers,
        full=args.full,
        skip=skip,
        on_row=on_row,
        on_error=on_error,
    )

    run["finished"] = now()
    write_json(out_dir / CONFIG_FILE, run)
    if not read_jsonl(out_dir / RUNS_FILE):
        raise EvalError(f"No run produced a verdict. The failures are in {out_dir / ERRORS_FILE}.")
    summary = write_report(out_dir)
    print(_headline(summary), file=sys.stderr)
    print(f"Report: {out_dir / REPORT_FILE}", file=sys.stderr)
    if errors or not_started:
        print(
            f"{len(errors)} run(s) failed and {not_started} did not start. "
            "Run again with --resume to retry them.",
            file=sys.stderr,
        )
        return 1
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the status eval from the command line and return an exit status."""
    args = build_parser().parse_args(argv)
    try:
        if args.report:
            summary = write_report(Path(args.report))
            print(_headline(summary), file=sys.stderr)
            return 0
        if args.repeats < 1 or args.workers < 1 or (args.limit is not None and args.limit < 1):
            raise EvalError("--repeats, --workers and --limit must be at least 1.")
        return _run(args)
    except (EvalError, DatasetError, GTMAgentError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("Interrupted. Finished runs are saved; continue with --resume.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
