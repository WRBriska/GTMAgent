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
import json
import platform
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import anthropic

import gtm_agent
from gtm_agent import ClaudeLLM, Settings, StructuredLLM, build_graph, config, run_gtm_agent
from gtm_agent.errors import (
    ConfigError,
    GTMAgentError,
    LLMOutputError,
    LLMRefusalError,
    LLMTruncatedError,
    describe_error,
)

from . import metrics
from .dataset import LEADS_FILE, Case, DatasetError, dataset_digest, load_cases, provider_for, select

RESULTS_DIR = Path(__file__).parent / "results" / "status"
RUNS_FILE = "runs.jsonl"
ERRORS_FILE = "errors.jsonl"
CONFIG_FILE = "config.json"
SUMMARY_FILE = "summary.json"
REPORT_FILE = "REPORT.md"

DEFAULT_REPEATS = 3
DEFAULT_WORKERS = 6
# More patient than the SDK's defaults: a batch of parallel runs should ride out a rate limit
# instead of losing the run.
API_MAX_RETRIES = 5
API_TIMEOUT_SECONDS = 180.0

# What must match for old rows and new rows to belong in one result.
_COMPARABLE = ("model", "effort", "max_discovery_rounds", "mode", "dataset_digest")

# Failures that would repeat for every lead. The first one stops new runs from starting.
_FATAL_ERRORS = (
    ConfigError,
    anthropic.AuthenticationError,
    anthropic.PermissionDeniedError,
    anthropic.NotFoundError,
)

RowCallback = Callable[[dict[str, Any]], None]


class EvalError(Exception):
    """The eval cannot run, or a run came back without what the eval scores."""


# ── One run ──────────────────────────────────────────────────────────────────────────────────
def classify_error(exc: BaseException) -> str:
    """Why a run produced no verdict, as a short class for ``errors.jsonl``."""
    if isinstance(exc, LLMRefusalError):
        return "refusal"
    if isinstance(exc, LLMTruncatedError):
        return "truncated"
    if isinstance(exc, LLMOutputError):
        return "bad_output"
    if isinstance(exc, anthropic.APITimeoutError):
        return "timeout"
    if isinstance(exc, anthropic.RateLimitError):
        return "rate_limit"
    if isinstance(exc, anthropic.APIError):
        return "api_error"
    if isinstance(exc, ConfigError):
        return "config"
    return "harness_error"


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
        "rationale": final.get("rationale", ""),
        "missing_info": final.get("missing_info", []),
        "security_events": len(state.get("security_events") or []),
        "usage": usage,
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

    ``on_row`` and ``on_error`` are called in the calling thread as each run finishes, so the
    caller can write results to disk one at a time. A failure that would repeat for every lead
    (bad credentials, unknown model) stops new runs from starting; those are counted in
    ``not_started``.
    """
    if repeats < 1 or workers < 1:
        raise ValueError("repeats and workers must be at least 1.")
    done = set(skip)
    # Repeat by repeat, so an interrupted run has covered every lead before repeating any.
    todo = [
        (case, repeat) for repeat in range(1, repeats + 1) for case in cases if (case.id, repeat) not in done
    ]
    stop = threading.Event()

    def _attempt(case: Case, repeat: int) -> tuple[str, dict[str, Any]] | None:
        if stop.is_set():
            return None
        try:
            return "row", run_case(graph, case, repeat, full=full)
        except Exception as exc:  # one lead's failure must not take the eval down
            if isinstance(exc, _FATAL_ERRORS):
                stop.set()
            return "error", {
                "case_id": case.id,
                "repeat": repeat,
                "error_class": classify_error(exc),
                "error": describe_error(exc),
            }

    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    not_started = 0
    pool = ThreadPoolExecutor(max_workers=min(workers, max(1, len(todo))), thread_name_prefix="gtm-eval")
    try:
        futures = [pool.submit(_attempt, case, repeat) for case, repeat in todo]
        for future in as_completed(futures):
            outcome = future.result()
            if outcome is None:
                not_started += 1
                continue
            kind, record = outcome
            if kind == "row":
                rows.append(record)
                if on_row is not None:
                    on_row(record)
            else:
                errors.append(record)
                if on_error is not None:
                    on_error(record)
    except BaseException:
        stop.set()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=True)
    return rows, errors, not_started


# ── Files ────────────────────────────────────────────────────────────────────────────────────
def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _append(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def _git_commit() -> str | None:
    """The checked-out commit, with ``+changes`` when the tree is dirty; ``None`` outside git."""
    root = Path(__file__).resolve().parent.parent
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True, timeout=10
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if head.returncode != 0:
        return None
    return head.stdout.strip() + ("+changes" if dirty.stdout.strip() else "")


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def describe_run(
    settings: Settings, *, cases_file: Path, case_count: int, repeats: int, workers: int, full: bool
) -> dict[str, Any]:
    """What is being run, for ``config.json`` and the head of the report."""
    return {
        "model": settings.model,
        "effort": settings.effort,
        "max_tokens": settings.max_tokens,
        "max_discovery_rounds": settings.max_discovery_rounds,
        "refusal_fallback": settings.refusal_fallback,
        "custom_icp": settings.icp is not None,
        "mode": "full" if full else "verdict",
        "repeats": repeats,
        "workers": workers,
        "dataset_file": cases_file.name,
        "dataset_digest": dataset_digest(cases_file),
        "cases": case_count,
        "commit": _git_commit(),
        "versions": {
            "gtm_agent": gtm_agent.__version__,
            "anthropic": _package_version("anthropic"),
            "langgraph": _package_version("langgraph"),
            "python": platform.python_version(),
        },
    }


# ── Report ───────────────────────────────────────────────────────────────────────────────────
def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def _num(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _fraction(tally: dict[str, Any]) -> str:
    return f"{tally['correct']}/{tally['total']} ({_pct(tally['rate'])})"


def _table(header: Sequence[str], rows: Iterable[Sequence[Any]], align: str = "") -> list[str]:
    marks = [
        ":--" if position >= len(align) or align[position] == "l" else "--:"
        for position in range(len(header))
    ]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(marks) + " |"]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return lines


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
    effort = run.get("effort") or "model default"

    lines = [
        f"# Status eval: {name}",
        "",
        f"- Model: `{run.get('model')}` (effort: {effort}), at most {run.get('max_discovery_rounds')} "
        "discovery round(s).",
        f"- Runs: {summary['leads']} leads x {summary['repeats']} repeat(s) = {summary['runs']} scored runs; "
        f"each run {mode}.",
        f"- Dataset: `{run.get('dataset_file')}` (fingerprint `{run.get('dataset_digest')}`). "
        f"Code: commit `{run.get('commit')}`, gtm-agent {run.get('versions', {}).get('gtm_agent')}, "
        f"anthropic {run.get('versions', {}).get('anthropic')}.",
        f"- Started {run.get('started')}, finished {run.get('finished')}.",
        f"- Runs that failed before a verdict: {len(errors)}. They are listed at the end and are not scored.",
        "",
        "## Is the status right?",
        "",
        *_table(
            ("Measure", "Result"),
            [
                ("Runs with the expected status", _fraction(summary["accuracy"])),
                (
                    "Leads whose majority status is the expected one",
                    f"{_fraction(majority)}"
                    + (f", 95% interval {_pct(interval[0])} to {_pct(interval[1])}" if interval else ""),
                ),
                (
                    "Per repeat",
                    ", ".join(_pct(entry["rate"]) for entry in summary["per_repeat"]),
                ),
                (
                    f"Always answering `{baseline['status']}`",
                    _pct(baseline["rate"]),
                ),
            ],
        ),
        "",
        "By category (what each one tests is in `evals/README.md`):",
        "",
        *_table(
            ("Category", "Leads", "Runs correct", "Majority correct", "Same status every repeat"),
            [
                (
                    f"`{category}`",
                    entry["leads"],
                    _fraction(entry["runs"]),
                    _fraction(entry["majority_vote"]),
                    f"{entry['stable_leads']}/{entry['leads']}",
                )
                for category, entry in summary["by_category"].items()
            ],
            align="lrrrr",
        ),
        "",
        "By status, over runs:",
        "",
        *_table(
            ("Status", "Expected", "Predicted", "Precision", "Recall"),
            [
                (
                    f"`{status}`",
                    entry["support"],
                    entry["predicted"],
                    _pct(entry["precision"]),
                    _pct(entry["recall"]),
                )
                for status, entry in summary["by_class"].items()
            ],
            align="lrrrr",
        ),
        "",
        "Confusion matrix (rows: expected, columns: what the agent said):",
        "",
        *_table(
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
        f"{stability['leads']} of {summary['leads']} leads ({_pct(stability['rate'])}) got the same "
        "status in every repeat."
        + (
            f" Leads that flipped: {', '.join(f'`{case_id}`' for case_id in stability['unstable'])}."
            if stability["unstable"]
            else ""
        ),
        "",
        "## Do the scores move?",
        "",
        "Standard deviation and range of each score across a lead's repeats (0-100 scale):",
        "",
    ]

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
                cells.append(f"{_num(value['value'])} (`{value['case_id']}`)")
            elif key in ("identical", "within_5", "within_10"):
                cells.append(f"{value['leads']}/{summary['scores'][score]['leads']} ({_pct(value['rate'])})")
            else:
                cells.append(_num(value))
        spread_rows.append((label, *cells))
    lines += _table(("", "fit_score", "intent_score"), spread_rows, align="lrr")

    lines += [
        "",
        "Mean score by expected status:",
        "",
        *_table(
            ("Expected status", "Runs", "Mean fit_score", "Mean intent_score"),
            [
                (f"`{status}`", entry["runs"], _num(entry["fit_score"]), _num(entry["intent_score"]))
                for status, entry in summary["mean_scores_by_expected"].items()
            ],
            align="lrrr",
        ),
        "",
        "## Misses",
        "",
    ]
    if summary["misses"]:
        lines += _table(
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

    usage = summary["usage"]
    lines += [
        "",
        "## Usage",
        "",
        *_table(
            ("", "Total", "Per run"),
            [
                ("Model calls", usage["total"]["llm_calls"], _num(usage["per_run"]["llm_calls"], 2)),
                (
                    "Input tokens",
                    f"{usage['total']['input_tokens']:,}",
                    _num(usage["per_run"]["input_tokens"], 0),
                ),
                (
                    "Output tokens",
                    f"{usage['total']['output_tokens']:,}",
                    _num(usage["per_run"]["output_tokens"], 0),
                ),
            ],
            align="lrr",
        ),
        "",
        f"Seconds per run: mean {_num(usage['seconds']['mean'])}, median {_num(usage['seconds']['median'])}, "
        f"longest {_num(usage['seconds']['max'])}.",
    ]

    if errors:
        lines += [
            "",
            "## Runs that failed",
            "",
            *_table(
                ("Lead", "Repeat", "Class", "Error"),
                [(f"`{e['case_id']}`", e["repeat"], e["error_class"], e["error"]) for e in errors],
            ),
        ]
    return "\n".join(lines) + "\n"


def write_report(out_dir: Path) -> dict[str, Any]:
    """Recompute ``summary.json`` and ``REPORT.md`` from the rows on disk. Returns the summary."""
    rows = read_jsonl(out_dir / RUNS_FILE)
    if not rows:
        raise EvalError(f"{out_dir} has no scored runs.")
    scored = {(row["case_id"], row["repeat"]) for row in rows}
    # An error is superseded once the same run has succeeded on a later attempt.
    errors = [e for e in read_jsonl(out_dir / ERRORS_FILE) if (e["case_id"], e["repeat"]) not in scored]
    run = (
        json.loads((out_dir / CONFIG_FILE).read_text(encoding="utf-8"))
        if (out_dir / CONFIG_FILE).exists()
        else {}
    )
    summary = metrics.summarize(rows)
    _write_json(
        out_dir / SUMMARY_FILE, {"name": out_dir.name, "run": run, "summary": summary, "errors": errors}
    )
    (out_dir / REPORT_FILE).write_text(
        render_report(out_dir.name, run, summary, errors), encoding="utf-8", newline="\n"
    )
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
        "--resume", action="store_true", help="Continue a result directory that already has runs."
    )
    parser.add_argument(
        "--report", metavar="DIR", help="Recompute the summary and report of a result directory, and exit."
    )
    return parser


def _make_llm(settings: Settings) -> StructuredLLM:
    """The live model client. Tests replace this."""
    if not config.has_credentials():
        raise ConfigError(config.NO_CREDENTIALS)
    client = anthropic.Anthropic(max_retries=API_MAX_RETRIES, timeout=API_TIMEOUT_SECONDS)
    return ClaudeLLM(settings, client=client)


def _split(value: str | None) -> list[str]:
    return [part.strip() for part in (value or "").split(",") if part.strip()]


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _headline(summary: dict[str, Any]) -> str:
    fit, intent = summary["scores"]["fit_score"], summary["scores"]["intent_score"]
    spread = (
        f"; score SD fit {_num(fit.get('mean_sd'))}, intent {_num(intent.get('mean_sd'))}"
        if fit.get("leads")
        else ""
    )
    return (
        f"{_fraction(summary['accuracy'])} runs correct; majority status right on "
        f"{_fraction(summary['majority_vote'])} leads; same status every repeat on "
        f"{summary['stability']['leads']}/{summary['leads']}{spread}"
    )


def _run(args: argparse.Namespace) -> int:
    cases_file = Path(args.cases)
    cases = select(
        load_cases(cases_file), ids=_split(args.only), categories=_split(args.category), limit=args.limit
    )
    if not cases:
        raise EvalError("No cases selected.")
    settings = Settings.from_env().with_overrides(model=args.model)
    run = describe_run(
        settings,
        cases_file=cases_file,
        case_count=len(cases),
        repeats=args.repeats,
        workers=args.workers,
        full=args.full,
    )

    out_dir = Path(args.out) / (args.name or datetime.now().strftime("%Y%m%d-%H%M%S"))
    existing = read_jsonl(out_dir / RUNS_FILE)
    if existing and not args.resume:
        raise EvalError(f"{out_dir} already has results. Pass --resume to continue it, or another --name.")
    if existing:
        previous = json.loads((out_dir / CONFIG_FILE).read_text(encoding="utf-8"))
        changed = [key for key in _COMPARABLE if previous.get(key) != run.get(key)]
        if changed:
            raise EvalError(
                f"{out_dir} was produced with a different {', '.join(changed)}; its rows cannot be mixed "
                "with new ones. Use another --name."
            )
        run["started"] = previous.get("started")
    else:
        run["started"] = _now()
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_json(out_dir / CONFIG_FILE, run)

    graph = build_graph(settings=settings, provider=provider_for(cases), llm=_make_llm(settings))
    skip = {(row["case_id"], row["repeat"]) for row in existing}
    total = len(cases) * args.repeats - len(skip)
    print(
        f"Status eval '{out_dir.name}': {len(cases)} lead(s) x {args.repeats} repeat(s) on {settings.model}"
        f" ({total} run(s) to do, {args.workers} at a time).",
        file=sys.stderr,
    )
    finished = 0

    def on_row(row: dict[str, Any]) -> None:
        nonlocal finished
        finished += 1
        _append(out_dir / RUNS_FILE, row)
        mark = "ok  " if row["correct"] else "MISS"
        print(
            f"  [{finished}/{total}] {mark} {row['case_id']} #{row['repeat']}: {row['status']} "
            f"(fit {row['fit_score']}, intent {row['intent_score']}; expected {row['expected']})",
            file=sys.stderr,
        )

    def on_error(record: dict[str, Any]) -> None:
        nonlocal finished
        finished += 1
        _append(out_dir / ERRORS_FILE, record)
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

    run["finished"] = _now()
    _write_json(out_dir / CONFIG_FILE, run)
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
