"""Plumbing shared by the evals: parallel runs, result files, provenance and report tables.

Nothing here knows what is being measured. The rules it enforces are the ones that keep a
number trustworthy:

* A run that fails is recorded as an error with a class, never as a score.
* Results are written one row at a time, so an interrupted run loses nothing it paid for.
* A failure that would repeat for every case stops new runs from starting.
"""

from __future__ import annotations

import functools
import json
import platform
import subprocess
import sys
import threading
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, TypeVar

import anthropic

import gtm_agent
from gtm_agent import ClaudeLLM, Settings, StructuredLLM, config, pricing
from gtm_agent.errors import (
    ConfigError,
    LLMOutputError,
    LLMRefusalError,
    LLMTruncatedError,
    describe_error,
)

# The files of one result directory.
RUNS_FILE = "runs.jsonl"
ERRORS_FILE = "errors.jsonl"
CONFIG_FILE = "config.json"
SUMMARY_FILE = "summary.json"
REPORT_FILE = "REPORT.md"

# More patient than the SDK's defaults: a set of parallel runs should ride out a rate limit
# instead of losing the run.
API_MAX_RETRIES = 5
API_TIMEOUT_SECONDS = 180.0

# Failures that would repeat for every case. The first one stops new runs from starting.
FATAL_ERRORS = (
    ConfigError,
    anthropic.AuthenticationError,
    anthropic.PermissionDeniedError,
    anthropic.NotFoundError,
)

Job = TypeVar("Job")
RowCallback = Callable[[dict[str, Any]], None]


class EvalError(Exception):
    """The eval cannot run, or a run came back without what the eval scores."""


@functools.lru_cache(maxsize=1)
def _api_client() -> anthropic.Anthropic:
    """The one HTTP client behind every model client of an eval."""
    return anthropic.Anthropic(max_retries=API_MAX_RETRIES, timeout=API_TIMEOUT_SECONDS)


def make_llm(settings: Settings) -> StructuredLLM:
    """A live model client for ``settings.model``, as the evals use it."""
    if not config.has_credentials():
        raise ConfigError(config.NO_CREDENTIALS)
    return ClaudeLLM(settings, client=_api_client())


# ── Running ──────────────────────────────────────────────────────────────────────────────────
def classify_error(exc: BaseException) -> str:
    """Why a run produced no result, as a short class for ``errors.jsonl``."""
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


def recorded_error(exc: BaseException) -> str:
    """What ``errors.jsonl`` keeps of a failure.

    A result directory is published. Of an error the API answered with, it keeps the status
    code and the error type and not the message, which can name a request or say something
    about the account. The whole description is printed once, when the run fails.
    """
    fixed_text = (anthropic.AuthenticationError, anthropic.RateLimitError)
    if isinstance(exc, anthropic.APIStatusError) and not isinstance(exc, fixed_text):
        body = exc.body if isinstance(exc.body, Mapping) else {}
        error = body.get("error")
        kind = error.get("type") if isinstance(error, Mapping) else None
        return f"Anthropic API error {exc.status_code}" + (f" ({kind})" if isinstance(kind, str) else "")
    return describe_error(exc)


def run_jobs(
    jobs: Sequence[Job],
    run: Callable[[Job], dict[str, Any]],
    *,
    label: Callable[[Job], dict[str, Any]],
    workers: int,
    on_row: RowCallback | None = None,
    on_error: RowCallback | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
    """Run every job on a thread pool. Returns ``(rows, errors, not_started)``.

    ``run(job)`` returns the job's row or raises. A job that raises becomes an error record made
    of ``label(job)`` plus ``error_class`` and ``error`` (see :func:`recorded_error`; what the
    record leaves out goes to standard error). ``on_row`` and ``on_error`` are called
    in the calling thread as each job finishes, so the caller can write results to disk one at
    a time. After a failure in :data:`FATAL_ERRORS` no further job starts; those are counted in
    ``not_started``.
    """
    if workers < 1:
        raise ValueError("workers must be at least 1.")
    stop = threading.Event()

    def _attempt(job: Job) -> tuple[str, dict[str, Any]] | None:
        if stop.is_set():
            return None
        try:
            return "row", run(job)
        except Exception as exc:  # one case's failure must not take the eval down
            if isinstance(exc, FATAL_ERRORS):
                stop.set()
            recorded, described = recorded_error(exc), describe_error(exc)
            if described != recorded:
                print(f"  Not recorded: {described}", file=sys.stderr, flush=True)
            return "error", {**label(job), "error_class": classify_error(exc), "error": recorded}

    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    not_started = 0
    pool = ThreadPoolExecutor(max_workers=min(workers, max(1, len(jobs))), thread_name_prefix="gtm-eval")
    try:
        futures = [pool.submit(_attempt, job) for job in jobs]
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
    """The records of a JSON-lines file; an absent file has none."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def open_results(
    out_dir: Path, run: dict[str, Any], *, comparable: Sequence[str], resume: bool
) -> list[dict[str, Any]]:
    """Get ``out_dir`` ready for the run described by ``run`` and return the rows it already holds.

    A directory that has rows is continued only with ``resume``, and only if every key in
    ``comparable`` matches what produced those rows: rows from two models or two datasets do not
    add up to one result. Sets ``run["started"]`` and writes ``config.json``.
    """
    existing = read_jsonl(out_dir / RUNS_FILE)
    if existing and not resume:
        raise EvalError(f"{out_dir} already has results. Pass --resume to continue it, or another --name.")
    if existing:
        previous = read_json(out_dir / CONFIG_FILE)
        changed = [key for key in comparable if previous.get(key) != run.get(key)]
        if changed:
            raise EvalError(
                f"{out_dir} was produced with a different {', '.join(changed)}; its rows cannot be mixed "
                "with new ones. Use another --name."
            )
        run["started"] = previous.get("started")
    else:
        run["started"] = now()
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / CONFIG_FILE, run)
    return existing


def unresolved_errors(out_dir: Path, key: Callable[[dict[str, Any]], Hashable]) -> list[dict[str, Any]]:
    """The recorded failures that no later attempt has turned into a row.

    ``key`` names the run a record belongs to, for rows and error records alike.
    """
    scored = {key(row) for row in read_jsonl(out_dir / RUNS_FILE)}
    return [error for error in read_jsonl(out_dir / ERRORS_FILE) if key(error) not in scored]


# ── Provenance ───────────────────────────────────────────────────────────────────────────────
def git_commit() -> str | None:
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


def describe_settings(settings: Settings) -> dict[str, Any]:
    """The settings and code a result was produced with."""
    return {
        "model": settings.model,
        "effort": settings.effort,
        "research_model": settings.research_model,
        "research_effort": settings.research_effort,
        "max_tokens": settings.max_tokens,
        "max_discovery_rounds": settings.max_discovery_rounds,
        "refusal_fallback": settings.refusal_fallback,
        "prompt_cache": settings.prompt_cache,
        "custom_icp": settings.icp is not None,
        "prices_as_of": pricing.PRICES_AS_OF,
        "commit": git_commit(),
        "versions": {
            "gtm_agent": gtm_agent.__version__,
            "anthropic": _package_version("anthropic"),
            "langgraph": _package_version("langgraph"),
            "python": platform.python_version(),
        },
    }


def run_cost(state: Mapping[str, Any]) -> dict[str, Any]:
    """The cost fields of a row, from a finished run's state.

    ``usage_by_model`` is what the report adds up. ``cost_usd`` is its total, there for whoever
    reads ``runs.jsonl``; ``None`` when no model of the run has a price on file.
    """
    usage_by_model = {model: dict(entry) for model, entry in (state.get("usage_by_model") or {}).items()}
    cost = pricing.total_cost(usage_by_model)
    return {"usage_by_model": usage_by_model, "cost_usd": cost.usd if cost.known else None}


def describe_models(run: Mapping[str, Any]) -> str:
    """The models of a run, for the head of its report. ``run`` is the run's ``config.json``.

    A result from before research had a model of its own names one model, and so does a run
    whose research step used the main one.
    """
    model, research = run.get("model"), run.get("research_model")
    text = f"`{model}` (effort: {run.get('effort') or 'model default'})"
    if research and (research != model or run.get("research_effort") != run.get("effort")):
        text += f", research on `{research}` (effort: {run.get('research_effort') or 'model default'})"
    return text


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def timestamp_name() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def split_list(value: str | None) -> list[str]:
    """A comma-separated command-line value as a list, blanks dropped."""
    return [part.strip() for part in (value or "").split(",") if part.strip()]


# ── Report formatting ────────────────────────────────────────────────────────────────────────
def pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def num(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def fraction(tally: dict[str, Any]) -> str:
    """``{"count", "total", "rate"}`` as ``12/15 (80.0%)``. The count may be named ``correct``."""
    count = tally["count"] if "count" in tally else tally["correct"]
    return f"{count}/{tally['total']} ({pct(tally['rate'])})"


def usage_rows(usage: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    """The rows of a report's usage table, ``(what, total, per run)``.

    ``usage`` is :func:`evals.metrics.usage_summary`. The API counts the part of a prompt that
    went through the prompt cache separately; the input row is the whole prompt, so results
    with and without caching compare, and the cache rows appear when there is something in
    them.
    """
    total, per_run = usage["total"], usage["per_run"]
    cached = (
        ("cache_read_input_tokens", "read from the prompt cache"),
        ("cache_creation_input_tokens", "written to the prompt cache"),
    )

    def prompt(counts: Mapping[str, Any]) -> float | None:
        if counts.get("input_tokens") is None:
            return None
        whole: float = counts["input_tokens"] + sum(counts.get(key) or 0 for key, _ in cached)
        return whole

    rows: list[tuple[Any, ...]] = [
        ("Model calls", total["llm_calls"], num(per_run["llm_calls"], 2)),
        ("Input tokens", f"{prompt(total):,}", num(prompt(per_run), 0)),
    ]
    for key, label in cached:
        if total.get(key):
            rows.append((f"&nbsp;&nbsp;of which {label}", f"{total[key]:,}", num(per_run.get(key), 0)))
    rows.append(("Output tokens", f"{total['output_tokens']:,}", num(per_run["output_tokens"], 0)))
    return rows


def cost_lines(
    cost: Mapping[str, Any] | None,
    run: Mapping[str, Any],
    *,
    scope: str,
    breakdowns: Sequence[tuple[str, str]] = (),
) -> list[str]:
    """The ``Cost`` section of a report, as lines. Empty for a result whose runs were not priced.

    ``cost`` is :func:`evals.metrics.cost_summary`, ``run`` the run's ``config.json``. ``scope``
    says in a sentence what one run covers, because a run that stops before the draft costs
    less than a whole one. ``breakdowns`` lists ``(field, heading)`` for the per-run tables.
    """
    if cost is None:
        return []
    usd = pricing.format_usd
    lines = ["", "## Cost", ""]
    by_model = cost["by_model"]
    if not any(pricing.COST_KEY in entry for entry in by_model.values()):
        names = ", ".join(f"`{model}`" for model in cost["unpriced_models"])
        return [*lines, f"Not estimated: no list price on file for {names}."]
    per_run = cost["per_run_usd"]
    lines += [
        f"An estimate at Anthropic's list prices as of {run.get('prices_as_of') or 'the run'}, from the "
        "tokens each model attempt reported. It knows nothing of discounts, and "
        f"`gtm_agent/pricing.py` lists what else it leaves out. {scope}",
        "",
        *table(
            ("Runs", "Total", "Mean per run", "Median", "Lowest", "Highest"),
            [
                (
                    per_run["runs"],
                    usd(cost["total_usd"]),
                    usd(per_run["mean"]),
                    usd(per_run["median"]),
                    usd(per_run["min"]),
                    usd(per_run["max"]),
                )
            ],
            align="rrrrrr",
        ),
        "",
        *table(
            (
                "Model",
                "Calls",
                "Input tokens",
                "Cache reads",
                "Cache writes",
                "Output tokens",
                "Cost",
                "Share",
            ),
            [
                (
                    f"`{model}`",
                    f"{entry.get('llm_calls', 0):,}",
                    f"{entry.get('input_tokens', 0):,}",
                    f"{entry.get('cache_read_input_tokens', 0):,}",
                    f"{entry.get('cache_creation_input_tokens', 0):,}",
                    f"{entry.get('output_tokens', 0):,}",
                    usd(entry[pricing.COST_KEY]) if pricing.COST_KEY in entry else "no price on file",
                    pct(entry[pricing.COST_KEY] / cost["total_usd"])
                    if pricing.COST_KEY in entry and cost["total_usd"]
                    else "n/a",
                )
                for model, entry in sorted(
                    by_model.items(), key=lambda item: -float(item[1].get(pricing.COST_KEY, 0.0))
                )
            ],
            align="lrrrrrrr",
        ),
    ]
    if cost["unpriced_models"]:
        names = ", ".join(f"`{model}`" for model in cost["unpriced_models"])
        lines += ["", f"Not counted: calls to {names}, which has no list price on file."]
    for field, heading in breakdowns:
        groups = cost["by"].get(field) or {}
        if len(groups) < 2:
            continue
        lines += [
            "",
            *table(
                (heading, "Runs", "Mean per run", "Lowest", "Highest"),
                [
                    (
                        f"`{value}`",
                        spread["runs"],
                        usd(spread["mean"]),
                        usd(spread["min"]),
                        usd(spread["max"]),
                    )
                    for value, spread in groups.items()
                ],
                align="lrrrr",
            ),
        ]
    return lines


def table(header: Sequence[str], rows: Iterable[Sequence[Any]], align: str = "") -> list[str]:
    """A Markdown table as lines. ``align`` has one letter per column: ``l`` or ``r``."""
    marks = [
        ":--" if position >= len(align) or align[position] == "l" else "--:"
        for position in range(len(header))
    ]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(marks) + " |"]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return lines
