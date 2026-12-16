"""Run many leads through the pipeline and rank the results.

:func:`run_batch` works a list of leads concurrently on one graph. A lead that fails does not
stop the others; its error is recorded on its :class:`BatchResult`. :func:`rank_results`
orders the outcome the way a rep would work it, and :func:`load_leads` reads leads from a CSV
or JSON file.
"""

from __future__ import annotations

import contextvars
import csv
import json
import os
import threading
import uuid
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import anthropic

from . import tracing
from .config import Settings
from .errors import ConfigError, describe_error
from .graph import forget_thread, resolve_graph, run_gtm_agent
from .llm import StructuredLLM
from .tools import AccountDataProvider

DEFAULT_WORKERS = 4

# Failures that will repeat for every lead (bad credentials, unknown model). The first one
# stops the batch from starting more runs.
_FATAL_ERRORS = (
    ConfigError,
    anthropic.AuthenticationError,
    anthropic.PermissionDeniedError,
    anthropic.NotFoundError,
)

_STATUS_ORDER = {"qualified": 0, "needs_discovery": 1, "disqualified": 2}
_PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}

# Column headers accepted in a leads file, mapped to the lead's field names. Other columns are
# kept under their own (normalized) name.
_HEADER_ALIASES = {
    "company": "company",
    "company_name": "company",
    "account": "company",
    "account_name": "company",
    "organization": "company",
    "domain": "domain",
    "website": "domain",
    "url": "domain",
    "contact": "contact_name",
    "contact_name": "contact_name",
    "full_name": "contact_name",
    "title": "title",
    "job_title": "title",
    "email": "email",
    "email_address": "email",
    "source": "source",
    "lead_source": "source",
}


@dataclass
class BatchResult:
    """The outcome of one lead in a batch."""

    index: int
    """Position of the lead in the input."""
    lead: dict[str, Any]
    thread_id: str
    """The run's thread id. A failed run keeps its checkpoints and can be continued with
    :func:`gtm_agent.resume_gtm_agent` on the same graph."""
    state: dict[str, Any] | None = None
    """The final state, when the run succeeded."""
    error: str | None = None
    """One line describing the failure, when it did not."""

    @property
    def ok(self) -> bool:
        return self.error is None and self.state is not None


def run_batch(
    leads: Iterable[Mapping[str, Any]],
    *,
    graph: Any | None = None,
    max_workers: int = DEFAULT_WORKERS,
    on_result: Callable[[BatchResult], None] | None = None,
    settings: Settings | None = None,
    provider: AccountDataProvider | None = None,
    llm: StructuredLLM | None = None,
    research_llm: StructuredLLM | None = None,
) -> list[BatchResult]:
    """Run every lead and return one :class:`BatchResult` per lead, in input order.

    Args:
        leads: The leads to work.
        graph: A graph from :func:`gtm_agent.build_graph`. Built from ``settings``,
            ``provider``, ``llm`` and ``research_llm`` when omitted.
        max_workers: How many leads run at once. Lower it if the API rate-limits you.
        on_result: Called in the calling thread as each lead finishes, in completion order.

    A failure that would repeat for every lead (rejected credentials, unknown model) stops the
    batch from starting new runs; the remaining leads come back marked as skipped.
    """
    if max_workers < 1:
        raise ValueError("max_workers must be at least 1.")
    graph = resolve_graph(graph, settings, provider, llm, research_llm)
    items = list(leads)
    batch_id = uuid.uuid4().hex[:12]
    stop = threading.Event()
    stop_reason: list[str] = []

    def _run(index: int, lead: Any) -> BatchResult:
        result = BatchResult(
            index=index,
            lead=dict(lead) if isinstance(lead, Mapping) else {},
            thread_id=f"batch-{batch_id}-{index}",
        )
        if stop.is_set():
            result.error = f"Skipped: {stop_reason[0] if stop_reason else 'the batch was stopped.'}"
            return result
        try:
            result.state = dict(run_gtm_agent(lead, thread_id=result.thread_id, graph=graph))
        except _FATAL_ERRORS as exc:
            result.error = describe_error(exc)
            stop_reason.append(result.error)
            stop.set()
        except Exception as exc:  # one lead's failure must not take the batch down
            result.error = describe_error(exc)
        else:
            # A finished run needs no checkpoints. Failed runs keep theirs so they can be resumed.
            forget_thread(graph, result.thread_id)
        return result

    results: list[BatchResult | None] = [None] * len(items)
    workers = min(max_workers, max(1, len(items)))
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="gtm-batch")
    described = {"gtm.batch.leads": len(items), "gtm.batch.workers": workers}
    with tracing.span(tracing.BATCH_SPAN, described) as batch_span:
        try:
            # Each lead runs in a copy of this context, so its run span is a child of the batch's.
            futures = [
                pool.submit(contextvars.copy_context().run, _run, index, lead)
                for index, lead in enumerate(items)
            ]
            for future in as_completed(futures):
                result = future.result()
                results[result.index] = result
                if on_result is not None:
                    on_result(result)
        except BaseException:
            # Interrupted (Ctrl+C) or the callback raised: start nothing new and don't wait for the queue.
            stop_reason.append("the batch was interrupted.")
            stop.set()
            pool.shutdown(wait=False, cancel_futures=True)
            raise
        pool.shutdown(wait=True)
        finished = [result for result in results if result is not None]
        batch_span.set_attribute("gtm.batch.failed", sum(not result.ok for result in finished))
        return finished


def rank_results(results: Iterable[BatchResult]) -> list[BatchResult]:
    """Order results for follow-up: best prospects first, failures last.

    Successful runs sort by status (qualified, needs discovery, disqualified), then by
    recommendation priority, then by combined fit and intent score. Ties keep input order.
    """

    def _key(result: BatchResult) -> tuple[int, int, int, int, int]:
        if not result.ok or result.state is None:
            return (1, 0, 0, 0, result.index)
        qualification = result.state.get("qualification") or {}
        recommendation = result.state.get("recommendation") or {}
        score = _as_int(qualification.get("fit_score")) + _as_int(qualification.get("intent_score"))
        return (
            0,
            # str(): a value that is no status or priority at all sorts last, like an unknown one.
            _STATUS_ORDER.get(str(qualification.get("status")), len(_STATUS_ORDER)),
            _PRIORITY_ORDER.get(str(recommendation.get("priority")), len(_PRIORITY_ORDER)),
            -score,
            result.index,
        )

    return sorted(results, key=_key)


def _as_int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _normalize_header(header: Any) -> str:
    key = "_".join(str(header or "").strip().lower().replace("-", " ").split())
    return _HEADER_ALIASES.get(key, key)


def _clean_row(row: Mapping[Any, Any]) -> dict[str, Any]:
    lead: dict[str, Any] = {}
    for header, value in row.items():
        key = _normalize_header(header)
        if isinstance(value, str):
            value = value.strip()
        if key and value not in (None, "") and key not in lead:
            lead[key] = value
    return lead


def load_leads(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Read leads from a ``.csv`` or ``.json`` file.

    A CSV needs a header row; ``company``, ``domain``, ``contact``, ``title``, ``email`` and
    ``source`` are recognized (with common variants such as ``website`` or ``job_title``), and
    any other column is passed along as extra context. A JSON file holds a list of lead
    objects, or ``{"leads": [...]}``. Every lead needs a company or a domain.
    """
    file = Path(path)
    suffix = file.suffix.lower()
    try:
        if suffix == ".json":
            payload = json.loads(file.read_text(encoding="utf-8-sig"))
            rows = payload.get("leads") if isinstance(payload, dict) else payload
            if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
                raise ConfigError(f"The leads file {str(path)!r} must hold a list of lead objects.")
        elif suffix == ".csv":
            with file.open(newline="", encoding="utf-8-sig") as handle:
                rows = list(csv.DictReader(handle))
        else:
            raise ConfigError(f"Unsupported leads file {str(path)!r}: use .csv or .json.")
    except OSError as exc:
        raise ConfigError(f"Could not read the leads file {str(path)!r}: {exc.strerror or exc}.") from exc
    except (json.JSONDecodeError, csv.Error, UnicodeDecodeError) as exc:
        raise ConfigError(f"Could not parse the leads file {str(path)!r}: {exc}.") from exc

    leads = [_clean_row(row) for row in rows]
    leads = [lead for lead in leads if lead]  # skip blank rows
    if not leads:
        raise ConfigError(f"The leads file {str(path)!r} has no leads.")
    for position, lead in enumerate(leads, start=1):
        if not (lead.get("company") or lead.get("domain")):
            raise ConfigError(f"Lead #{position} in {str(path)!r} needs a company or a domain.")
    return leads
