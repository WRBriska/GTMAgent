"""Status-eval metrics, computed from the per-run rows and nothing else.

A row is one scored run of one lead: ``case_id``, ``repeat``, ``category``, ``expected``,
``status``, ``fit_score``, ``intent_score``, plus ``usage``, ``usage_by_model`` and ``seconds``.
Everything the report shows is recomputed from the rows by :func:`summarize`, so a reader can
check any number against ``runs.jsonl``.

Three questions, three kinds of number:

* Is the status right? Accuracy over all runs, per repeat and per category; precision and
  recall per status; a confusion matrix; and the accuracy of each lead's majority status.
* Is the status stable? Of the leads that were run more than once, the share that got the same
  status every time.
* Do the scores move? The standard deviation and range of ``fit_score`` and ``intent_score``
  across a lead's repeats.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from gtm_agent import pricing

STATUSES = ("qualified", "needs_discovery", "disqualified")
SCORES = ("fit_score", "intent_score")
_USAGE_KEYS = (
    "llm_calls",
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
)

Row = Mapping[str, Any]


def rate(part: int, whole: int) -> float | None:
    """``part / whole``, or ``None`` when there is nothing to divide by."""
    return part / whole if whole else None


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float] | None:
    """The Wilson score interval for a proportion (95% by default); ``None`` for no trials."""
    if total <= 0:
        return None
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass(frozen=True)
class LeadResult:
    """Every repeat of one lead."""

    case_id: str
    category: str
    expected: str
    statuses: tuple[str, ...]
    fit: tuple[int, ...]
    intent: tuple[int, ...]

    @property
    def runs(self) -> int:
        return len(self.statuses)

    @property
    def correct_runs(self) -> int:
        return sum(status == self.expected for status in self.statuses)

    @property
    def stable(self) -> bool:
        """True if every repeat gave the same status."""
        return len(set(self.statuses)) == 1

    @property
    def majority(self) -> str | None:
        """The status most repeats agreed on, or ``None`` when the top two are tied."""
        ranked = Counter(self.statuses).most_common(2)
        if len(ranked) == 2 and ranked[0][1] == ranked[1][1]:
            return None
        return ranked[0][0]

    def scores(self, name: str) -> tuple[int, ...]:
        return self.fit if name == "fit_score" else self.intent


def group_by_lead(rows: Iterable[Row]) -> list[LeadResult]:
    """Collect the rows of each lead, repeats in order. Leads keep their first-seen order."""
    grouped: dict[str, list[Row]] = defaultdict(list)
    for row in rows:
        grouped[str(row["case_id"])].append(row)
    leads = []
    for case_id, lead_rows in grouped.items():
        ordered = sorted(lead_rows, key=lambda row: int(row["repeat"]))
        leads.append(
            LeadResult(
                case_id=case_id,
                category=str(ordered[0]["category"]),
                expected=str(ordered[0]["expected"]),
                statuses=tuple(str(row["status"]) for row in ordered),
                fit=tuple(int(row["fit_score"]) for row in ordered),
                intent=tuple(int(row["intent_score"]) for row in ordered),
            )
        )
    return leads


def _tally(correct: int, total: int) -> dict[str, Any]:
    return {"correct": correct, "total": total, "rate": rate(correct, total)}


def _accuracy(rows: Sequence[Row]) -> dict[str, Any]:
    return _tally(sum(row["status"] == row["expected"] for row in rows), len(rows))


def confusion_matrix(rows: Iterable[Row]) -> dict[str, dict[str, int]]:
    """``matrix[expected][predicted]`` over runs, with every status present on both axes."""
    matrix = {expected: dict.fromkeys(STATUSES, 0) for expected in STATUSES}
    for row in rows:
        matrix[row["expected"]][row["status"]] += 1
    return matrix


def per_class(rows: Sequence[Row]) -> dict[str, dict[str, Any]]:
    """Precision and recall for each status, over runs."""
    matrix = confusion_matrix(rows)
    result = {}
    for status in STATUSES:
        hits = matrix[status][status]
        support = sum(matrix[status].values())
        predicted = sum(matrix[expected][status] for expected in STATUSES)
        result[status] = {
            "support": support,
            "predicted": predicted,
            "correct": hits,
            "precision": rate(hits, predicted),
            "recall": rate(hits, support),
        }
    return result


def score_spread(leads: Sequence[LeadResult], name: str) -> dict[str, Any]:
    """How far one score moves between a lead's repeats.

    Uses the sample standard deviation, so only leads with two or more runs count. ``pooled_sd``
    is the root of the mean per-lead variance: the typical run-to-run noise in one number.
    """
    repeated = [lead for lead in leads if lead.runs >= 2]
    if not repeated:
        return {"leads": 0}
    deviations = {lead.case_id: statistics.stdev(lead.scores(name)) for lead in repeated}
    ranges = {lead.case_id: max(lead.scores(name)) - min(lead.scores(name)) for lead in repeated}
    widest_sd = max(deviations, key=lambda case_id: deviations[case_id])
    widest_range = max(ranges, key=lambda case_id: ranges[case_id])
    count = len(repeated)
    return {
        "leads": count,
        "mean_sd": statistics.fmean(deviations.values()),
        "median_sd": statistics.median(deviations.values()),
        "pooled_sd": math.sqrt(statistics.fmean(value * value for value in deviations.values())),
        "max_sd": {"case_id": widest_sd, "value": deviations[widest_sd]},
        "mean_range": statistics.fmean(ranges.values()),
        "max_range": {"case_id": widest_range, "value": ranges[widest_range]},
        "identical": _share(sum(value == 0 for value in ranges.values()), count),
        "within_5": _share(sum(value <= 5 for value in ranges.values()), count),
        "within_10": _share(sum(value <= 10 for value in ranges.values()), count),
    }


def _share(part: int, whole: int) -> dict[str, Any]:
    return {"leads": part, "rate": rate(part, whole)}


def _mean_scores(rows: Sequence[Row]) -> dict[str, dict[str, Any]]:
    """Mean fit and intent score of the runs for each expected status."""
    result = {}
    for status in STATUSES:
        matching = [row for row in rows if row["expected"] == status]
        result[status] = {
            "runs": len(matching),
            **{
                name: (statistics.fmean(row[name] for row in matching) if matching else None)
                for name in SCORES
            },
        }
    return result


def usage_summary(rows: Sequence[Row]) -> dict[str, Any]:
    """Model calls and tokens over ``rows``, in total and per run, and how long a run took."""
    totals = dict.fromkeys(_USAGE_KEYS, 0)
    for row in rows:
        for key in _USAGE_KEYS:
            totals[key] += int((row.get("usage") or {}).get(key) or 0)
    seconds = [float(row["seconds"]) for row in rows if row.get("seconds") is not None]
    runs = len(rows)
    return {
        "total": totals,
        "per_run": {key: (value / runs if runs else None) for key, value in totals.items()},
        "seconds": {
            "mean": statistics.fmean(seconds) if seconds else None,
            "median": statistics.median(seconds) if seconds else None,
            "max": max(seconds) if seconds else None,
        },
    }


def _cost_spread(rows: Sequence[Row]) -> dict[str, Any]:
    costs = [pricing.total_cost(row.get("usage_by_model")).usd for row in rows]
    return {
        "runs": len(costs),
        "mean": statistics.fmean(costs),
        "median": statistics.median(costs),
        "min": min(costs),
        "max": max(costs),
    }


def cost_summary(rows: Sequence[Row], by: Sequence[str] = ()) -> dict[str, Any] | None:
    """What the runs cost in US dollars at list prices: in total, per run and model by model.

    ``None`` when no row records its usage by model, which is every result from before runs
    were priced. Each row was priced when it ran, from the tokens each model attempt reported;
    this adds those figures up and prices nothing again. ``by`` names row fields to break the
    cost per run down by. A model with no price on file is listed in ``unpriced_models`` and
    its calls count for nothing.
    """
    priced = [row for row in rows if row.get("usage_by_model")]
    if not priced:
        return None
    merged: dict[str, dict[str, Any]] = {}
    for row in priced:
        merged = pricing.merge_usage_by_model(merged, row["usage_by_model"])
    total = pricing.total_cost(merged)
    return {
        "total_usd": total.usd,
        "per_run_usd": _cost_spread(priced),
        "by_model": merged,
        "unpriced_models": list(total.unpriced),
        "by": {
            field: {
                str(value): _cost_spread([row for row in priced if row.get(field) == value])
                for value in dict.fromkeys(row.get(field) for row in priced)
            }
            for field in by
        },
    }


def _lookup_counts(rows: Sequence[Row]) -> dict[str, Any]:
    by_tool: Counter[str] = Counter()
    for row in rows:
        # A run counts once for a tool however often it called it; calls that failed do not count.
        by_tool.update({str(lookup.get("tool")) for lookup in row.get("lookups") or [] if lookup.get("ok")})
    return {
        "runs": len(rows),
        "runs_with_lookups": sum(1 for row in rows if row.get("lookups")),
        "runs_by_tool": dict(sorted(by_tool.items())),
        "calls": sum(len(row.get("lookups") or []) for row in rows),
    }


def lookup_summary(rows: Sequence[Row]) -> dict[str, Any] | None:
    """How discovery used its tools, over all runs and by category.

    ``None`` when no row records its lookups, which is every result from before discovery had
    tools to choose from.
    """
    if not any("lookups" in row for row in rows):
        return None
    categories = dict.fromkeys(row["category"] for row in rows)
    return {
        "overall": _lookup_counts(rows),
        "by_category": {
            category: _lookup_counts([row for row in rows if row["category"] == category])
            for category in categories
        },
    }


def summarize(rows: Sequence[Row]) -> dict[str, Any]:
    """Every metric in the report, from the rows alone."""
    leads = group_by_lead(rows)
    repeats = sorted({int(row["repeat"]) for row in rows})
    majority_correct = sum(lead.majority == lead.expected for lead in leads)
    interval = wilson_interval(majority_correct, len(leads))
    expected_counts = Counter(lead.expected for lead in leads)
    commonest = max(STATUSES, key=lambda status: expected_counts[status]) if leads else None
    # One run of a lead says nothing about whether a second would agree with it.
    repeated = [lead for lead in leads if lead.runs > 1]
    stable = [lead for lead in repeated if lead.stable]

    by_category: dict[str, dict[str, Any]] = {}
    for category in dict.fromkeys(lead.category for lead in leads):
        members = [lead for lead in leads if lead.category == category]
        category_rows = [row for row in rows if row["category"] == category]
        by_category[category] = {
            "leads": len(members),
            "runs": _accuracy(category_rows),
            "majority_vote": _tally(sum(lead.majority == lead.expected for lead in members), len(members)),
            "repeated_leads": sum(lead.runs > 1 for lead in members),
            "stable_leads": sum(lead.stable for lead in members if lead.runs > 1),
        }

    return {
        "runs": len(rows),
        "leads": len(leads),
        "repeats": len(repeats),
        "accuracy": _accuracy(rows),
        "per_repeat": [
            {"repeat": repeat, **_accuracy([row for row in rows if int(row["repeat"]) == repeat])}
            for repeat in repeats
        ],
        "majority_vote": {
            **_tally(majority_correct, len(leads)),
            "ci95": list(interval) if interval else None,
            "no_majority": sum(lead.majority is None for lead in leads),
        },
        "always_one_status": {
            "status": commonest,
            "rate": rate(expected_counts[commonest], len(leads)) if commonest else None,
        },
        "by_category": by_category,
        "by_class": per_class(rows),
        "confusion": confusion_matrix(rows),
        "stability": {
            **_share(len(stable), len(repeated)),
            "of": len(repeated),
            "unstable": [lead.case_id for lead in repeated if not lead.stable],
        },
        "scores": {name: score_spread(leads, name) for name in SCORES},
        "mean_scores_by_expected": _mean_scores(rows),
        "misses": [
            {
                "case_id": lead.case_id,
                "category": lead.category,
                "expected": lead.expected,
                "statuses": list(lead.statuses),
                "fit_score": list(lead.fit),
                "intent_score": list(lead.intent),
            }
            for lead in leads
            if lead.correct_runs < lead.runs
        ],
        "lookups": lookup_summary(rows),
        "usage": usage_summary(rows),
        "cost": cost_summary(rows, by=("status", "discovery_rounds", "category")),
    }
