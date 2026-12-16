"""Compare two status-eval results on the runs both of them made.

    python -m evals.compare evals/results/status/0.3-baseline evals/results/status/0.3-research-on-opus

Two results can be set side by side only where both ran the same lead on the same repeat. Over
those pairs this says whether the two agreed on the status, how far apart their scores were and
what each paid per run. It reads the two ``runs.jsonl`` files and makes no API calls.

Not every difference between two results comes from what was changed between them: two runs of
one configuration differ too. The score spread in a result's own report says by how much.
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from evals.harness import RUNS_FILE, EvalError, fraction, num, read_jsonl, table
from evals.metrics import SCORES, rate
from gtm_agent import pricing

Row = Mapping[str, Any]


def _key(row: Row) -> tuple[str, int]:
    return str(row["case_id"]), int(row["repeat"])


def pair_runs(first: Sequence[Row], second: Sequence[Row]) -> list[tuple[Row, Row]]:
    """The runs both results made, as ``(first, second)`` pairs in order of lead and repeat."""
    theirs = {_key(row): row for row in second}
    return [(row, theirs[_key(row)]) for row in sorted(first, key=_key) if _key(row) in theirs]


def _tally(count: int, total: int) -> dict[str, Any]:
    return {"count": count, "total": total, "rate": rate(count, total)}


def _paired_difference(values: Sequence[float]) -> dict[str, Any]:
    """The mean of paired differences, its standard error and the median difference."""
    return {
        "mean": statistics.fmean(values),
        "se": statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else None,
        "median": statistics.median(values),
    }


def _cost(pairs: Sequence[tuple[Row, Row]]) -> dict[str, Any] | None:
    """What a run cost in each result, over the pairs priced on both sides. ``None`` for no such pair."""
    priced = [
        (float(a["cost_usd"]), float(b["cost_usd"]))
        for a, b in pairs
        if a.get("cost_usd") is not None and b.get("cost_usd") is not None
    ]
    if not priced:
        return None
    first_mean = statistics.fmean(a for a, _ in priced)
    second_mean = statistics.fmean(b for _, b in priced)
    return {
        "pairs": len(priced),
        "first_mean": first_mean,
        "second_mean": second_mean,
        "difference": _paired_difference([a - b for a, b in priced]),
        "ratio": first_mean / second_mean if second_mean else None,
    }


def compare(first: Sequence[Row], second: Sequence[Row]) -> dict[str, Any]:
    """Every figure in the comparison, from the rows of the two results.

    Each difference is the first result minus the second.
    """
    pairs = pair_runs(first, second)
    total = len(pairs)
    return {
        "pairs": total,
        "leads": len({a["case_id"] for a, _ in pairs}),
        "unpaired": {"first": len(first) - total, "second": len(second) - total},
        "by_category": dict(Counter(str(a["category"]) for a, _ in pairs)),
        "correct": {
            "first": _tally(sum(a["status"] == a["expected"] for a, _ in pairs), total),
            "second": _tally(sum(b["status"] == b["expected"] for _, b in pairs), total),
        },
        "same_status": _tally(sum(a["status"] == b["status"] for a, b in pairs), total),
        "different": [
            {
                "case_id": a["case_id"],
                "repeat": a["repeat"],
                "expected": a["expected"],
                "first": a["status"],
                "second": b["status"],
            }
            for a, b in pairs
            if a["status"] != b["status"]
        ],
        "scores": {
            name: {
                "mean_difference": statistics.fmean(a[name] - b[name] for a, b in pairs),
                "mean_absolute_difference": statistics.fmean(abs(a[name] - b[name]) for a, b in pairs),
            }
            if pairs
            else None
            for name in SCORES
        },
        "cost": _cost(pairs),
    }


def _signed_usd(value: float) -> str:
    return ("-" if value < 0 else "+") + pricing.format_usd(abs(value))


def render(first_name: str, second_name: str, comparison: Mapping[str, Any]) -> str:
    """The comparison as Markdown."""
    first, second = f"`{first_name}`", f"`{second_name}`"
    unpaired, cost = comparison["unpaired"], comparison["cost"]
    categories = ", ".join(f"`{name}` {count}" for name, count in comparison["by_category"].items())
    measures = [
        (
            "Runs with the expected status",
            fraction(comparison["correct"]["first"]),
            fraction(comparison["correct"]["second"]),
        )
    ]
    if cost:
        usd = pricing.format_usd
        measures.append(("Mean cost per run", usd(cost["first_mean"]), usd(cost["second_mean"])))
    lines = [
        f"# {first} and {second}, on the runs both made",
        "",
        f"- Pairs: {comparison['pairs']} run(s) of {comparison['leads']} lead(s), each the same lead on "
        f"the same repeat in both results. By category: {categories}.",
        f"- Not paired, and left out of everything below: {unpaired['first']} run(s) of {first} and "
        f"{unpaired['second']} of {second}.",
        "",
        *table(("", first, second), measures, align="lrr"),
        "",
        f"Same status in both: {fraction(comparison['same_status'])}.",
    ]
    if comparison["different"]:
        lines += [
            "",
            *table(
                ("Lead", "Repeat", "Expected", first, second),
                [
                    (
                        f"`{entry['case_id']}`",
                        entry["repeat"],
                        entry["expected"],
                        entry["first"],
                        entry["second"],
                    )
                    for entry in comparison["different"]
                ],
            ),
        ]
    lines += ["", f"Differences, {first} minus {second}:", ""]
    for name in SCORES:
        spread = comparison["scores"][name]
        lines.append(
            f"- `{name}`: mean {spread['mean_difference']:+.2f}, mean absolute difference "
            f"{num(spread['mean_absolute_difference'], 2)} (0-100 scale)."
        )
    if cost:
        difference = cost["difference"]
        error = (
            f" (standard error {pricing.format_usd(difference['se'])})"
            if difference["se"] is not None
            else ""
        )
        share = f"; {first} cost {cost['ratio']:.1%} of {second}" if cost["ratio"] is not None else ""
        lines.append(
            f"- Cost per run, over {cost['pairs']} pair(s) priced in both: mean "
            f"{_signed_usd(difference['mean'])}{error}, median {_signed_usd(difference['median'])}{share}."
        )
    else:
        lines.append("- Cost per run: not compared, because no pair is priced in both results.")
    return "\n".join(lines) + "\n"


def load(directory: Path) -> list[dict[str, Any]]:
    """The scored runs of a result directory."""
    rows = read_jsonl(directory / RUNS_FILE)
    if not rows:
        raise EvalError(f"{directory} has no scored runs.")
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    """Print the comparison of two result directories and return an exit status."""
    parser = argparse.ArgumentParser(
        prog="python -m evals.compare",
        description="Compare two status-eval results on the runs both made. Makes no API calls.",
    )
    parser.add_argument("first", metavar="DIR", help="A result directory, such as evals/results/status/a.")
    parser.add_argument("second", metavar="OTHER_DIR", help="The result directory to compare it with.")
    args = parser.parse_args(argv)
    try:
        first, second = Path(args.first), Path(args.second)
        comparison = compare(load(first), load(second))
        if not comparison["pairs"]:
            raise EvalError("The two results have no run in common: no lead on the same repeat in both.")
    except EvalError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(render(first.name, second.name, comparison), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
