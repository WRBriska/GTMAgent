"""What a run cost, from the tokens each model attempt used and Anthropic's list prices.

The figures are estimates. :data:`PRICES` holds list prices for the Claude API in US dollars
per million tokens, as of :data:`PRICES_AS_OF`. An estimate does not know about a negotiated
rate, the Batch API discount, fast mode, or what a cloud platform charges, and prices change:
check the table against the pricing page before budgeting on it. A model that is not in the
table gets no estimate, and the reports say so instead of guessing.

Token counters are the ones the Messages API reports. ``input_tokens`` is the part of the
prompt billed at the full input price; tokens read from or written to the prompt cache are
counted separately and priced separately.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

PRICES_AS_OF = "2026-11-03"

# Writing a prompt prefix to the cache for five minutes costs this multiple of the input price.
CACHE_WRITE_FACTOR = 1.25

_PER_TOKEN = 1 / 1_000_000
_COUNTERS = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
COST_KEY = "cost_usd"


@dataclass(frozen=True)
class Price:
    """List prices of one model, in US dollars per million tokens."""

    input: float
    output: float
    cache_read: float
    long_prompt_over: int | None = None
    """Prompt size in tokens above which :attr:`long_prompt` applies. ``None``: one price at any size."""
    long_prompt: Price | None = None

    @property
    def cache_write(self) -> float:
        """Five-minute cache writes."""
        return self.input * CACHE_WRITE_FACTOR


PRICES: dict[str, Price] = {
    "claude-fable-5-2": Price(input=8.00, output=40.00, cache_read=0.20),
    "claude-fable-5-1": Price(input=10.00, output=50.00, cache_read=0.25),
    "claude-opus-5-5": Price(input=4.00, output=20.00, cache_read=0.20),
    "claude-opus-5": Price(input=5.00, output=25.00, cache_read=0.50),
    "claude-opus-4-8": Price(input=5.00, output=25.00, cache_read=0.50),
    "claude-opus-4-7": Price(input=5.00, output=25.00, cache_read=0.50),
    "claude-sonnet-5-5": Price(input=2.00, output=10.00, cache_read=0.10),
    "claude-sonnet-5": Price(input=2.00, output=10.00, cache_read=0.20),
    "claude-sonnet-4-6": Price(input=3.00, output=15.00, cache_read=0.30),
    # Claude Haiku 5.5 has two rate cards, chosen by the size of the prompt.
    "claude-haiku-5-5": Price(
        input=0.10,
        output=0.50,
        cache_read=0.01,
        long_prompt_over=100_000,
        long_prompt=Price(input=0.50, output=2.50, cache_read=0.05),
    ),
    "claude-haiku-4-5": Price(input=1.00, output=5.00, cache_read=0.10),
}


def _count(usage: Mapping[str, Any], key: str) -> int:
    value = usage.get(key)
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0


def cost_of_attempt(model: str, usage: Mapping[str, Any]) -> float | None:
    """The list-price cost in US dollars of one model attempt. ``None`` for a model with no price on file.

    ``usage`` holds the attempt's own token counters. It has to be one attempt, not a sum: the
    price of some models depends on the size of the prompt, and that is a property of a request.
    """
    price = PRICES.get(model)
    if price is None:
        return None
    fresh, written, read = (
        _count(usage, "input_tokens"),
        _count(usage, "cache_creation_input_tokens"),
        _count(usage, "cache_read_input_tokens"),
    )
    over = price.long_prompt_over
    if price.long_prompt is not None and over is not None and fresh + written + read > over:
        price = price.long_prompt
    return _PER_TOKEN * (
        fresh * price.input
        + written * price.cache_write
        + read * price.cache_read
        + _count(usage, "output_tokens") * price.output
    )


def attempt_record(attempt: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """One attempt as ``(model, entry)``, the entry ready to be added to a run's per-model usage.

    The entry has ``llm_calls: 1``, the token counters, and :data:`COST_KEY` when the model has
    a price on file.
    """
    model = str(attempt.get("model") or "") or "unknown"
    entry: dict[str, Any] = {"llm_calls": 1, **{key: _count(attempt, key) for key in _COUNTERS}}
    cost = cost_of_attempt(model, entry)
    if cost is not None:
        entry[COST_KEY] = cost
    return model, entry


def call_usage(attempts: Iterable[Mapping[str, Any]]) -> dict[str, int]:
    """The usage of one model call, summed over its attempts: ``llm_calls: 1`` and the token counters."""
    attempts = list(attempts)
    return {"llm_calls": 1, **{key: sum(_count(attempt, key) for attempt in attempts) for key in _COUNTERS}}


def merge_usage_by_model(
    current: Mapping[str, Mapping[str, Any]] | None, update: Mapping[str, Mapping[str, Any]] | None
) -> dict[str, dict[str, Any]]:
    """Reducer for per-model usage: add the counters and cost of ``update`` to ``current``, model by model."""
    merged = {model: dict(entry) for model, entry in (current or {}).items()}
    for model, entry in (update or {}).items():
        into = merged.setdefault(model, {})
        for key, value in entry.items():
            if key == COST_KEY:
                # Kept to a millionth of a dollar, so sums of many small costs print cleanly.
                into[key] = round(float(into.get(key, 0.0)) + float(value or 0.0), 6)
            else:
                into[key] = int(into.get(key, 0)) + int(value or 0)
    return merged


@dataclass(frozen=True)
class Cost:
    """What the model calls on record cost."""

    usd: float
    """The estimate, over the models that have a price on file."""
    by_model: dict[str, float]
    """The same, model by model."""
    unpriced: tuple[str, ...] = ()
    """Models that were called and have no price on file. Their calls are not in :attr:`usd`."""

    @property
    def known(self) -> bool:
        """True if at least one call could be priced."""
        return bool(self.by_model)

    def as_dict(self) -> dict[str, Any]:
        return {
            "usd": self.usd,
            "by_model": dict(self.by_model),
            "unpriced_models": list(self.unpriced),
            "prices_as_of": PRICES_AS_OF,
        }


def total_cost(usage_by_model: Mapping[str, Mapping[str, Any]] | None) -> Cost:
    """The cost of everything in a run's (or a batch's) per-model usage."""
    by_model: dict[str, float] = {}
    unpriced: list[str] = []
    for model, entry in (usage_by_model or {}).items():
        if COST_KEY in entry:
            by_model[model] = float(entry[COST_KEY])
        elif entry.get("llm_calls"):
            unpriced.append(model)
    return Cost(usd=round(sum(by_model.values()), 6), by_model=by_model, unpriced=tuple(unpriced))


def format_usd(value: float) -> str:
    """A dollar amount for a report: four decimals below a dollar, two from there up."""
    return f"${value:,.4f}" if abs(value) < 1 else f"${value:,.2f}"
