"""Cost estimates: list prices applied to the tokens each model attempt used."""

from __future__ import annotations

import pytest

from gtm_agent import MockProvider, build_graph, pricing, run_gtm_agent
from gtm_agent.config import DEFAULT_MODEL, DEFAULT_RESEARCH_MODEL
from gtm_agent.llm import LLMResult
from gtm_agent.pricing import PRICES, Cost, Price
from gtm_agent.schemas import Qualification, ResearchBrief
from tests import fakes
from tests.fakes import FakeLLM

MILLION = 1_000_000


def usage(fresh: int = 0, output: int = 0, read: int = 0, written: int = 0) -> dict[str, int]:
    return {
        "input_tokens": fresh,
        "output_tokens": output,
        "cache_read_input_tokens": read,
        "cache_creation_input_tokens": written,
    }


# ── One attempt ──────────────────────────────────────────────────────────────────────────────
def test_the_default_models_have_a_price() -> None:
    # Otherwise every report of a default run would say that it has no estimate.
    assert DEFAULT_MODEL in PRICES and DEFAULT_RESEARCH_MODEL in PRICES
    # Research is routed to its own model to make a run cheaper.
    assert PRICES[DEFAULT_RESEARCH_MODEL].input < PRICES[DEFAULT_MODEL].input
    assert PRICES[DEFAULT_RESEARCH_MODEL].output < PRICES[DEFAULT_MODEL].output


@pytest.mark.parametrize(
    ("model", "tokens", "expected"),
    [
        ("claude-opus-5-5", usage(fresh=MILLION), 4.00),
        ("claude-opus-5-5", usage(output=MILLION), 20.00),
        ("claude-opus-5-5", usage(read=MILLION), 0.20),
        ("claude-opus-5-5", usage(written=MILLION), 5.00),  # 1.25 times the input price
        ("claude-sonnet-5-5", usage(fresh=MILLION, output=MILLION), 12.00),
        ("claude-sonnet-5-5", usage(read=MILLION, written=MILLION), 2.60),
        ("claude-haiku-5-5", usage(fresh=50_000, output=10_000), 0.01),
    ],
)
def test_each_kind_of_token_has_its_own_price(model: str, tokens: dict[str, int], expected: float) -> None:
    assert pricing.cost_of_attempt(model, tokens) == pytest.approx(expected)


def test_a_typical_call_costs_what_the_arithmetic_says() -> None:
    # 2,300 input and 600 output tokens on claude-opus-5-5: 2,300 * $4 + 600 * $20, per million.
    assert pricing.cost_of_attempt("claude-opus-5-5", usage(fresh=2_300, output=600)) == pytest.approx(0.0212)
    # The same call on claude-haiku-5-5 is forty times cheaper.
    assert pricing.cost_of_attempt("claude-haiku-5-5", usage(fresh=2_300, output=600)) == pytest.approx(
        0.00053
    )


def test_a_long_prompt_moves_haiku_to_its_second_rate_card() -> None:
    at_the_limit = pricing.cost_of_attempt("claude-haiku-5-5", usage(fresh=100_000, output=1_000))
    over_it = pricing.cost_of_attempt("claude-haiku-5-5", usage(fresh=100_001, output=1_000))

    assert at_the_limit == pytest.approx(0.0105)  # 100,000 * $0.10 + 1,000 * $0.50
    assert over_it == pytest.approx(0.0525, rel=1e-4)  # 100,001 * $0.50 + 1,000 * $2.50
    # What counts is the size of the whole prompt, the cached part included.
    cached = pricing.cost_of_attempt("claude-haiku-5-5", usage(fresh=1_000, read=99_500, output=1_000))
    assert cached == pytest.approx((1_000 * 0.50 + 99_500 * 0.05 + 1_000 * 2.50) / MILLION)


def test_a_model_without_a_price_has_no_estimate() -> None:
    assert pricing.cost_of_attempt("claude-from-the-future", usage(fresh=1_000)) is None
    assert pricing.cost_of_attempt("", usage(fresh=1_000)) is None


def test_missing_and_malformed_counters_count_as_zero() -> None:
    assert pricing.cost_of_attempt("claude-opus-5-5", {}) == 0
    odd = {"input_tokens": None, "output_tokens": "many", "cache_read_input_tokens": True}
    assert pricing.cost_of_attempt("claude-opus-5-5", odd) == 0


def test_every_price_is_positive_and_ordered_as_prices_are() -> None:
    def check(price: Price) -> None:
        assert 0 < price.cache_read < price.input < price.cache_write < price.output

    for price in PRICES.values():
        check(price)
        assert (price.long_prompt is None) == (price.long_prompt_over is None)
        if price.long_prompt is not None:
            check(price.long_prompt)
            assert price.long_prompt.input > price.input


# ── A run's usage, model by model ────────────────────────────────────────────────────────────
def test_an_attempt_becomes_an_entry_with_its_cost() -> None:
    model, entry = pricing.attempt_record({"model": "claude-opus-5-5", **usage(fresh=1_000, output=100)})

    assert model == "claude-opus-5-5"
    assert entry == {"llm_calls": 1, **usage(fresh=1_000, output=100), "cost_usd": pytest.approx(0.006)}


def test_an_attempt_on_an_unpriced_model_is_kept_without_a_cost() -> None:
    model, entry = pricing.attempt_record({"model": "my-model", **usage(fresh=1_000)})
    assert (model, "cost_usd" in entry, entry["input_tokens"]) == ("my-model", False, 1_000)
    assert pricing.attempt_record({})[0] == "unknown"


def test_a_calls_usage_is_the_sum_of_its_attempts() -> None:
    attempts = [
        {"model": "claude-opus-5-5", **usage(fresh=1_000)},
        {"model": "claude-opus-4-8", **usage(fresh=1_100, output=300, read=50)},
    ]

    assert pricing.call_usage(attempts) == {
        "llm_calls": 1,
        **usage(fresh=2_100, output=300, read=50),
    }
    # A call whose response reported nothing was still a call.
    assert pricing.call_usage([]) == {"llm_calls": 1, **usage()}


def test_usage_adds_up_model_by_model() -> None:
    first = dict([pricing.attempt_record({"model": "claude-opus-5-5", **usage(fresh=1_000, output=100)})])
    second = dict([pricing.attempt_record({"model": "claude-opus-5-5", **usage(fresh=3_000, read=500)})])
    third = dict([pricing.attempt_record({"model": "claude-haiku-5-5", **usage(fresh=2_000, output=400)})])

    merged = pricing.merge_usage_by_model(pricing.merge_usage_by_model(first, second), third)

    assert merged["claude-opus-5-5"] == {
        "llm_calls": 2,
        **usage(fresh=4_000, output=100, read=500),
        "cost_usd": pytest.approx(0.0181),  # 4,000 * $4 + 100 * $20 + 500 * $0.20, per million
    }
    assert merged["claude-haiku-5-5"]["cost_usd"] == pytest.approx(0.0004)
    assert first["claude-opus-5-5"]["llm_calls"] == 1  # the inputs are left as they were
    assert pricing.merge_usage_by_model(None, None) == {}


def test_many_small_costs_add_up_without_rounding_noise() -> None:
    entry = dict([pricing.attempt_record({"model": "claude-haiku-5-5", **usage(fresh=1_000, output=100)})])
    merged: dict[str, dict] = {}
    for _ in range(1_000):
        merged = pricing.merge_usage_by_model(merged, entry)

    assert merged["claude-haiku-5-5"]["cost_usd"] == 0.15  # exactly, not 0.15000000000000002


def test_the_total_says_what_it_could_not_price() -> None:
    by_model = {
        "claude-opus-5-5": {"llm_calls": 4, "cost_usd": 0.0981},
        "claude-haiku-5-5": {"llm_calls": 1, "cost_usd": 0.0004},
        "my-model": {"llm_calls": 2, "input_tokens": 900},
    }
    cost = pricing.total_cost(by_model)

    assert cost == Cost(
        usd=0.0985,
        by_model={"claude-opus-5-5": 0.0981, "claude-haiku-5-5": 0.0004},
        unpriced=("my-model",),
    )
    assert cost.known is True
    assert cost.as_dict() == {
        "usd": 0.0985,
        "by_model": {"claude-opus-5-5": 0.0981, "claude-haiku-5-5": 0.0004},
        "unpriced_models": ["my-model"],
        "prices_as_of": pricing.PRICES_AS_OF,
    }
    assert pricing.total_cost(None) == Cost(usd=0.0, by_model={})
    assert pricing.total_cost({"my-model": {"llm_calls": 1}}).known is False


@pytest.mark.parametrize(
    ("value", "shown"),
    [(0.0, "$0.0000"), (0.00053, "$0.0005"), (0.0985, "$0.0985"), (0.99996, "$1.0000"), (1.0, "$1.00")],
)
def test_small_amounts_keep_four_decimals(value: float, shown: str) -> None:
    assert pricing.format_usd(value) == shown


def test_large_amounts_are_shown_to_the_cent() -> None:
    assert pricing.format_usd(12.3456) == "$12.35"
    assert pricing.format_usd(1234.5) == "$1,234.50"


# ── In a run ─────────────────────────────────────────────────────────────────────────────────
def test_a_run_records_its_usage_and_cost_by_model() -> None:
    llm = FakeLLM({Qualification: fakes.qualification("disqualified", 10, 5)}, model="claude-opus-5-5")
    state = run_gtm_agent({"company": "TinyFox Studio"}, llm=llm)

    # Two calls of 100 input and 20 output tokens each.
    assert state["usage"] == {"llm_calls": 2, "input_tokens": 200, "output_tokens": 40}
    assert state["usage_by_model"] == {
        "claude-opus-5-5": {
            "llm_calls": 2,
            **usage(fresh=200, output=40),
            "cost_usd": pytest.approx(0.0016),  # 200 * $4 + 40 * $20, per million
        }
    }


def test_the_attempts_of_a_fallback_are_priced_on_their_own_models() -> None:
    class Declined(FakeLLM):
        """Every answer comes from a fallback model, after the model that was asked declined."""

        def extract(self, system: str, user: str, schema: type) -> LLMResult:
            result = super().extract(system, user, schema)
            attempts = (
                {"model": "claude-opus-5-5", **usage(fresh=1_000)},
                {"model": "claude-opus-4-8", **usage(fresh=1_000, output=200)},
            )
            return LLMResult(result.output, result.usage, "claude-opus-4-8", True, attempts)

    llm = Declined({Qualification: fakes.qualification("disqualified", 10, 5)})
    state = run_gtm_agent({"company": "TinyFox Studio"}, llm=llm)

    by_model = state["usage_by_model"]
    assert by_model["claude-opus-5-5"]["cost_usd"] == pytest.approx(2 * 0.004)
    assert by_model["claude-opus-4-8"]["cost_usd"] == pytest.approx(2 * (0.005 + 0.005))
    # One call answered by a fallback is two attempts, one on each model.
    assert state["usage"]["llm_calls"] == 2
    assert [by_model[model]["llm_calls"] for model in ("claude-opus-5-5", "claude-opus-4-8")] == [2, 2]


def test_a_run_on_a_model_without_a_price_still_records_its_tokens() -> None:
    state = run_gtm_agent(
        {"company": "TinyFox Studio"}, llm=FakeLLM({Qualification: fakes.qualification("disqualified")})
    )

    assert state["usage_by_model"] == {"fake-model": {"llm_calls": 2, **usage(fresh=200, output=40)}}
    assert pricing.total_cost(state["usage_by_model"]) == Cost(usd=0.0, by_model={}, unpriced=("fake-model",))


def test_a_reused_thread_does_not_carry_the_last_runs_cost() -> None:
    llm = FakeLLM({Qualification: fakes.qualification("disqualified")}, model="claude-opus-5-5")
    graph = build_graph(provider=MockProvider(), llm=llm)

    run_gtm_agent({"company": "TinyFox Studio"}, graph=graph, thread_id="t")
    again = run_gtm_agent({"company": "TinyFox Studio"}, graph=graph, thread_id="t")

    assert again["usage_by_model"]["claude-opus-5-5"]["llm_calls"] == 2
    assert llm.schemas() == [ResearchBrief, Qualification] * 2
