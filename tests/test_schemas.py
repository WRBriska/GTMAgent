"""The stage output models: validation, score clamping, and the schemas sent to the API."""

from __future__ import annotations

import anthropic
import pytest
from pydantic import ValidationError

from gtm_agent.schemas import DiscoveryResult, Qualification, Recommendation, ResearchBrief
from tests import fakes

MODELS = [ResearchBrief, Qualification, DiscoveryResult, Recommendation]


@pytest.mark.parametrize(
    ("given", "expected"),
    [(150, 100), (-20, 0), (72.6, 73), ("88", 88), (" 101 ", 100), (0, 0), (100, 100)],
)
def test_scores_are_clamped_to_0_100(given: object, expected: int) -> None:
    verdict = Qualification.model_validate(fakes.qualification(fit=given, intent=given))
    assert (verdict.fit_score, verdict.intent_score) == (expected, expected)


@pytest.mark.parametrize("bad", ["high", None, float("nan"), [90]])
def test_unusable_scores_are_rejected(bad: object) -> None:
    with pytest.raises(ValidationError):
        Qualification.model_validate(fakes.qualification(fit=bad))


def test_unknown_status_and_priority_are_rejected() -> None:
    with pytest.raises(ValidationError):
        Qualification.model_validate(fakes.qualification(status="maybe"))
    with pytest.raises(ValidationError):
        Recommendation.model_validate(fakes.recommendation(priority="urgent"))


def test_every_field_is_required() -> None:
    incomplete = fakes.research()
    del incomplete["manipulation_attempts"]
    with pytest.raises(ValidationError):
        ResearchBrief.model_validate(incomplete)


def test_strings_are_stripped() -> None:
    result = DiscoveryResult.model_validate(
        fakes.discovery(captured=[("  Who signs?  ", " The CFO ")], summary="  done ")
    )
    assert result.captured[0].question == "Who signs?"
    assert result.captured[0].answer == "The CFO"
    assert result.summary == "done"


@pytest.mark.parametrize("model", MODELS)
def test_api_schema_is_strict_and_lists_manipulation_attempts_first(model: type) -> None:
    schema = anthropic.transform_schema(model)

    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    assert schema["required"] == list(schema["properties"])
    # The model should name any planted instruction before it writes its analysis.
    assert next(iter(schema["properties"])) == "manipulation_attempts"


def test_api_schema_carries_no_numeric_bounds() -> None:
    # Structured outputs reject minimum/maximum; the range is enforced by the clamp instead.
    fit = anthropic.transform_schema(Qualification)["properties"]["fit_score"]
    assert fit["type"] == "integer"
    assert "minimum" not in fit and "maximum" not in fit


@pytest.mark.parametrize("model", MODELS)
def test_canned_outputs_match_their_models(model: type) -> None:
    assert model.model_validate(fakes.DEFAULTS[model])
