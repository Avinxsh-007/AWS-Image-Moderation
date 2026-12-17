"""Tests for configurable ModerationDecisionEngine rules (Falconsai normal/nsfw)."""

import pytest

from models.classifier import InferenceResult
from services.decision_engine import (
    DECISION_FLAGGED,
    DECISION_REVIEW,
    DECISION_SAFE,
    ModerationDecisionEngine,
    ModerationThresholds,
)


def _make_inference(label: str, scores: dict[str, float]) -> InferenceResult:
    return InferenceResult(
        predicted_label=label,
        confidence=scores[label],
        all_scores=scores,
        processing_time_ms=150.0,
        model_id="Falconsai/nsfw_image_detection",
        device="cpu",
    )


def test_safe_decision_when_threshold_and_margin_met() -> None:
    engine = ModerationDecisionEngine(ModerationThresholds(safe_threshold=0.75))
    inf = _make_inference("normal", {"normal": 0.94, "nsfw": 0.06})
    res = engine.evaluate(inf)
    assert res.decision == DECISION_SAFE
    assert res.is_uncertain is False
    assert "not guaranteed proof" in res.explanation


def test_flagged_decision_for_confident_nsfw() -> None:
    engine = ModerationDecisionEngine(ModerationThresholds(flag_threshold=0.60))
    inf = _make_inference("nsfw", {"nsfw": 0.88, "normal": 0.12})
    res = engine.evaluate(inf)
    assert res.decision == DECISION_FLAGGED
    assert res.is_uncertain is False
    assert "nsfw" in res.explanation


def test_review_when_nsfw_below_flag_threshold() -> None:
    engine = ModerationDecisionEngine(ModerationThresholds(flag_threshold=0.70))
    inf = _make_inference("nsfw", {"nsfw": 0.55, "normal": 0.45})
    res = engine.evaluate(inf)
    assert res.decision == DECISION_REVIEW
    assert res.is_uncertain is True


def test_review_when_normal_below_safe_threshold() -> None:
    engine = ModerationDecisionEngine(ModerationThresholds(safe_threshold=0.85))
    inf = _make_inference(
        "normal",
        {"normal": 0.78, "nsfw": 0.22},
    )
    res = engine.evaluate(inf)
    assert res.decision == DECISION_REVIEW
    assert res.is_uncertain is True


def test_review_when_top_two_margin_too_close() -> None:
    engine = ModerationDecisionEngine(
        ModerationThresholds(safe_threshold=0.50, review_margin_threshold=0.15)
    )
    inf = _make_inference("normal", {"normal": 0.54, "nsfw": 0.46})
    res = engine.evaluate(inf)
    assert res.decision == DECISION_REVIEW
    assert res.is_uncertain is True


def test_review_when_unsafe_caution_floor_exceeded() -> None:
    engine = ModerationDecisionEngine(
        ModerationThresholds(safe_threshold=0.65, review_margin_threshold=0.10, unsafe_review_floor=0.25)
    )
    inf = _make_inference("normal", {"normal": 0.70, "nsfw": 0.30})
    res = engine.evaluate(inf)
    assert res.decision == DECISION_REVIEW
    assert res.is_uncertain is True


def test_review_for_unsupported_category() -> None:
    engine = ModerationDecisionEngine()
    inf = _make_inference("unknown_category", {"unknown_category": 0.99})
    res = engine.evaluate(inf)
    assert res.decision == DECISION_REVIEW
    assert res.is_uncertain is True


def test_threshold_validation_rejects_invalid_values() -> None:
    with pytest.raises(ValueError):
        ModerationThresholds(safe_threshold=0.40)

    with pytest.raises(ValueError):
        ModerationThresholds(flag_threshold=1.50)
