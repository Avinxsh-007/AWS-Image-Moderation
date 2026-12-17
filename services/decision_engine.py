"""Moderation Decision Engine: maps AI probabilities into SAFE, FLAGGED, or REVIEW."""

from dataclasses import dataclass
from typing import Dict

from models.classifier import InferenceResult
from utils.config import (
    DEFAULT_FLAG_THRESHOLD,
    DEFAULT_SAFE_THRESHOLD,
    MODEL_LABELS,
    MODEL_LIMITATIONS_NOTE,
)

DECISION_SAFE = "SAFE"
DECISION_FLAGGED = "FLAGGED"
DECISION_REVIEW = "REVIEW"

SAFE_LABELS = {"normal"}
UNSAFE_LABELS = {"nsfw"}
SUPPORTED_LABELS = SAFE_LABELS | UNSAFE_LABELS


@dataclass
class ModerationThresholds:
    """Configurable confidence thresholds for moderation decisions."""

    safe_threshold: float = DEFAULT_SAFE_THRESHOLD
    flag_threshold: float = DEFAULT_FLAG_THRESHOLD
    review_margin_threshold: float = 0.15
    unsafe_review_floor: float = 0.25

    def __post_init__(self) -> None:
        for field_name in (
            "safe_threshold",
            "flag_threshold",
            "review_margin_threshold",
            "unsafe_review_floor",
        ):
            value = getattr(self, field_name)
            if not (0.0 <= value <= 1.0):
                raise ValueError(f"{field_name} must be between 0.0 and 1.0 (got {value}).")

        if self.safe_threshold < 0.5:
            raise ValueError(
                "safe_threshold should be at least 0.50 so uncertain predictions "
                "are routed to REVIEW instead of SAFE."
            )


@dataclass
class ModerationResult:
    """Complete moderation outcome combining AI inference and policy thresholds."""

    decision: str
    predicted_label: str
    confidence: float
    all_scores: Dict[str, float]
    processing_time_ms: float
    explanation: str
    limitations_note: str
    thresholds_used: ModerationThresholds
    model_id: str
    is_uncertain: bool


class ModerationDecisionEngine:
    """Applies configurable policy thresholds to real AI model predictions."""

    def __init__(self, thresholds: ModerationThresholds | None = None) -> None:
        self.thresholds = thresholds or ModerationThresholds()

    def evaluate(self, inference: InferenceResult) -> ModerationResult:
        """Convert an InferenceResult into SAFE, FLAGGED, or REVIEW with an explanation."""
        label = inference.predicted_label
        confidence = float(inference.confidence)
        scores = dict(inference.all_scores)
        t = self.thresholds

        # Rule 0: Handle predictions outside the model's known supported categories
        if label not in SUPPORTED_LABELS:
            explanation = (
                f"Decision is REVIEW because the predicted label '{label}' "
                "is outside the supported moderation categories "
                f"({', '.join(sorted(SUPPORTED_LABELS))}). Manual review is required."
            )
            return ModerationResult(
                decision=DECISION_REVIEW,
                predicted_label=label,
                confidence=confidence,
                all_scores=scores,
                processing_time_ms=inference.processing_time_ms,
                explanation=explanation,
                limitations_note=MODEL_LIMITATIONS_NOTE,
                thresholds_used=t,
                model_id=inference.model_id,
                is_uncertain=True,
            )

        sorted_scores = sorted(scores.values(), reverse=True)
        top_score = sorted_scores[0] if sorted_scores else confidence
        runner_up_score = sorted_scores[1] if len(sorted_scores) > 1 else 0.0
        margin = top_score - runner_up_score

        max_unsafe_score = max(
            (scores.get(unsafe_lbl, 0.0) for unsafe_lbl in UNSAFE_LABELS),
            default=0.0,
        )
        human_label = MODEL_LABELS.get(label, label)

        # Rule 1 & 2: Model's top prediction is an unsafe category
        if label in UNSAFE_LABELS:
            if confidence >= t.flag_threshold:
                explanation = (
                    f"FLAGGED: The model predicted '{label}' ({human_label}) with "
                    f"{confidence * 100:.1f}% confidence, meeting or exceeding the "
                    f"configured flagging threshold ({t.flag_threshold * 100:.0f}%). "
                    "Note: AI predictions are probabilistic and should be verified if needed."
                )
                return self._build_result(
                    DECISION_FLAGGED, inference, explanation, is_uncertain=False
                )

            explanation = (
                f"REVIEW: The model leaned toward '{label}' ({human_label}) at "
                f"{confidence * 100:.1f}% confidence, which is below the configured "
                f"flagging threshold ({t.flag_threshold * 100:.0f}%). Because the "
                "prediction is uncertain, manual review is recommended."
            )
            return self._build_result(
                DECISION_REVIEW, inference, explanation, is_uncertain=True
            )

        # Rule 3: Top two class probabilities are too close (ambiguous boundary)
        if margin < t.review_margin_threshold:
            explanation = (
                f"REVIEW: Although '{label}' scored highest ({confidence * 100:.1f}%), "
                f"the gap between the top two categories is only {margin * 100:.1f}% "
                f"(below the {t.review_margin_threshold * 100:.0f}% ambiguity margin). "
                "Manual review is required."
            )
            return self._build_result(
                DECISION_REVIEW, inference, explanation, is_uncertain=True
            )

        # Rule 4: Safe won, but an unsafe category still carries notable probability
        if max_unsafe_score >= t.unsafe_review_floor:
            explanation = (
                f"REVIEW: '{label}' scored {confidence * 100:.1f}%, but an unsafe "
                f"category still reached {max_unsafe_score * 100:.1f}% (above the "
                f"{t.unsafe_review_floor * 100:.0f}% caution floor). Manual review "
                "is recommended."
            )
            return self._build_result(
                DECISION_REVIEW, inference, explanation, is_uncertain=True
            )

        # Rule 5: Confident safe classification
        if confidence >= t.safe_threshold:
            explanation = (
                f"SAFE: The model predicted '{label}' ({human_label}) with "
                f"{confidence * 100:.1f}% confidence, meeting the configured safe "
                f"threshold ({t.safe_threshold * 100:.0f}%). This indicates low risk "
                "for NSFW/adult content, but is not guaranteed proof of total safety "
                "across unsupported categories."
            )
            return self._build_result(
                DECISION_SAFE, inference, explanation, is_uncertain=False
            )

        # Rule 6: Safe won, but below the required safe confidence threshold
        explanation = (
            f"REVIEW: The model predicted '{label}' ({human_label}) with "
            f"{confidence * 100:.1f}% confidence, which is below the required "
            f"safe threshold ({t.safe_threshold * 100:.0f}%). Manual review is required."
        )
        return self._build_result(
            DECISION_REVIEW, inference, explanation, is_uncertain=True
        )

    def _build_result(
        self,
        decision: str,
        inference: InferenceResult,
        explanation: str,
        is_uncertain: bool,
    ) -> ModerationResult:
        return ModerationResult(
            decision=decision,
            predicted_label=inference.predicted_label,
            confidence=float(inference.confidence),
            all_scores=dict(inference.all_scores),
            processing_time_ms=inference.processing_time_ms,
            explanation=explanation,
            limitations_note=MODEL_LIMITATIONS_NOTE,
            thresholds_used=self.thresholds,
            model_id=inference.model_id,
            is_uncertain=is_uncertain,
        )
