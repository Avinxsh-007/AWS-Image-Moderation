"""Configurable moderation decision policy for Amazon Rekognition labels.

This module uses only Python's standard library so it runs inside AWS Lambda
without PyTorch, Transformers, or local AI dependencies.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

DECISION_SAFE = "SAFE"
DECISION_FLAGGED = "FLAGGED"
DECISION_REVIEW = "REVIEW"

REKOGNITION_LIMITATIONS_NOTE = (
    "Amazon Rekognition DetectModerationLabels provides probabilistic category "
    "confidence scores. SAFE indicates no moderation labels exceeded configured "
    "thresholds and should not be treated as guaranteed proof across custom policies."
)


@dataclass(frozen=True)
class RekognitionThresholds:
    """Configurable thresholds (0.0-1.0 scale) for Rekognition moderation verdicts."""

    safe_threshold: float = 0.70
    flag_threshold: float = 0.60
    review_floor: float = 0.25
    min_rekognition_confidence: float = 25.0

    def __post_init__(self) -> None:
        for name in ("safe_threshold", "flag_threshold", "review_floor"):
            val = getattr(self, name)
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be between 0.0 and 1.0 (got {val}).")
        if self.safe_threshold < 0.50:
            raise ValueError("safe_threshold must be at least 0.50.")
        if not (0.0 <= self.min_rekognition_confidence <= 100.0):
            raise ValueError("min_rekognition_confidence must be between 0.0 and 100.0.")

    @property
    def effective_min_confidence(self) -> float:
        """Compute DetectModerationLabels MinConfidence (0-100) aligned with safe_threshold."""
        required_floor = max(10.0, round((1.0 - self.safe_threshold) * 100.0, 2))
        return min(self.min_rekognition_confidence, required_floor)


def _clamp_01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def evaluate_rekognition_labels(
    labels: List[Dict[str, Any]],
    thresholds: Optional[RekognitionThresholds] = None,
    min_confidence_used: Optional[float] = None,
) -> Dict[str, Any]:
    """Map Rekognition DetectModerationLabels output into SAFE, FLAGGED, or REVIEW."""
    t = thresholds or RekognitionThresholds()
    used_min_conf = (
        float(min_confidence_used)
        if min_confidence_used is not None
        else t.effective_min_confidence
    )

    normalized_labels: List[Dict[str, Any]] = []
    all_scores: Dict[str, float] = {}

    for item in labels:
        name = str(item.get("Name", "")).strip()
        if not name:
            continue
        raw_conf = float(item.get("Confidence", 0.0))
        norm_conf = _clamp_01(raw_conf / 100.0)
        parent = str(item.get("ParentName", "")).strip()
        normalized_labels.append(
            {
                "name": name,
                "parent_name": parent,
                "confidence": round(norm_conf, 6),
                "raw_confidence": round(raw_conf, 4),
            }
        )
        # Keep highest confidence if both parent and sub-label appear with same name
        if name not in all_scores or norm_conf > all_scores[name]:
            all_scores[name] = round(norm_conf, 6)

    # Case 1: Rekognition returned no moderation labels above used_min_conf
    if not normalized_labels:
        implied_safe_floor = _clamp_01(1.0 - (used_min_conf / 100.0))
        all_scores["safe_normal"] = round(implied_safe_floor, 6)

        if implied_safe_floor >= t.safe_threshold:
            return {
                "decision": DECISION_SAFE,
                "predicted_label": "safe_normal",
                "confidence": round(implied_safe_floor, 6),
                "all_scores": all_scores,
                "rekognition_labels": [],
                "explanation": (
                    f"SAFE: Amazon Rekognition detected no moderation labels above "
                    f"{used_min_conf:.1f}% sensitivity, establishing at least "
                    f"{implied_safe_floor * 100:.1f}% safe margin (meeting "
                    f"safe_threshold {t.safe_threshold * 100:.0f}%). "
                    "Not guaranteed proof across custom policies."
                ),
            }

        return {
            "decision": DECISION_REVIEW,
            "predicted_label": "safe_normal",
            "confidence": round(implied_safe_floor, 6),
            "all_scores": all_scores,
            "rekognition_labels": [],
            "explanation": (
                f"REVIEW: No Rekognition labels exceeded {used_min_conf:.1f}%, "
                f"which yields an implied safe margin of {implied_safe_floor * 100:.1f}% "
                f"(below safe_threshold {t.safe_threshold * 100:.0f}%). Manual review recommended."
            ),
        }

    # Case 2: At least one moderation label was returned
    top_item = max(normalized_labels, key=lambda x: x["confidence"])
    top_name = top_item["name"]
    top_conf = top_item["confidence"]
    all_scores.setdefault("safe_normal", round(_clamp_01(1.0 - top_conf), 6))

    if top_conf >= t.flag_threshold:
        return {
            "decision": DECISION_FLAGGED,
            "predicted_label": top_name,
            "confidence": round(top_conf, 6),
            "all_scores": all_scores,
            "rekognition_labels": normalized_labels,
            "explanation": (
                f"FLAGGED: Amazon Rekognition detected '{top_name}' at "
                f"{top_conf * 100:.1f}% confidence, meeting or exceeding "
                f"flag_threshold ({t.flag_threshold * 100:.0f}%)."
            ),
        }

    if top_conf >= t.review_floor:
        return {
            "decision": DECISION_REVIEW,
            "predicted_label": top_name,
            "confidence": round(top_conf, 6),
            "all_scores": all_scores,
            "rekognition_labels": normalized_labels,
            "explanation": (
                f"REVIEW: Amazon Rekognition detected '{top_name}' at "
                f"{top_conf * 100:.1f}% confidence, which is below flag_threshold "
                f"({t.flag_threshold * 100:.0f}%) but above review_floor "
                f"({t.review_floor * 100:.0f}%). Manual review is required."
            ),
        }

    # Label was weak (< review_floor); check whether remaining safe confidence meets safe_threshold
    safe_conf = all_scores["safe_normal"]
    if safe_conf >= t.safe_threshold:
        return {
            "decision": DECISION_SAFE,
            "predicted_label": "safe_normal",
            "confidence": round(safe_conf, 6),
            "all_scores": all_scores,
            "rekognition_labels": normalized_labels,
            "explanation": (
                f"SAFE: Low-signal label '{top_name}' ({top_conf * 100:.1f}%) remained "
                f"below review_floor ({t.review_floor * 100:.0f}%), leaving "
                f"{safe_conf * 100:.1f}% safe confidence."
            ),
        }

    return {
        "decision": DECISION_REVIEW,
        "predicted_label": top_name,
        "confidence": round(top_conf, 6),
        "all_scores": all_scores,
        "rekognition_labels": normalized_labels,
        "explanation": (
            f"REVIEW: Borderline Rekognition signal '{top_name}' ({top_conf * 100:.1f}%) "
            f"leaves {safe_conf * 100:.1f}% safe confidence (below safe_threshold "
            f"{t.safe_threshold * 100:.0f}%). Manual review recommended."
        ),
    }
