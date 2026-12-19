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
        """Return the independent Rekognition API detection threshold."""
        return self.min_rekognition_confidence

def _clamp_01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def evaluate_rekognition_labels(
    labels: List[Dict[str, Any]],
    thresholds: Optional[RekognitionThresholds] = None,
    min_confidence_used: Optional[float] = None,
) -> Dict[str, Any]:
    """Map Rekognition labels into SAFE, FLAGGED, or REVIEW."""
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

        try:
            raw_conf = float(item.get("Confidence", 0.0))
        except (TypeError, ValueError):
            continue

        if not 0.0 <= raw_conf <= 100.0:
            continue

        norm_conf = raw_conf / 100.0
        parent = str(item.get("ParentName", "")).strip()

        normalized_labels.append({
            "name": name,
            "parent_name": parent,
            "confidence": round(norm_conf, 6),
            "raw_confidence": round(raw_conf, 4),
        })

        if name not in all_scores or norm_conf > all_scores[name]:
            all_scores[name] = round(norm_conf, 6)

    # Case 1: Rekognition returned no moderation labels above used_min_conf.
    # No detected labels do not establish a numerical safe probability.
    if not normalized_labels:
        safe_min_conf_limit = (1.0 - t.safe_threshold) * 100.0

        if used_min_conf <= safe_min_conf_limit:
            return {
                "decision": DECISION_SAFE,
                "predicted_label": "safe_normal",
                "confidence": None,
                "all_scores": {},
                "rekognition_labels": [],
                "explanation": (
                    "SAFE: No moderation labels were returned at the configured "
                    f"{used_min_conf:.1f}% detection threshold. The configured "
                    "detection sensitivity meets the application's safe-policy "
                    "requirement. This is not a numerical safety probability "
                    "or a guarantee that the image is safe."
                ),
            }

        return {
            "decision": DECISION_REVIEW,
            "predicted_label": "safe_normal",
            "confidence": None,
            "all_scores": {},
            "rekognition_labels": [],
            "explanation": (
                "REVIEW: No moderation labels were returned, but the configured "
                f"detection threshold ({used_min_conf:.1f}%) is too coarse for "
                f"the application's safe-policy requirement "
                f"({safe_min_conf_limit:.1f}% maximum). Manual review recommended."
            ),
        }

    top_item = max(normalized_labels, key=lambda x: x["confidence"])
    top_name = top_item["name"]
    top_conf = top_item["confidence"]

    if top_conf >= t.flag_threshold:
        decision = DECISION_FLAGGED
        explanation = (
            f"FLAGGED: Rekognition detected '{top_name}' at "
            f"{top_conf * 100:.1f}% confidence, meeting the "
            f"flag threshold of {t.flag_threshold * 100:.0f}%."
        )
    else:
        decision = DECISION_REVIEW
        explanation = (
            f"REVIEW: Rekognition detected '{top_name}' at "
            f"{top_conf * 100:.1f}% confidence, below the "
            f"flag threshold of {t.flag_threshold * 100:.0f}%. "
            "Manual review is recommended."
        )

    return {
        "decision": decision,
        "predicted_label": top_name,
        "confidence": round(top_conf, 6),
        "all_scores": all_scores,
        "rekognition_labels": normalized_labels,
        "explanation": explanation,
    }