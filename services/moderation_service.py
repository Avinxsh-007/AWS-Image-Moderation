"""End-to-end local moderation service coordinating model inference and decisions."""

import argparse
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

from database.sqlite_store import ModerationHistoryStore
from models.classifier import LocalImageModeratorModel
from services.decision_engine import (
    ModerationDecisionEngine,
    ModerationResult,
    ModerationThresholds,
)
from utils.config import TEST_DATA_DIR
from utils.image_utils import get_image_metadata, load_and_validate_image


def save_uploaded_test_image(
    raw_bytes: bytes,
    original_filename: str,
    target_dir: Path = TEST_DATA_DIR,
) -> Path:
    """Save a copy of an uploaded test image locally inside test_data/."""
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(original_filename).name)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest_path = target_dir / f"{timestamp}_{safe_name}"
    dest_path.write_bytes(raw_bytes)
    return dest_path


class ImageModerationService:
    """Orchestrates local image validation, AI inference, and moderation decisions."""

    def __init__(
        self,
        model: Optional[LocalImageModeratorModel] = None,
        thresholds: Optional[ModerationThresholds] = None,
        allow_download: bool = True,
    ) -> None:
        self.model = model or LocalImageModeratorModel(allow_download=allow_download)
        self.thresholds = thresholds or ModerationThresholds()
        self.engine = ModerationDecisionEngine(thresholds=self.thresholds)

    def update_thresholds(self, thresholds: ModerationThresholds) -> None:
        """Update configurable moderation thresholds at runtime."""
        self.thresholds = thresholds
        self.engine = ModerationDecisionEngine(thresholds=thresholds)

    def moderate_image(
        self,
        source: Union[str, Path, bytes],
        thresholds: Optional[ModerationThresholds] = None,
    ) -> Tuple[ModerationResult, dict]:
        """Validate, infer locally, and apply moderation thresholds to one image."""
        rgb_image = load_and_validate_image(source)
        metadata = get_image_metadata(rgb_image)
        inference = self.model.predict_image(rgb_image)

        engine = (
            ModerationDecisionEngine(thresholds)
            if thresholds is not None
            else self.engine
        )
        moderation_result = engine.evaluate(inference)
        return moderation_result, metadata

    def analyze_and_save(
        self,
        raw_bytes: bytes,
        original_filename: str,
        thresholds: Optional[ModerationThresholds] = None,
        store: Optional[ModerationHistoryStore] = None,
        test_data_dir: Path = TEST_DATA_DIR,
    ) -> Dict[str, Any]:
        """Run local moderation, save a copy to test_data/, and persist to SQLite."""
        result, metadata = self.moderate_image(raw_bytes, thresholds=thresholds)
        saved_path = save_uploaded_test_image(raw_bytes, original_filename, test_data_dir)

        record: Dict[str, Any] = {
            "filename": Path(original_filename).name,
            "local_image_path": str(saved_path),
            "predicted_label": result.predicted_label,
            "confidence": float(result.confidence),
            "all_scores": dict(result.all_scores),
            "decision": result.decision,
            "processing_time_ms": float(result.processing_time_ms),
            "explanation": result.explanation,
            "model_id": result.model_id,
            "processing_mode": "local",
            "width": metadata["width"],
            "height": metadata["height"],
            "mode": metadata["mode"],
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        if store is not None:
            record["id"] = store.save_record(record)

        return record


def _cli_main(argv: Optional[list[str]] = None) -> int:
    """Run local AI inference + ModerationDecisionEngine from PowerShell."""
    parser = argparse.ArgumentParser(
        description="Run local AI moderation analysis on a single image."
    )
    parser.add_argument("image_path", type=Path, help="Path to local image file.")
    parser.add_argument(
        "--safe-threshold",
        type=float,
        default=0.70,
        help="Minimum confidence (0.50-1.0) required for SAFE decision.",
    )
    parser.add_argument(
        "--flag-threshold",
        type=float,
        default=0.60,
        help="Minimum confidence (0.0-1.0) required for FLAGGED decision.",
    )
    args = parser.parse_args(argv)

    thresholds = ModerationThresholds(
        safe_threshold=args.safe_threshold,
        flag_threshold=args.flag_threshold,
    )
    service = ImageModerationService(thresholds=thresholds, allow_download=False)
    result, metadata = service.moderate_image(args.image_path)

    print(f"Image Size:      {metadata['width']}x{metadata['height']} ({metadata['mode']})")
    print(f"Predicted Class: {result.predicted_label}")
    print(f"Confidence:      {result.confidence:.4f} ({result.confidence * 100:.2f}%)")
    print(f"Final Decision:  {result.decision}")
    print(f"Processing Time: {result.processing_time_ms:.1f} ms")
    print(f"Explanation:     {result.explanation}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli_main())
