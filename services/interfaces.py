"""Backend interfaces (Protocols) decoupling the UI from local vs. AWS implementations.

Local classes (ModerationHistoryStore, ImageModerationService, LocalImageModeratorModel)
satisfy these Protocols today. Future AWS adapters (Amazon S3, AWS Lambda, Amazon
Rekognition, and Amazon Athena) will implement the exact same contracts.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Tuple, Union, runtime_checkable

from PIL import Image

from models.classifier import InferenceResult
from services.decision_engine import ModerationResult, ModerationThresholds


@runtime_checkable
class HistoryStoreProtocol(Protocol):
    """Contract for moderation history & analytics storage (Local SQLite or AWS Athena)."""

    def save_record(self, record: Dict[str, Any]) -> Any:
        """Persist a single moderation result record."""

    def fetch_records(
        self,
        search_query: str = "",
        decisions: Optional[List[str]] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Query moderation history ordered newest-first with optional filters."""

    def get_summary_metrics(self) -> Dict[str, Any]:
        """Return aggregate KPI counts and averages for the dashboard."""

    def clear_all_records(
        self,
        clear_test_images: bool = False,
        test_data_dir: Path = ...,
    ) -> Tuple[int, int]:
        """Clear stored records (and optionally test image copies)."""


@runtime_checkable
class ImageClassifierProtocol(Protocol):
    """Contract for image classification engines (Local SigLIP or Amazon Rekognition)."""

    def load(self) -> None:
        """Prepare the classifier client or local weights."""

    def predict_image(
        self,
        source: Union[str, Path, bytes, Image.Image],
    ) -> InferenceResult:
        """Classify an image and return probabilities and latency."""


@runtime_checkable
class ModerationServiceProtocol(Protocol):
    """Contract for end-to-end moderation orchestration (Local CPU or AWS S3+Lambda)."""

    def update_thresholds(self, thresholds: ModerationThresholds) -> None:
        """Update configurable moderation thresholds."""

    def moderate_image(
        self,
        source: Union[str, Path, bytes],
        thresholds: Optional[ModerationThresholds] = None,
    ) -> Tuple[ModerationResult, dict]:
        """Validate, classify, and evaluate moderation thresholds for one image."""

    def analyze_and_save(
        self,
        raw_bytes: bytes,
        original_filename: str,
        thresholds: Optional[ModerationThresholds] = None,
        store: Optional[HistoryStoreProtocol] = None,
        test_data_dir: Path = ...,
    ) -> Dict[str, Any]:
        """Run moderation, store the image/result, and return the standardized record."""


@runtime_checkable
class RemotePreviewProtocol(Protocol):
    """Optional capability for services that fetch stored remote image previews (e.g. S3)."""

    def fetch_image_bytes(self, s3_key: str) -> bytes:
        """Fetch raw image bytes from remote storage without modifying it."""
