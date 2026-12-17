"""Backend factory for the Local AI Image Moderation Application.

AWS integration (Amazon Rekognition, S3, Lambda, Athena) is intentionally disabled
in this local version so all inference and storage run 100% locally.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from database.sqlite_store import ModerationHistoryStore
from models.model_loader import resolve_device
from services.decision_engine import ModerationThresholds
from services.interfaces import HistoryStoreProtocol, ModerationServiceProtocol
from services.moderation_service import ImageModerationService
from utils import config as local_config
from utils.aws_config import get_moderation_backend


@dataclass
class BackendBundle:
    """Active storage + moderation service pair conforming to backend Protocols."""

    mode: str
    store: HistoryStoreProtocol
    get_service: Callable[[ModerationThresholds], ModerationServiceProtocol]
    model_label: str
    storage_label: str
    device_label: str = "cpu"


def build_backend(
    local_model_loader: Callable[[], object],
    db_path: Optional[Path] = None,
) -> BackendBundle:
    """Return the local SQLite + Falconsai/nsfw_image_detection backend."""
    requested_backend = get_moderation_backend()
    if requested_backend == "aws":
        raise ValueError(
            "AWS integration (Rekognition, S3, Lambda, Athena) is disabled in this "
            "local version. Unset MODERATION_BACKEND or set MODERATION_BACKEND=local."
        )

    resolved_db = Path(db_path) if db_path is not None else Path(local_config.DB_PATH)
    local_store: HistoryStoreProtocol = ModerationHistoryStore(resolved_db)
    device_label = resolve_device().upper()

    def _get_local_service(thresholds: ModerationThresholds) -> ModerationServiceProtocol:
        model = local_model_loader()
        return ImageModerationService(model=model, thresholds=thresholds)

    return BackendBundle(
        mode="local",
        store=local_store,
        get_service=_get_local_service,
        model_label=local_config.MODEL_ID,
        storage_label="SQLite + Local Vault",
        device_label=device_label,
    )
