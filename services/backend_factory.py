"""Backend factory selecting Local AI Mode (default) or optional AWS Cloud Mode.

Local AI Mode runs strictly offline using Falconsai/nsfw_image_detection and SQLite,
even if AWS configuration is missing or boto3 is unavailable. AWS Cloud Mode imports
Boto3 adapters lazily only when explicitly requested.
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
from utils.aws_config import (
    AWSConfig,
    is_aws_configured,
    load_aws_config,
    with_backend_mode,
)


@dataclass
class BackendBundle:
    """Active storage + moderation service pair conforming to backend Protocols."""

    mode: str
    store: HistoryStoreProtocol
    get_service: Callable[[ModerationThresholds], ModerationServiceProtocol]
    model_label: str
    storage_label: str
    device_label: str = "CPU"
    aws_config: Optional[AWSConfig] = None


def build_backend(
    local_model_loader: Callable[[], object],
    mode: Optional[str] = None,
    db_path: Optional[Path] = None,
    aws_config: Optional[AWSConfig] = None,
) -> BackendBundle:
    """Build either Local AI Mode (default) or AWS Cloud Mode behind common Protocols."""
    base_cfg = aws_config or load_aws_config()
    cfg = with_backend_mode(base_cfg, mode) if mode is not None else base_cfg

    if cfg.backend == "aws":
        configured, missing = is_aws_configured(cfg)
        if not configured:
            raise ValueError(
                "AWS Cloud Mode requires configuration for: "
                f"{', '.join(missing)}. Set the required environment variables "
                "or switch back to Local AI Mode."
            )

        try:
            from database.athena_store import AthenaHistoryStore
            from database.cached_store import CachedHistoryStore
            from services.aws_moderation_service import AWSModerationService
        except ImportError as exc:
            raise RuntimeError(
                "AWS Cloud Mode requires boto3/botocore to be installed. "
                "Install requirements-aws-dev.txt or switch to Local AI Mode."
            ) from exc

        raw_store = AthenaHistoryStore(aws_config=cfg)
        aws_store: HistoryStoreProtocol = CachedHistoryStore(raw_store, ttl_seconds=20.0)

        def _get_aws_service(thresholds: ModerationThresholds) -> ModerationServiceProtocol:
            return AWSModerationService(aws_config=cfg, thresholds=thresholds)

        return BackendBundle(
            mode="aws",
            store=aws_store,
            get_service=_get_aws_service,
            model_label="Amazon Rekognition (DetectModerationLabels)",
            storage_label=f"S3 ({cfg.s3_bucket}) + Athena ({cfg.athena_database}.{cfg.athena_table})",
            device_label="AWS CLOUD",
            aws_config=cfg,
        )

    # Default Local AI Mode: SQLite + Falconsai/nsfw_image_detection (zero AWS calls)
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
        aws_config=None,
    )
