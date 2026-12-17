"""AWS S3 + event-driven Lambda + Rekognition moderation service adapter.

Implements ModerationServiceProtocol so the Streamlit dashboard can run against
either Local CPU mode (default) or AWS Cloud mode cleanly.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, Optional, Tuple, Union
import uuid

from botocore.exceptions import BotoCoreError, ClientError

from aws_lambda.handler import derive_record_id, derive_result_key
from aws_lambda.rekognition_policy import REKOGNITION_LIMITATIONS_NOTE
from services.decision_engine import ModerationResult, ModerationThresholds
from services.interfaces import HistoryStoreProtocol
from utils.aws_config import AWSConfig, create_boto3_session, load_aws_config
from utils.config import TEST_DATA_DIR
from utils.exceptions import ModerationAppError
from utils.image_utils import get_image_metadata, load_and_validate_image

_TRANSIENT_CODES = {
    "SlowDown",
    "Throttling",
    "ThrottlingException",
    "InternalError",
    "ServiceUnavailable",
}
_CONTENT_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


class AWSModerationError(ModerationAppError):
    """Raised when uploading to S3 or awaiting Lambda moderation results fails."""


class AWSModerationService:
    """Uploads images to S3 uploads/ and retrieves asynchronous Lambda JSON verdicts."""

    def __init__(
        self,
        aws_config: Optional[AWSConfig] = None,
        thresholds: Optional[ModerationThresholds] = None,
        s3_client: Any = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        poll_timeout_sec: float = 25.0,
        poll_interval_sec: float = 1.0,
    ) -> None:
        self.config = aws_config or load_aws_config()
        if not self.config.s3_bucket:
            raise ValueError("AWS_S3_BUCKET must be configured for AWSModerationService.")

        self.thresholds = thresholds or ModerationThresholds()
        self._s3 = s3_client
        self._sleep = sleep_fn
        self.poll_timeout_sec = poll_timeout_sec
        self.poll_interval_sec = poll_interval_sec

    @property
    def s3(self) -> Any:
        if self._s3 is None:
            session = create_boto3_session(self.config)
            self._s3 = session.client("s3", region_name=self.config.region)
        return self._s3

    def update_thresholds(self, thresholds: ModerationThresholds) -> None:
        """Update configurable moderation thresholds attached to new S3 uploads."""
        self.thresholds = thresholds

    def _build_upload_key(self, original_filename: str) -> str:
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(original_filename).name)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        short_uid = uuid.uuid4().hex[:8]
        return f"{self.config.s3_uploads_prefix}{stamp}_{short_uid}_{safe_name}"

    def _call_s3_with_retry(self, fn: Callable[[], Any], max_attempts: int = 3) -> Any:
        last_exc: Optional[Exception] = None
        for attempt in range(1, max_attempts + 1):
            try:
                return fn()
            except ClientError as exc:
                code = str(exc.response.get("Error", {}).get("Code", ""))
                status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
                if code not in _TRANSIENT_CODES and status not in (429, 500, 502, 503, 504):
                    raise AWSModerationError(f"S3 error ({code}): {exc}") from exc
                last_exc = exc
            except BotoCoreError as exc:
                last_exc = exc
            if attempt < max_attempts:
                self._sleep(0.5 * (2 ** (attempt - 1)))
        raise AWSModerationError(f"S3 operation failed after {max_attempts} attempts: {last_exc}") from last_exc

    def _poll_lambda_result(self, result_key: str) -> Dict[str, Any]:
        """Poll S3 results/ prefix until event-driven AWS Lambda writes the JSON record."""
        deadline = time.monotonic() + self.poll_timeout_sec
        while True:
            try:
                resp = self.s3.get_object(Bucket=self.config.s3_bucket, Key=result_key)
                body = resp["Body"].read()
                return json.loads(body.decode("utf-8"))
            except ClientError as exc:
                code = str(exc.response.get("Error", {}).get("Code", ""))
                status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
                if code in ("NoSuchKey", "404", "NotFound"):
                    if time.monotonic() >= deadline:
                        raise AWSModerationError(
                            f"Timed out waiting for AWS Lambda moderation result at '{result_key}'."
                        ) from exc
                    self._sleep(self.poll_interval_sec)
                    continue
                if code in _TRANSIENT_CODES or status in (429, 500, 502, 503, 504):
                    if time.monotonic() >= deadline:
                        raise AWSModerationError(
                            f"Transient S3 error while polling '{result_key}': {exc}"
                        ) from exc
                    self._sleep(self.poll_interval_sec)
                    continue
                raise AWSModerationError(f"Failed reading Lambda result ({code}): {exc}") from exc
            except BotoCoreError as exc:
                if time.monotonic() >= deadline:
                    raise AWSModerationError(f"Network error polling '{result_key}': {exc}") from exc
                self._sleep(self.poll_interval_sec)

    def fetch_image_bytes(self, s3_key: str) -> bytes:
        """Download image bytes from S3 for dashboard preview without modifying S3."""
        resp = self._call_s3_with_retry(
            lambda: self.s3.get_object(Bucket=self.config.s3_bucket, Key=s3_key)
        )
        return resp["Body"].read()

    def moderate_image(
        self,
        source: Union[str, Path, bytes],
        thresholds: Optional[ModerationThresholds] = None,
    ) -> Tuple[ModerationResult, dict]:
        """Validate locally, upload to S3 uploads/, and return Lambda's verdict."""
        raw_bytes = Path(source).read_bytes() if isinstance(source, (str, Path)) else bytes(source)
        filename = Path(source).name if isinstance(source, (str, Path)) else "uploaded_image.png"
        record = self.analyze_and_save(
            raw_bytes=raw_bytes,
            original_filename=filename,
            thresholds=thresholds,
            store=None,
        )
        active_thresholds = thresholds or self.thresholds
        mod_result = ModerationResult(
            decision=record["decision"],
            predicted_label=record["predicted_label"],
            confidence=float(record["confidence"]),
            all_scores=dict(record.get("all_scores", {})),
            processing_time_ms=float(record["processing_time_ms"]),
            explanation=record["explanation"],
            limitations_note=REKOGNITION_LIMITATIONS_NOTE,
            thresholds_used=active_thresholds,
            model_id=record["model_id"],
            is_uncertain=record["decision"] == "REVIEW",
        )
        metadata = {
            "width": record.get("width"),
            "height": record.get("height"),
            "mode": record.get("mode"),
        }
        return mod_result, metadata

    def analyze_and_save(
        self,
        raw_bytes: bytes,
        original_filename: str,
        thresholds: Optional[ModerationThresholds] = None,
        store: Optional[HistoryStoreProtocol] = None,
        test_data_dir: Path = TEST_DATA_DIR,
    ) -> Dict[str, Any]:
        """Validate locally, upload to S3 uploads/, and await Lambda's JSON output in results/."""
        del store, test_data_dir  # Lambda persists results to S3 results/ queried by Athena
        rgb_image = load_and_validate_image(raw_bytes)
        metadata = get_image_metadata(rgb_image)
        active = thresholds or self.thresholds

        ext = Path(original_filename).suffix.lower()
        content_type = _CONTENT_TYPES.get(ext, "application/octet-stream")
        upload_key = self._build_upload_key(original_filename)
        result_key = derive_result_key(
            upload_key,
            results_prefix=self.config.s3_results_prefix,
            uploads_prefix=self.config.s3_uploads_prefix,
        )

        # Keep image upload and JSON moderation results in separate S3 prefixes
        s3_metadata = {
            "safe-threshold": f"{active.safe_threshold:.4f}",
            "flag-threshold": f"{active.flag_threshold:.4f}",
            "review-floor": f"{active.unsafe_review_floor:.4f}",
            "min-rekognition-confidence": f"{self.config.rekognition_min_confidence:.2f}",
            "image-width": str(metadata["width"]),
            "image-height": str(metadata["height"]),
            "image-mode": str(metadata["mode"]),
        }
        self._call_s3_with_retry(
            lambda: self.s3.put_object(
                Bucket=self.config.s3_bucket,
                Key=upload_key,
                Body=raw_bytes,
                ContentType=content_type,
                Metadata=s3_metadata,
            )
        )

        lambda_record = self._poll_lambda_result(result_key)
        lambda_record.setdefault("id", derive_record_id(self.config.s3_bucket, upload_key))
        lambda_record.setdefault("filename", Path(original_filename).name)
        lambda_record.setdefault("s3_key", upload_key)
        lambda_record["local_image_path"] = None
        lambda_record["width"] = lambda_record.get("width") or metadata["width"]
        lambda_record["height"] = lambda_record.get("height") or metadata["height"]
        lambda_record["mode"] = lambda_record.get("mode") or metadata["mode"]
        return lambda_record
