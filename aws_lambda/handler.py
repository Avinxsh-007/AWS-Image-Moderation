"""AWS Lambda event handler for S3-triggered Amazon Rekognition image moderation.

Kept strictly separate from the local PyTorch/Transformers/SQLite prototype so it
can be packaged independently for AWS Lambda in a later deployment milestone.
"""

from datetime import datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import PurePosixPath
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import unquote_plus

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from aws_lambda.rekognition_policy import (
    REKOGNITION_LIMITATIONS_NOTE,
    RekognitionThresholds,
    evaluate_rekognition_labels,
)

logger = logging.getLogger(__name__)

# Amazon Rekognition DetectModerationLabels (S3Object) accepts JPEG and PNG only.
# WebP uploads are converted to PNG (.png key + image/png) client-side before S3 upload.
SUPPORTED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
TRANSIENT_AWS_ERROR_CODES = {
    "Throttling",
    "ThrottlingException",
    "ProvisionedThroughputExceededException",
    "RequestLimitExceeded",
    "ServiceUnavailable",
    "ServiceUnavailableException",
    "InternalServerError",
    "SlowDown",
}
MISSING_OBJECT_ERROR_CODES = {"NoSuchKey", "404", "NotFound"}
PERMANENT_IMAGE_ERROR_CODES = {
    "InvalidImageFormatException",
    "ImageTooLargeException",
    "InvalidParameterException",
    "InvalidS3ObjectException",
    "AccessDenied",
    "AccessDeniedException",
}


class LambdaEventValidationError(ValueError):
    """Raised when an incoming S3 event payload is malformed or unsupported."""


class MissingS3ImageError(FileNotFoundError):
    """Raised when the referenced S3 image object does not exist."""


class PermanentModerationError(RuntimeError):
    """Raised on non-retryable Rekognition or S3 permission/image errors."""


def _normalize_prefix(prefix: str, default: str) -> str:
    clean = (prefix or default).strip().lstrip("/")
    return clean if clean.endswith("/") else f"{clean}/"


def derive_result_key(s3_key: str, results_prefix: str = "results/", uploads_prefix: str = "uploads/") -> str:
    """Build a deterministic S3 output JSON key so duplicate events map to one key."""
    norm_results = _normalize_prefix(results_prefix, "results/")
    norm_uploads = _normalize_prefix(uploads_prefix, "uploads/")

    relative = s3_key[len(norm_uploads):] if s3_key.startswith(norm_uploads) else s3_key.lstrip("/")
    safe_relative = relative.replace("/", "__")
    return f"{norm_results}{safe_relative}.json"


def derive_record_id(bucket: str, s3_key: str) -> str:
    """Create a deterministic record identifier for idempotent Athena rows."""
    digest = hashlib.sha256(f"{bucket}/{s3_key}".encode("utf-8")).hexdigest()
    return digest[:16]


def parse_s3_event(
    event: Any,
    uploads_prefix: str = "uploads/",
) -> List[Tuple[str, str, str]]:
    """Validate an AWS S3 event payload and extract (bucket, decoded_key, etag) tuples."""
    if not isinstance(event, dict):
        raise LambdaEventValidationError("Event payload must be a dictionary.")

    records = event.get("Records")
    if not isinstance(records, list) or not records:
        raise LambdaEventValidationError("S3 event must contain a non-empty 'Records' list.")

    norm_uploads = _normalize_prefix(uploads_prefix, "uploads/")
    parsed: List[Tuple[str, str, str]] = []

    for idx, rec in enumerate(records):
        if not isinstance(rec, dict) or "s3" not in rec:
            raise LambdaEventValidationError(f"Record[{idx}] is missing required 's3' block.")
        event_name = str(rec.get("eventName", ""))
        if event_name and not event_name.startswith("ObjectCreated:"):
            raise LambdaEventValidationError(
                f"Record[{idx}] has unsupported eventName '{event_name}'."
            )

        s3_block = rec["s3"]
        bucket_name = str(s3_block.get("bucket", {}).get("name", "")).strip()
        raw_key = str(s3_block.get("object", {}).get("key", "")).strip()
        etag = str(s3_block.get("object", {}).get("eTag", "")).strip().strip('"')

        if not bucket_name or not raw_key:
            raise LambdaEventValidationError(
                f"Record[{idx}] is missing S3 bucket name or object key."
            )

        decoded_key = unquote_plus(raw_key)
        if not decoded_key.startswith(norm_uploads):
            raise LambdaEventValidationError(
                f"Record[{idx}] key '{decoded_key}' is outside required prefix '{norm_uploads}'."
            )

        suffix = PurePosixPath(decoded_key).suffix.lower()
        if suffix not in SUPPORTED_IMAGE_EXTENSIONS:
            raise LambdaEventValidationError(
                f"Record[{idx}] key '{decoded_key}' has unsupported extension '{suffix or '(none)'}'."
            )

        parsed.append((bucket_name, decoded_key, etag))

    return parsed


def _get_error_code(exc: ClientError) -> str:
    err = exc.response.get("Error", {}) if isinstance(exc.response, dict) else {}
    code = str(err.get("Code", "")).strip()
    if code:
        return code
    status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    return str(status or "")


def _is_transient_client_error(exc: ClientError) -> bool:
    code = _get_error_code(exc)
    if code in TRANSIENT_AWS_ERROR_CODES:
        return True
    status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
    return status in (429, 500, 502, 503, 504)


def _run_with_retries(
    fn: Callable[[], Any],
    max_attempts: int = 3,
    base_delay_sec: float = 0.5,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """Execute a Boto3 operation with bounded exponential backoff on transient failures."""
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except ClientError as exc:
            code = _get_error_code(exc)
            if code in MISSING_OBJECT_ERROR_CODES:
                raise MissingS3ImageError(f"S3 image object not found ({code}).") from exc
            if code in PERMANENT_IMAGE_ERROR_CODES or not _is_transient_client_error(exc):
                raise PermanentModerationError(f"Non-retryable AWS error ({code}): {exc}") from exc
            last_exc = exc
        except BotoCoreError as exc:
            last_exc = exc

        if attempt < max_attempts:
            sleep_fn(base_delay_sec * (2 ** (attempt - 1)))

    raise RuntimeError(
        f"AWS operation failed after {max_attempts} attempt(s): {last_exc}"
    ) from last_exc


def _parse_optional_int(value: Any) -> Optional[int]:
    if value is None or str(value).strip() == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _load_thresholds_from_env_and_metadata(metadata: Dict[str, str]) -> RekognitionThresholds:
    """Build RekognitionThresholds from Lambda env vars, overridden by S3 object metadata."""
    meta = {str(k).lower(): str(v) for k, v in (metadata or {}).items()}

    def _pick(meta_key: str, env_key: str, default: float) -> float:
        raw = meta.get(meta_key) or os.getenv(env_key)
        if raw is None or str(raw).strip() == "":
            return default
        return float(raw)

    return RekognitionThresholds(
        safe_threshold=_pick("safe-threshold", "DEFAULT_SAFE_THRESHOLD", 0.70),
        flag_threshold=_pick("flag-threshold", "DEFAULT_FLAG_THRESHOLD", 0.60),
        review_floor=_pick("review-floor", "DEFAULT_REVIEW_FLOOR", 0.25),
        min_rekognition_confidence=_pick(
            "min-rekognition-confidence",
            "AWS_REKOGNITION_MIN_CONFIDENCE",
            25.0,
        ),
    )


def _check_existing_result(
    s3_client: Any,
    bucket: str,
    result_key: str,
    sleep_fn: Callable[[float], None],
) -> bool:
    """Return True if a moderation result JSON already exists in S3 (idempotency check)."""
    try:
        _run_with_retries(
            lambda: s3_client.head_object(Bucket=bucket, Key=result_key),
            sleep_fn=sleep_fn,
        )
        return True
    except MissingS3ImageError:
        return False


def process_s3_record(
    bucket: str,
    s3_key: str,
    etag: str,
    s3_client: Any,
    rekognition_client: Any,
    uploads_prefix: str = "uploads/",
    results_prefix: str = "results/",
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Dict[str, Any]:
    """Process one S3 upload event idempotently using Rekognition and write JSON to S3."""
    start_time = time.perf_counter()
    result_key = derive_result_key(s3_key, results_prefix=results_prefix, uploads_prefix=uploads_prefix)
    record_id = derive_record_id(bucket, s3_key)

    # Idempotency guard 1: skip if this S3 key was already moderated and stored
    if _check_existing_result(s3_client, bucket, result_key, sleep_fn=sleep_fn):
        logger.info("Duplicate S3 event skipped for %s (existing result: %s)", s3_key, result_key)
        return {
            "status": "duplicate_skipped",
            "id": record_id,
            "s3_key": s3_key,
            "result_key": result_key,
        }

    # Verify source image exists and read optional per-image threshold metadata
    head_resp = _run_with_retries(
        lambda: s3_client.head_object(Bucket=bucket, Key=s3_key),
        sleep_fn=sleep_fn,
    )
    obj_metadata = {str(k).lower(): str(v) for k, v in (head_resp.get("Metadata") or {}).items()}
    thresholds = _load_thresholds_from_env_and_metadata(obj_metadata)
    min_conf = thresholds.effective_min_confidence

    # Run Amazon Rekognition DetectModerationLabels directly on the S3 object
    rek_resp = _run_with_retries(
        lambda: rekognition_client.detect_moderation_labels(
            Image={"S3Object": {"Bucket": bucket, "Name": s3_key}},
            MinConfidence=min_conf,
        ),
        sleep_fn=sleep_fn,
    )

    verdict = evaluate_rekognition_labels(
        labels=rek_resp.get("ModerationLabels", []),
        thresholds=thresholds,
        min_confidence_used=min_conf,
    )
    elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
    filename = PurePosixPath(s3_key).name
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    model_version = str(rek_resp.get("ModerationModelVersion", "DetectModerationLabels"))
    raw_rek_labels = list(rek_resp.get("ModerationLabels", []))

    # Dual-compatible single-line JSON schema matching aws/athena_setup.sql:
    # - Unified dashboard fields (id, filename, s3_key, predicted_label, confidence, ...)
    # - Backward-compatible fields matching existing moderation_results records
    #   (image, bucket, status, moderation_labels, moderation_model_version, processed_at)
    record = {
        "id": record_id,
        "filename": filename,
        "s3_key": s3_key,
        "image": s3_key,
        "bucket": bucket,
        "etag": etag,
        "status": verdict["decision"],
        "predicted_label": verdict["predicted_label"],
        "confidence": verdict["confidence"],
        "all_scores": verdict["all_scores"],
        "rekognition_labels": verdict["rekognition_labels"],
        "moderation_labels": raw_rek_labels,
        "decision": verdict["decision"],
        "processing_mode": "aws",
        "processing_time_ms": elapsed_ms,
        "explanation": verdict["explanation"],
        "limitations_note": REKOGNITION_LIMITATIONS_NOTE,
        "model_id": f"aws-rekognition:{model_version}",
        "moderation_model_version": model_version,
        "width": _parse_optional_int(obj_metadata.get("image-width")),
        "height": _parse_optional_int(obj_metadata.get("image-height")),
        "mode": obj_metadata.get("image-mode") or None,
        "original_filename": obj_metadata.get("original-filename") or filename,
        "timestamp": now_utc,
        "processed_at": now_utc,
    }

    payload_bytes = json.dumps(record, separators=(",", ":")).encode("utf-8")

    # Idempotency guard 2: atomic conditional write prevents concurrent duplicate writes
    try:
        _run_with_retries(
            lambda: s3_client.put_object(
                Bucket=bucket,
                Key=result_key,
                Body=payload_bytes,
                ContentType="application/json",
                IfNoneMatch="*",
            ),
            sleep_fn=sleep_fn,
        )
    except PermanentModerationError as exc:
        if "PreconditionFailed" in str(exc) or "412" in str(exc):
            return {
                "status": "duplicate_skipped",
                "id": record_id,
                "s3_key": s3_key,
                "result_key": result_key,
            }
        raise

    return {
        "status": "processed",
        "id": record_id,
        "s3_key": s3_key,
        "result_key": result_key,
        "decision": record["decision"],
        "record": record,
    }


def lambda_handler(
    event: Dict[str, Any],
    context: Any = None,
    s3_client: Any = None,
    rekognition_client: Any = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Dict[str, Any]:
    """AWS Lambda entrypoint for S3 ObjectCreated image moderation events."""
    uploads_prefix = os.getenv("AWS_S3_UPLOADS_PREFIX", "uploads/")
    results_prefix = os.getenv("AWS_S3_RESULTS_PREFIX", "results/")

    try:
        parsed_records = parse_s3_event(event, uploads_prefix=uploads_prefix)
    except LambdaEventValidationError as exc:
        return {
            "statusCode": 400,
            "processed": 0,
            "duplicates_skipped": 0,
            "errors": [{"error_type": "InvalidS3Event", "message": str(exc)}],
        }

    s3 = s3_client or boto3.client("s3")
    rekognition = rekognition_client or boto3.client("rekognition")

    results: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    processed_count = 0
    duplicate_count = 0

    for bucket, s3_key, etag in parsed_records:
        try:
            outcome = process_s3_record(
                bucket=bucket,
                s3_key=s3_key,
                etag=etag,
                s3_client=s3,
                rekognition_client=rekognition,
                uploads_prefix=uploads_prefix,
                results_prefix=results_prefix,
                sleep_fn=sleep_fn,
            )
            results.append(outcome)
            if outcome["status"] == "processed":
                processed_count += 1
            elif outcome["status"] == "duplicate_skipped":
                duplicate_count += 1
        except MissingS3ImageError as exc:
            logger.warning("Missing S3 image for key '%s': %s", s3_key, exc)
            errors.append({"s3_key": s3_key, "error_type": "MissingS3Image", "message": str(exc)})
        except PermanentModerationError as exc:
            logger.error("Permanent moderation error for key '%s': %s", s3_key, exc)
            errors.append({"s3_key": s3_key, "error_type": "PermanentModerationError", "message": str(exc)})

    status_code = 200 if not errors else 207
    return {
        "statusCode": status_code,
        "processed": processed_count,
        "duplicates_skipped": duplicate_count,
        "results": results,
        "errors": errors,
    }
