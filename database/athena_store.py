"""Amazon Athena + S3 storage adapter implementing HistoryStoreProtocol.

Designed for optional AWS mode ('MODERATION_BACKEND=aws'). Local SQLite remains
the default until AWS mode is explicitly configured and enabled.
"""

import math
import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from botocore.exceptions import BotoCoreError, ClientError

from aws_lambda.handler import derive_record_id, derive_result_key
from aws_lambda.rekognition_policy import REKOGNITION_LIMITATIONS_NOTE
from utils.aws_config import AWSConfig, create_boto3_session, load_aws_config
from utils.config import TEST_DATA_DIR
from utils.exceptions import ModerationAppError

_SAFE_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TRANSIENT_CODES = {
    "ThrottlingException",
    "TooManyRequestsException",
    "InternalServerException",
    "ServiceUnavailable",
    "SlowDown",
}


class AWSStorageError(ModerationAppError):
    """Raised when Amazon Athena or Amazon S3 storage operations fail."""


def _validate_identifier(name: str, label: str) -> str:
    clean = (name or "").strip()
    if not _SAFE_IDENTIFIER_RE.match(clean):
        raise ValueError(
            f"Unsafe Athena {label} identifier '{name}'. "
            "Only letters, digits, and underscores are allowed."
        )
    return clean


def _parse_athena_map_or_json(raw_val: Optional[str]) -> Dict[str, float]:
    """Parse Athena MAP<STRING, DOUBLE> output ('{k=0.9, ...}') or JSON string."""
    if not raw_val:
        return {}
    text = raw_val.strip()
    if not text or text == "{}":
        return {}

    if text.startswith("{") and ":" in text:
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                return {str(k): float(v) for k, v in parsed.items()}
        except (ValueError, TypeError):
            pass

    # Athena TEXT/CSV output formats MAP<STRING, DOUBLE> as "{key1=0.9, key2=0.1}"
    if text.startswith("{") and text.endswith("}"):
        inner = text[1:-1].strip()
        if not inner:
            return {}
        result: Dict[str, float] = {}
        for part in inner.split(","):
            if "=" not in part:
                continue
            key, val = part.split("=", 1)
            try:
                result[key.strip().strip('"').strip("'")] = float(val.strip())
            except ValueError:
                continue
        return result

    return {}



def _parse_labels_json(raw_val: Optional[str]) -> List[Dict[str, Any]]:
    """Parse Athena JSON-formatted Rekognition labels safely."""
    if not raw_val:
        return []

    text = raw_val.strip()
    if not text or text.lower() in ("[]", "null"):
        return []

    try:
        parsed = json.loads(text)
    except (ValueError, TypeError):
        return []

    if not isinstance(parsed, list):
        return []

    normalized: List[Dict[str, Any]] = []

    for item in parsed:
        if not isinstance(item, dict):
            continue

        name = str(item.get("name") or item.get("Name") or "").strip()
        if not name:
            continue

        # Explicit raw_confidence and AWS Confidence are percentages.
        if item.get("raw_confidence") is not None:
            value = item["raw_confidence"]
            is_percentage = True
        elif item.get("Confidence") is not None:
            value = item["Confidence"]
            is_percentage = True
        else:
            # The application's lowercase confidence is normalized (0–1).
            value = item.get("confidence", 0.0)
            is_percentage = False

        try:
            confidence_value = float(value)
        except (TypeError, ValueError):
            continue

        if not math.isfinite(confidence_value):
            continue

        if is_percentage:
            raw_pct = confidence_value
        elif 0.0 <= confidence_value <= 1.0:
            raw_pct = confidence_value * 100.0
        elif 1.0 < confidence_value <= 100.0:
            raw_pct = confidence_value
        else:
            continue

        if not 0.0 <= raw_pct <= 100.0:
            continue

        parent = str(
            item.get("parent_name")
            or item.get("ParentName")
            or item.get("parentname")
            or ""
        ).strip()

        normalized.append({
            "name": name,
            "parent_name": parent,
            "confidence": round(raw_pct / 100.0, 6),
            "raw_confidence": round(raw_pct, 4),
        })

    return normalized


def _normalize_legacy_decision(raw_status: Optional[str]) -> str:
    """Map legacy Athena status values cleanly onto SAFE / FLAGGED / REVIEW."""
    val = str(raw_status or "").strip().upper()
    if val in ("SAFE", "FLAGGED", "REVIEW"):
        return val
    if val in ("CLEAN", "APPROVED", "NORMAL", "OK"):
        return "SAFE"
    if val in ("UNSAFE", "BLOCKED", "REJECTED"):
        return "FLAGGED"
    return "REVIEW"


def _to_optional_int(val: Optional[str]) -> Optional[int]:
    if val is None or str(val).strip() == "":
        return None
    try:
        return int(float(val))
    except ValueError:
        return None


def _to_float(val: Optional[str], default: float = 0.0) -> float:
    if val is None or str(val).strip() == "":
        return default
    try:
        return float(val)
    except ValueError:
        return default


class AthenaHistoryStore:
    """Queries moderation history from Amazon Athena and manages S3 result JSONs."""

    def __init__(
        self,
        aws_config: Optional[AWSConfig] = None,
        athena_client: Any = None,
        s3_client: Any = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        query_timeout_sec: float = 30.0,
        poll_interval_sec: float = 1.0,
    ) -> None:
        self.config = aws_config or load_aws_config()
        self.database = _validate_identifier(self.config.athena_database, "database")
        self.table = _validate_identifier(self.config.athena_table, "table")
        self.output_location = self.config.resolved_athena_output_location
        if not self.config.s3_bucket or not self.output_location:
            raise ValueError(
                "AWS_S3_BUCKET and a configurable Athena output location "
                "(AWS_ATHENA_RESULTS_PREFIX or AWS_ATHENA_OUTPUT_LOCATION) are required."
            )

        self._athena = athena_client
        self._s3 = s3_client
        self._sleep = sleep_fn
        self.query_timeout_sec = query_timeout_sec
        self.poll_interval_sec = poll_interval_sec

    @property
    def athena(self) -> Any:
        if self._athena is None:
            session = create_boto3_session(self.config)
            self._athena = session.client("athena", region_name=self.config.region)
        return self._athena

    @property
    def s3(self) -> Any:
        if self._s3 is None:
            session = create_boto3_session(self.config)
            self._s3 = session.client("s3", region_name=self.config.region)
        return self._s3

    def _call_with_retry(self, fn: Callable[[], Any], max_attempts: int = 3) -> Any:
        last_exc: Optional[Exception] = None
        for attempt in range(1, max_attempts + 1):
            try:
                return fn()
            except ClientError as exc:
                code = str(exc.response.get("Error", {}).get("Code", ""))
                status = exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
                if code not in _TRANSIENT_CODES and status not in (429, 500, 502, 503, 504):
                    raise AWSStorageError(f"AWS API error ({code}): {exc}") from exc
                last_exc = exc
            except BotoCoreError as exc:
                last_exc = exc
            if attempt < max_attempts:
                self._sleep(0.5 * (2 ** (attempt - 1)))
        raise AWSStorageError(f"AWS operation failed after {max_attempts} attempts: {last_exc}") from last_exc

    def _execute_query(
        self,
        sql: str,
        parameters: Optional[List[str]] = None,
    ) -> List[List[Optional[str]]]:
        """Run a parameterized Athena SQL query and return rows (excluding header)."""
        start_kwargs: Dict[str, Any] = {
            "QueryString": sql,
            "QueryExecutionContext": {"Database": self.database},
            "ResultConfiguration": {"OutputLocation": self.output_location},
            "WorkGroup": self.config.athena_workgroup,
        }
        if parameters:
            start_kwargs["ExecutionParameters"] = [str(p) for p in parameters]

        start_resp = self._call_with_retry(lambda: self.athena.start_query_execution(**start_kwargs))
        execution_id = start_resp["QueryExecutionId"]

        deadline = time.monotonic() + self.query_timeout_sec
        while True:
            status_resp = self._call_with_retry(
                lambda: self.athena.get_query_execution(QueryExecutionId=execution_id)
            )
            status = status_resp["QueryExecution"]["Status"]
            state = status["State"]

            if state == "SUCCEEDED":
                break
            if state in ("FAILED", "CANCELLED"):
                reason = status.get("StateChangeReason", "Unknown Athena failure")
                raise AWSStorageError(f"Athena query {state}: {reason}")
            if time.monotonic() >= deadline:
                raise AWSStorageError(f"Athena query {execution_id} timed out after {self.query_timeout_sec}s.")
            self._sleep(self.poll_interval_sec)

        rows: List[List[Optional[str]]] = []
        next_token: Optional[str] = None
        is_first_page = True
        while True:
            page_kwargs: Dict[str, Any] = {"QueryExecutionId": execution_id}
            if next_token:
                page_kwargs["NextToken"] = next_token
            page = self._call_with_retry(lambda: self.athena.get_query_results(**page_kwargs))
            raw_rows = page.get("ResultSet", {}).get("Rows", [])
            start_idx = 1 if is_first_page and raw_rows else 0
            is_first_page = False

            for row in raw_rows[start_idx:]:
                values = [cell.get("VarCharValue") for cell in row.get("Data", [])]
                rows.append(values)

            next_token = page.get("NextToken")
            if not next_token:
                break

        return rows

    def save_record(self, record: Dict[str, Any]) -> str:
        """Idempotently persist a moderation JSON record in S3 results/ if missing."""
        s3_key = str(record.get("s3_key") or f"{self.config.s3_uploads_prefix}{record['filename']}")
        result_key = derive_result_key(
            s3_key,
            results_prefix=self.config.s3_results_prefix,
            uploads_prefix=self.config.s3_uploads_prefix,
        )
        record_id = str(record.get("id") or derive_record_id(self.config.s3_bucket, s3_key))
        payload = dict(record)
        payload["id"] = record_id
        payload["s3_key"] = s3_key

        try:
            self.s3.head_object(Bucket=self.config.s3_bucket, Key=result_key)
            return record_id
        except ClientError as exc:
            code = str(exc.response.get("Error", {}).get("Code", ""))
            if code not in ("NoSuchKey", "404", "NotFound"):
                raise AWSStorageError(f"Failed checking existing S3 result ({code}): {exc}") from exc

        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        try:
            self._call_with_retry(
                lambda: self.s3.put_object(
                    Bucket=self.config.s3_bucket,
                    Key=result_key,
                    Body=body,
                    ContentType="application/json",
                    IfNoneMatch="*",
                )
            )
        except AWSStorageError as exc:
            if "PreconditionFailed" not in str(exc) and "412" not in str(exc):
                raise
        return record_id

    def fetch_records(
        self,
        search_query: str = "",
        decisions: Optional[List[str]] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Query moderation history from Amazon Athena with parameterized filters."""
        if decisions is not None and len(decisions) == 0:
            return []

        clauses: List[str] = []
        params: List[str] = []

        if search_query and search_query.strip():
            clauses.append("LOWER(COALESCE(filename, regexp_extract(image, '([^/]+)$', 1), '')) LIKE ?")
            params.append(f"%{search_query.strip().lower()}%")

        if decisions:
            allowed_decisions = [d for d in decisions if d in ("SAFE", "FLAGGED", "REVIEW")]
            if not allowed_decisions:
                return []
            placeholders = ", ".join("?" for _ in allowed_decisions)
            clauses.append(f"UPPER(COALESCE(decision, status, 'REVIEW')) IN ({placeholders})")
            params.extend(allowed_decisions)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = f"LIMIT {int(limit)}" if limit is not None and int(limit) > 0 else ""

        # Backward-compatible COALESCE / TRY projection supports both existing 6-column
        # moderation_results records (image, bucket, status, moderation_labels, ...) and
        # new dual-compatible Lambda JSON records.
        sql = (
            f"SELECT "
            f"COALESCE(id, image) AS id, "
            f"COALESCE(filename, regexp_extract(image, '([^/]+)$', 1)) AS filename, "
            f"COALESCE(s3_key, image) AS s3_key, "
            f"COALESCE(predicted_label, '') AS predicted_label, "
            f"COALESCE(confidence, 0.0) AS confidence, "
            f"all_scores, "
            f"COALESCE(decision, status, 'REVIEW') AS decision, "
            f"COALESCE(processing_time_ms, 0.0) AS processing_time_ms, "
            f"COALESCE(explanation, '') AS explanation, "
            f"COALESCE(limitations_note, '') AS limitations_note, "
            f"COALESCE(model_id, concat('aws-rekognition:', COALESCE(moderation_model_version, 'DetectModerationLabels'))) AS model_id, "
            f"COALESCE(processing_mode, 'aws') AS processing_mode, "
            f"width, height, mode, "
            f"COALESCE(timestamp, processed_at, '') AS timestamp, "
            f"TRY(json_format(CAST(rekognition_labels AS JSON))) AS rekognition_labels_json, "
            f"TRY(json_format(CAST(moderation_labels AS JSON))) AS moderation_labels_json "
            f"FROM {self.database}.{self.table} "
            f"{where_sql} "
            f"ORDER BY COALESCE(timestamp, processed_at, '') DESC {limit_sql}"
        ).strip()

        raw_rows = self._execute_query(sql, parameters=params or None)
        records: List[Dict[str, Any]] = []
        for row in raw_rows:
            padded = row + [None] * max(0, 18 - len(row))
            parsed_rek = _parse_labels_json(padded[16]) or _parse_labels_json(padded[17])
            parsed_scores = _parse_athena_map_or_json(padded[5])
            if not parsed_scores and parsed_rek:
                for lbl in parsed_rek:
                    name = lbl["name"]
                    if name not in parsed_scores or lbl["confidence"] > parsed_scores[name]:
                        parsed_scores[name] = lbl["confidence"]

            predicted_label = padded[3] or ""
            confidence = _to_float(padded[4], 0.0)
            if not predicted_label:
                if parsed_rek:
                    top_lbl = max(parsed_rek, key=lambda x: x["confidence"])
                    predicted_label = top_lbl["name"]
                    confidence = top_lbl["confidence"]
                else:
                    predicted_label = "safe_normal"

            records.append(
                {
                    "id": padded[0],
                    "filename": padded[1] or "",
                    "s3_key": padded[2] or "",
                    "local_image_path": None,
                    "predicted_label": predicted_label,
                    "confidence": confidence,
                    "all_scores": parsed_scores,
                    "rekognition_labels": parsed_rek,
                    "decision": _normalize_legacy_decision(padded[6]),
                    "processing_time_ms": _to_float(padded[7], 0.0),
                    "explanation": padded[8] or (
                        "Legacy Athena record loaded from existing moderation_results schema."
                    ),
                    "limitations_note": padded[9] or REKOGNITION_LIMITATIONS_NOTE,
                    "model_id": padded[10] or "aws-rekognition",
                    "processing_mode": padded[11] or "aws",
                    "width": _to_optional_int(padded[12]),
                    "height": _to_optional_int(padded[13]),
                    "mode": padded[14],
                    "timestamp": padded[15] or "",
                }
            )
        return records

    def get_summary_metrics(self) -> Dict[str, Any]:
        """Compute KPI counts and averages using a backward-compatible Athena SQL query."""
        sql = (
            f"SELECT "
            f"COUNT(*) AS total, "
            f"COALESCE(SUM(CASE WHEN UPPER(COALESCE(decision, status, '')) IN ('SAFE', 'CLEAN', 'APPROVED', 'NORMAL', 'OK') THEN 1 ELSE 0 END), 0) AS safe_count, "
            f"COALESCE(SUM(CASE WHEN UPPER(COALESCE(decision, status, '')) IN ('FLAGGED', 'UNSAFE', 'BLOCKED', 'REJECTED') THEN 1 ELSE 0 END), 0) AS flagged_count, "
            f"COALESCE(SUM(CASE WHEN UPPER(COALESCE(decision, status, 'REVIEW')) NOT IN ('SAFE', 'CLEAN', 'APPROVED', 'NORMAL', 'OK', 'FLAGGED', 'UNSAFE', 'BLOCKED', 'REJECTED') THEN 1 ELSE 0 END), 0) AS review_count, "
            f"COALESCE(AVG(confidence), 0.0) AS avg_confidence, "
            f"COALESCE(AVG(processing_time_ms), 0.0) AS avg_processing_time_ms "
            f"FROM {self.database}.{self.table}"
        )
        rows = self._execute_query(sql)
        if not rows:
            return {
                "total": 0,
                "safe": 0,
                "flagged": 0,
                "review": 0,
                "avg_confidence": 0.0,
                "avg_processing_time_ms": 0.0,
            }
        row = rows[0] + ["0"] * max(0, 6 - len(rows[0]))
        return {
            "total": int(_to_float(row[0], 0.0)),
            "safe": int(_to_float(row[1], 0.0)),
            "flagged": int(_to_float(row[2], 0.0)),
            "review": int(_to_float(row[3], 0.0)),
            "avg_confidence": _to_float(row[4], 0.0),
            "avg_processing_time_ms": _to_float(row[5], 0.0),
        }

    def _delete_s3_prefix(self, prefix: str) -> int:
        deleted = 0
        continuation: Optional[str] = None
        while True:
            list_kwargs: Dict[str, Any] = {
                "Bucket": self.config.s3_bucket,
                "Prefix": prefix,
            }
            if continuation:
                list_kwargs["ContinuationToken"] = continuation
            resp = self._call_with_retry(lambda: self.s3.list_objects_v2(**list_kwargs))
            keys = [{"Key": obj["Key"]} for obj in resp.get("Contents", []) if obj.get("Key")]
            if keys:
                self._call_with_retry(
                    lambda: self.s3.delete_objects(
                        Bucket=self.config.s3_bucket,
                        Delete={"Objects": keys, "Quiet": True},
                    )
                )
                deleted += len(keys)
            if not resp.get("IsTruncated"):
                break
            continuation = resp.get("NextContinuationToken")
        return deleted

    def clear_all_records(
        self,
        clear_test_images: bool = False,
        test_data_dir: Path = TEST_DATA_DIR,
    ) -> Tuple[int, int]:
        """Delete JSON records under s3_results_prefix (and optionally s3_uploads_prefix)."""
        del test_data_dir  # Unused in AWS mode; S3 prefixes isolate stored objects
        deleted_results = self._delete_s3_prefix(self.config.s3_results_prefix)
        deleted_images = (
            self._delete_s3_prefix(self.config.s3_uploads_prefix)
            if clear_test_images
            else 0
        )
        return deleted_results, deleted_images
