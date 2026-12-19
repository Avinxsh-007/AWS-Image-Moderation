"""Offline unit tests for the AWS Lambda Rekognition moderation handler."""

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

pytest.importorskip("botocore", reason="Optional AWS SDK (boto3/botocore) not installed")
from botocore.exceptions import ClientError

from aws_lambda.handler import (
    derive_result_key,
    lambda_handler,
    parse_s3_event,
)
from aws_lambda.rekognition_policy import (
    DECISION_FLAGGED,
    DECISION_REVIEW,
    DECISION_SAFE,
    RekognitionThresholds,
    evaluate_rekognition_labels,
)


def _client_error(code: str, operation: str = "TestOp", http_status: int = 400) -> ClientError:
    return ClientError(
        error_response={
            "Error": {"Code": code, "Message": f"Mock {code}"},
            "ResponseMetadata": {"HTTPStatusCode": http_status},
        },
        operation_name=operation,
    )


def _make_s3_event(
    bucket: str = "demo-bucket",
    key: str = "uploads/20261216_photo+1.png",
    etag: str = "abc123",
    event_name: str = "ObjectCreated:Put",
) -> Dict[str, Any]:
    return {
        "Records": [
            {
                "eventName": event_name,
                "s3": {
                    "bucket": {"name": bucket},
                    "object": {"key": key, "eTag": etag},
                },
            }
        ]
    }


class FakeS3Client:
    """In-memory mock S3 client simulating head_object and put_object."""

    def __init__(self, initial_objects: Dict[str, Dict[str, Any]] | None = None) -> None:
        self.objects: Dict[str, Dict[str, Any]] = dict(initial_objects or {})
        self.put_calls: List[Dict[str, Any]] = []
        self.head_calls: List[str] = []

    def head_object(self, Bucket: str, Key: str) -> Dict[str, Any]:
        self.head_calls.append(Key)
        if Key not in self.objects:
            raise _client_error("NoSuchKey", "HeadObject", 404)
        return self.objects[Key]

    def put_object(self, **kwargs: Any) -> Dict[str, Any]:
        key = kwargs["Key"]
        if kwargs.get("IfNoneMatch") == "*" and key in self.objects:
            raise _client_error("PreconditionFailed", "PutObject", 412)
        self.put_calls.append(kwargs)
        self.objects[key] = {"Body": kwargs["Body"], "Metadata": {}}
        return {"ETag": '"saved-etag"'}


class FakeRekognitionClient:
    """In-memory mock Rekognition client supporting queued responses/errors."""

    def __init__(self, outcomes: List[Any]) -> None:
        self.outcomes = list(outcomes)
        self.calls: List[Dict[str, Any]] = []

    def detect_moderation_labels(self, **kwargs: Any) -> Dict[str, Any]:
        self.calls.append(kwargs)
        next_item = self.outcomes.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


def test_lambda_package_is_isolated_from_local_ai_and_sqlite() -> None:
    aws_lambda_dir = Path(__file__).resolve().parent.parent / "aws_lambda"
    for py_file in aws_lambda_dir.glob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        assert "import torch" not in src
        assert "transformers" not in src
        assert "sqlite3" not in src
        assert "database.sqlite_store" not in src


def test_rekognition_policy_decisions_and_thresholds() -> None:
    thresholds = RekognitionThresholds(
        safe_threshold=0.75,
        flag_threshold=0.65,
        review_floor=0.25,
        min_rekognition_confidence=25.0,
    )

    safe_res = evaluate_rekognition_labels([], thresholds=thresholds)
    assert safe_res["decision"] == DECISION_SAFE
    assert safe_res["predicted_label"] == "safe_normal"
    assert safe_res["confidence"] is None
    assert "safe_normal" not in safe_res["all_scores"]
    assert safe_res["rekognition_labels"] == []

    flagged_res = evaluate_rekognition_labels(
        [{"Name": "Explicit Nudity", "ParentName": "", "Confidence": 88.5}],
        thresholds=thresholds,
    )
    assert flagged_res["decision"] == DECISION_FLAGGED
    assert flagged_res["predicted_label"] == "Explicit Nudity"
    assert flagged_res["confidence"] == pytest.approx(0.885, abs=1e-4)

    review_res = evaluate_rekognition_labels(
        [{"Name": "Violence", "ParentName": "", "Confidence": 48.0}],
        thresholds=thresholds,
    )
    assert review_res["decision"] == DECISION_REVIEW
    assert review_res["predicted_label"] == "Violence"

    # Coarse MinConfidence (e.g. 80%) cannot satisfy safe_threshold=0.75 when empty
    coarse_res = evaluate_rekognition_labels([], thresholds=thresholds, min_confidence_used=80.0)
    assert coarse_res["decision"] == DECISION_REVIEW


def test_handler_processes_safe_image_and_writes_athena_json() -> None:
    s3 = FakeS3Client(
        {
            "uploads/20261216_photo 1.png": {
                "Metadata": {
                    "safe-threshold": "0.70",
                    "flag-threshold": "0.60",
                    "image-width": "640",
                    "image-height": "480",
                    "image-mode": "RGB",
                    "original-filename": "holiday_photo.webp",
                }
            }
        }
    )
    rek = FakeRekognitionClient(
        [{"ModerationLabels": [], "ModerationModelVersion": "7.0"}]
    )

    resp = lambda_handler(
        _make_s3_event(key="uploads/20261216_photo+1.png"),
        s3_client=s3,
        rekognition_client=rek,
        sleep_fn=lambda _: None,
    )

    assert resp["statusCode"] == 200
    assert resp["processed"] == 1
    assert resp["duplicates_skipped"] == 0
    assert resp["errors"] == []

    assert len(s3.put_calls) == 1
    saved_key = s3.put_calls[0]["Key"]
    assert saved_key == derive_result_key("uploads/20261216_photo 1.png")

    raw_json = s3.put_calls[0]["Body"].decode("utf-8")
    assert "\n" not in raw_json  # Required single-line JSON for Athena JsonSerDe
    record = json.loads(raw_json)
    assert record["filename"] == "20261216_photo 1.png"
    assert record["s3_key"] == "uploads/20261216_photo 1.png"
    assert record["decision"] == DECISION_SAFE
    assert record["predicted_label"] == "safe_normal"
    assert record["model_id"] == "aws-rekognition:7.0"
    assert record["width"] == 640
    assert record["height"] == 480
    assert record["mode"] == "RGB"
    assert record["confidence"] is None
    assert record["processing_time_ms"] >= 0.0
    # Dual-compatible fields for existing moderation_results Athena schema + unified dashboard
    assert record["image"] == "uploads/20261216_photo 1.png"
    assert record["bucket"] == "demo-bucket"
    assert record["status"] == DECISION_SAFE
    assert record["moderation_labels"] == []
    assert record["rekognition_labels"] == []
    assert record["moderation_model_version"] == "7.0"
    assert record["processed_at"] == record["timestamp"]
    assert record["processing_mode"] == "aws"
    assert record["original_filename"] == "holiday_photo.webp"


def test_duplicate_s3_event_does_not_create_duplicate_record_or_call_rekognition() -> None:
    s3_key = "uploads/20261216_dup.jpg"
    result_key = derive_result_key(s3_key)
    s3 = FakeS3Client(
        {
            s3_key: {"Metadata": {}},
            result_key: {"Body": b'{"decision":"SAFE"}', "Metadata": {}},
        }
    )
    rek = FakeRekognitionClient([])

    resp = lambda_handler(
        _make_s3_event(key=s3_key),
        s3_client=s3,
        rekognition_client=rek,
        sleep_fn=lambda _: None,
    )

    assert resp["statusCode"] == 200
    assert resp["processed"] == 0
    assert resp["duplicates_skipped"] == 1
    assert len(rek.calls) == 0
    assert len(s3.put_calls) == 0


def test_missing_s3_image_returns_207_without_crashing() -> None:
    s3 = FakeS3Client({})
    rek = FakeRekognitionClient([])

    resp = lambda_handler(
        _make_s3_event(key="uploads/missing_file.png"),
        s3_client=s3,
        rekognition_client=rek,
        sleep_fn=lambda _: None,
    )

    assert resp["statusCode"] == 207
    assert resp["processed"] == 0
    assert len(resp["errors"]) == 1
    assert resp["errors"][0]["error_type"] == "MissingS3Image"
    assert len(rek.calls) == 0


@pytest.mark.parametrize(
    "bad_event",
    [
        "not-a-dict",
        {},
        {"Records": []},
        {"Records": [{"eventName": "ObjectRemoved:Delete", "s3": {"bucket": {"name": "b"}, "object": {"key": "uploads/a.png"}}}]},
        {"Records": [{"eventName": "ObjectCreated:Put", "s3": {"bucket": {"name": "b"}, "object": {"key": "results/a.json"}}}]},
        {"Records": [{"eventName": "ObjectCreated:Put", "s3": {"bucket": {"name": "b"}, "object": {"key": "uploads/notes.txt"}}}]},
        {"Records": [{"eventName": "ObjectCreated:Put", "s3": {"bucket": {"name": "b"}, "object": {"key": "uploads/photo.webp"}}}]},
    ],
)
def test_invalid_s3_events_return_400(bad_event: Any) -> None:
    resp = lambda_handler(
        bad_event,
        s3_client=FakeS3Client(),
        rekognition_client=FakeRekognitionClient([]),
        sleep_fn=lambda _: None,
    )
    assert resp["statusCode"] == 400
    assert resp["errors"][0]["error_type"] == "InvalidS3Event"


def test_transient_throttling_retries_and_succeeds_while_permanent_error_fails_fast() -> None:
    # Transient ThrottlingException recovers on retry 2
    s3 = FakeS3Client({"uploads/retry.png": {"Metadata": {}}})
    rek = FakeRekognitionClient(
        [
            _client_error("ThrottlingException", "DetectModerationLabels", 429),
            {
                "ModerationLabels": [{"Name": "Graphic Violence", "ParentName": "Violence", "Confidence": 82.0}],
                "ModerationModelVersion": "7.0",
            },
        ]
    )
    sleep_delays: List[float] = []
    resp = lambda_handler(
        _make_s3_event(key="uploads/retry.png"),
        s3_client=s3,
        rekognition_client=rek,
        sleep_fn=sleep_delays.append,
    )
    assert resp["statusCode"] == 200
    assert resp["processed"] == 1
    assert resp["results"][0]["decision"] == DECISION_FLAGGED
    assert len(rek.calls) == 2
    assert len(sleep_delays) == 1

    # Permanent InvalidImageFormatException fails without retrying
    s3_perm = FakeS3Client({"uploads/bad.png": {"Metadata": {}}})
    rek_perm = FakeRekognitionClient(
        [_client_error("InvalidImageFormatException", "DetectModerationLabels", 400)]
    )
    resp_perm = lambda_handler(
        _make_s3_event(key="uploads/bad.png"),
        s3_client=s3_perm,
        rekognition_client=rek_perm,
        sleep_fn=lambda _: None,
    )
    assert resp_perm["statusCode"] == 207
    assert resp_perm["errors"][0]["error_type"] == "PermanentModerationError"
    assert len(rek_perm.calls) == 1

    # Exhausted transient errors raise so Lambda async retry / DLQ can handle it
    s3_exhaust = FakeS3Client({"uploads/down.png": {"Metadata": {}}})
    rek_exhaust = FakeRekognitionClient(
        [
            _client_error("ServiceUnavailableException", "DetectModerationLabels", 503),
            _client_error("ServiceUnavailableException", "DetectModerationLabels", 503),
            _client_error("ServiceUnavailableException", "DetectModerationLabels", 503),
        ]
    )
    with pytest.raises(RuntimeError, match="failed after 3 attempt"):
        lambda_handler(
            _make_s3_event(key="uploads/down.png"),
            s3_client=s3_exhaust,
            rekognition_client=rek_exhaust,
            sleep_fn=lambda _: None,
        )


def test_parse_s3_event_decodes_url_encoded_keys() -> None:
    parsed = parse_s3_event(_make_s3_event(key="uploads/folder/my+photo+%281%29.jpeg"))
    assert parsed == [("demo-bucket", "uploads/folder/my photo (1).jpeg", "abc123")]
