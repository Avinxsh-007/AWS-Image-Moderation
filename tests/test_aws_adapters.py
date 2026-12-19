"""Offline mocked tests for AthenaHistoryStore and AWSModerationService."""

import io
import json
from typing import Any, Dict, List

import pytest

pytest.importorskip("botocore", reason="Optional AWS SDK (boto3/botocore) not installed")
from botocore.exceptions import ClientError
from PIL import Image

from aws_lambda.handler import derive_result_key
from database.athena_store import AWSStorageError, AthenaHistoryStore
from services.aws_moderation_service import (
    AWSModerationError,
    AWSModerationService,
    AWSModerationTimeoutError,
)
import services.aws_moderation_service as aws_mod_module
from services.decision_engine import ModerationThresholds
from services.interfaces import HistoryStoreProtocol, ModerationServiceProtocol
from tests.conftest import make_harmless_image_bytes
from utils.aws_config import AWSConfig
from utils.exceptions import UnsupportedImageFormatError


def _client_error(code: str, op: str = "MockOp", http_status: int = 400) -> ClientError:
    return ClientError(
        error_response={
            "Error": {"Code": code, "Message": f"Mock {code}"},
            "ResponseMetadata": {"HTTPStatusCode": http_status},
        },
        operation_name=op,
    )


class FakeS3Body:
    def __init__(self, payload: bytes) -> None:
        self._buf = io.BytesIO(payload)

    def read(self) -> bytes:
        return self._buf.read()


class MockS3AdapterClient:
    """In-memory S3 mock supporting uploads, async Lambda result appearance, and prefix delete."""

    def __init__(self, auto_lambda_payload: Dict[str, Any] | None = None, appear_on_poll: int = 2) -> None:
        self.objects: Dict[str, bytes] = {}
        self.put_calls: List[Dict[str, Any]] = []
        self.deleted_keys: List[str] = []
        self.auto_lambda_payload = auto_lambda_payload
        self.appear_on_poll = appear_on_poll
        self.get_attempts: Dict[str, int] = {}

    def head_object(self, Bucket: str, Key: str) -> Dict[str, Any]:
        if Key not in self.objects:
            raise _client_error("NoSuchKey", "HeadObject", 404)
        return {"ContentLength": len(self.objects[Key])}

    def put_object(self, **kwargs: Any) -> Dict[str, Any]:
        key = kwargs["Key"]
        if kwargs.get("IfNoneMatch") == "*" and key in self.objects:
            raise _client_error("PreconditionFailed", "PutObject", 412)
        self.put_calls.append(kwargs)
        self.objects[key] = kwargs["Body"]
        return {"ETag": '"mock-etag"'}

    def get_object(self, Bucket: str, Key: str) -> Dict[str, Any]:
        count = self.get_attempts.get(Key, 0) + 1
        self.get_attempts[Key] = count
        if (
            Key not in self.objects
            and self.auto_lambda_payload is not None
            and Key.startswith("results/")
            and count >= self.appear_on_poll
        ):
            self.objects[Key] = json.dumps(self.auto_lambda_payload).encode("utf-8")

        if Key not in self.objects:
            raise _client_error("NoSuchKey", "GetObject", 404)
        return {"Body": FakeS3Body(self.objects[Key])}

    def list_objects_v2(self, Bucket: str, Prefix: str, **kwargs: Any) -> Dict[str, Any]:
        matching = [{"Key": k} for k in sorted(self.objects) if k.startswith(Prefix)]
        return {"Contents": matching, "IsTruncated": False}

    def delete_objects(self, Bucket: str, Delete: Dict[str, Any]) -> Dict[str, Any]:
        for obj in Delete.get("Objects", []):
            key = obj["Key"]
            self.objects.pop(key, None)
            self.deleted_keys.append(key)
        return {"Deleted": Delete.get("Objects", [])}


class MockAthenaClient:
    """In-memory Athena mock capturing parameterized queries and returning paginated pages."""

    def __init__(
        self,
        statuses: List[str] | None = None,
        pages: List[Dict[str, Any]] | None = None,
        fail_reason: str = "Syntax error",
    ) -> None:
        self.statuses = list(statuses or ["QUEUED", "RUNNING", "SUCCEEDED"])
        self.pages = list(pages or [{"ResultSet": {"Rows": []}}])
        self.fail_reason = fail_reason
        self.started_queries: List[Dict[str, Any]] = []

    def start_query_execution(self, **kwargs: Any) -> Dict[str, Any]:
        self.started_queries.append(kwargs)
        return {"QueryExecutionId": "exec-12345"}

    def get_query_execution(self, QueryExecutionId: str) -> Dict[str, Any]:
        state = self.statuses.pop(0) if self.statuses else "SUCCEEDED"
        status: Dict[str, Any] = {"State": state}
        if state in ("FAILED", "CANCELLED"):
            status["StateChangeReason"] = self.fail_reason
        return {"QueryExecution": {"Status": status}}

    def get_query_results(self, QueryExecutionId: str, NextToken: str | None = None) -> Dict[str, Any]:
        idx = 0 if NextToken is None else int(NextToken)
        return self.pages[idx]


def _aws_cfg() -> AWSConfig:
    return AWSConfig(
        backend="aws",
        region="us-east-1",
        s3_bucket="test-moderation-bucket",
        s3_uploads_prefix="uploads/",
        s3_results_prefix="results/",
        athena_results_prefix="athena-queries/",
        athena_database="image_moderation_db",
        athena_table="moderation_records",
        athena_workgroup="moderation-wg",
    )


def test_aws_adapters_satisfy_backend_protocols() -> None:
    cfg = _aws_cfg()
    store = AthenaHistoryStore(cfg, athena_client=MockAthenaClient(), s3_client=MockS3AdapterClient())
    service = AWSModerationService(cfg, s3_client=MockS3AdapterClient())

    assert isinstance(store, HistoryStoreProtocol)
    assert isinstance(service, ModerationServiceProtocol)


def test_athena_store_parameterized_queries_and_pagination() -> None:
    cfg = _aws_cfg()
    pages = [
        {
            "ResultSet": {
                "Rows": [
                    {"Data": [{"VarCharValue": "id"}, {"VarCharValue": "filename"}]},
                    {
                        "Data": [
                            {"VarCharValue": "rec-1"},
                            {"VarCharValue": "beach.png"},
                            {"VarCharValue": "uploads/2026_beach.png"},
                            {"VarCharValue": "safe_normal"},
                            {"VarCharValue": "0.96"},
                            {"VarCharValue": "{safe_normal=0.96, Explicit Nudity=0.04}"},
                            {"VarCharValue": "SAFE"},
                            {"VarCharValue": "320.5"},
                            {"VarCharValue": "SAFE explanation"},
                            {"VarCharValue": "Custom Rekognition note."},
                            {"VarCharValue": "aws-rekognition:7.0"},
                            {"VarCharValue": "aws"},
                            {"VarCharValue": "800"},
                            {"VarCharValue": "600"},
                            {"VarCharValue": "RGB"},
                            {"VarCharValue": "2026-12-16 13:30:00"},
                            {"VarCharValue": "[]"},
                            {"VarCharValue": "[]"},
                        ]
                    },
                ]
            },
            "NextToken": "1",
        },
        {
            "ResultSet": {
                "Rows": [
                    {
                        "Data": [
                            {"VarCharValue": "rec-2"},
                            {"VarCharValue": "alert.jpg"},
                            {"VarCharValue": "uploads/2026_alert.jpg"},
                            {"VarCharValue": "Violence"},
                            {"VarCharValue": "0.85"},
                            {"VarCharValue": '{"Violence": 0.85, "safe_normal": 0.15}'},
                            {"VarCharValue": "FLAGGED"},
                            {"VarCharValue": "410.0"},
                            {"VarCharValue": "FLAGGED explanation"},
                            {"VarCharValue": ""},
                            {"VarCharValue": "aws-rekognition:7.0"},
                            {"VarCharValue": "aws"},
                            {"VarCharValue": ""},
                            {"VarCharValue": ""},
                            {"VarCharValue": ""},
                            {"VarCharValue": "2026-12-16 13:31:00"},
                            {"VarCharValue": '[{"name":"Violence","parent_name":"","confidence":0.85,"raw_confidence":85.0}]'},
                            {"VarCharValue": '[{"Name":"Violence","ParentName":"","Confidence":85.0}]'},
                        ]
                    }
                ]
            }
        },
    ]
    athena = MockAthenaClient(pages=pages)
    store = AthenaHistoryStore(
        cfg,
        athena_client=athena,
        s3_client=MockS3AdapterClient(),
        sleep_fn=lambda _: None,
    )

    records = store.fetch_records(search_query="beach'; DROP TABLE x; --", decisions=["SAFE", "FLAGGED"], limit=20)
    assert len(records) == 2
    assert records[0]["all_scores"] == {"safe_normal": 0.96, "Explicit Nudity": 0.04}
    assert records[0]["limitations_note"] == "Custom Rekognition note."
    assert records[0]["width"] == 800
    assert records[0]["processing_mode"] == "aws"
    assert records[0]["rekognition_labels"] == []
    assert records[1]["all_scores"] == {"Violence": 0.85, "safe_normal": 0.15}
    assert "Amazon Rekognition" in records[1]["limitations_note"]
    assert records[1]["width"] is None
    assert records[1]["rekognition_labels"][0]["name"] == "Violence"
    assert records[1]["rekognition_labels"][0]["raw_confidence"] == pytest.approx(85.0)

    # Ensure user input was passed in ExecutionParameters, not interpolated into QueryString
    started = athena.started_queries[0]
    assert "DROP TABLE" not in started["QueryString"]
    assert "LOWER(COALESCE(filename, regexp_extract(image, '([^/]+)$', 1), '')) LIKE ?" in started["QueryString"]
    assert "UPPER(COALESCE(decision, status, 'REVIEW')) IN (?, ?)" in started["QueryString"]
    assert started["ExecutionParameters"] == ["%beach'; drop table x; --%", "SAFE", "FLAGGED"]
    assert started["ResultConfiguration"]["OutputLocation"] == "s3://test-moderation-bucket/athena-queries/"
    assert started["WorkGroup"] == "moderation-wg"


def test_athena_store_parses_legacy_six_column_records() -> None:
    cfg = _aws_cfg()
    pages = [
        {
            "ResultSet": {
                "Rows": [
                    {"Data": [{"VarCharValue": "id"}]},
                    {
                        "Data": [
                            {"VarCharValue": "uploads/legacy_flagged.jpg"},
                            {"VarCharValue": "legacy_flagged.jpg"},
                            {"VarCharValue": "uploads/legacy_flagged.jpg"},
                            {"VarCharValue": ""},
                            {"VarCharValue": "0.0"},
                            {"VarCharValue": ""},
                            {"VarCharValue": "UNSAFE"},
                            {"VarCharValue": "0.0"},
                            {"VarCharValue": ""},
                            {"VarCharValue": ""},
                            {"VarCharValue": "aws-rekognition:7.0"},
                            {"VarCharValue": "aws"},
                            {"VarCharValue": ""},
                            {"VarCharValue": ""},
                            {"VarCharValue": ""},
                            {"VarCharValue": "2026-12-10 10:00:00"},
                            {"VarCharValue": ""},
                            {"VarCharValue": '[{"Name": "Violence", "ParentName": "", "Confidence": 77.5}]'},
                        ]
                    },
                    {
                        "Data": [
                            {"VarCharValue": "uploads/legacy_clean.png"},
                            {"VarCharValue": "legacy_clean.png"},
                            {"VarCharValue": "uploads/legacy_clean.png"},
                            {"VarCharValue": ""},
                            {"VarCharValue": "0.0"},
                            {"VarCharValue": ""},
                            {"VarCharValue": "CLEAN"},
                            {"VarCharValue": "0.0"},
                            {"VarCharValue": ""},
                            {"VarCharValue": ""},
                            {"VarCharValue": "aws-rekognition:7.0"},
                            {"VarCharValue": "aws"},
                            {"VarCharValue": ""},
                            {"VarCharValue": ""},
                            {"VarCharValue": ""},
                            {"VarCharValue": "2026-12-10 09:00:00"},
                            {"VarCharValue": ""},
                            {"VarCharValue": "[]"},
                        ]
                    },
                ]
            }
        }
    ]
    store = AthenaHistoryStore(
        cfg,
        athena_client=MockAthenaClient(pages=pages),
        s3_client=MockS3AdapterClient(),
        sleep_fn=lambda _: None,
    )
    records = store.fetch_records()
    assert len(records) == 2

    flagged, clean = records
    assert flagged["decision"] == "FLAGGED"
    assert flagged["predicted_label"] == "Violence"
    assert flagged["confidence"] == pytest.approx(0.775, abs=1e-4)
    assert flagged["all_scores"] == {"Violence": 0.775}
    assert flagged["rekognition_labels"][0]["raw_confidence"] == pytest.approx(77.5)
    assert "Legacy Athena record" in flagged["explanation"]

    assert clean["decision"] == "SAFE"
    assert clean["predicted_label"] == "safe_normal"
    assert clean["rekognition_labels"] == []
    assert clean["all_scores"] == {}


def test_athena_store_summary_metrics_and_error_handling() -> None:
    cfg = _aws_cfg()
    athena_ok = MockAthenaClient(
        pages=[
            {
                "ResultSet": {
                    "Rows": [
                        {"Data": [{"VarCharValue": "total"}]},
                        {
                            "Data": [
                                {"VarCharValue": "5"},
                                {"VarCharValue": "3"},
                                {"VarCharValue": "1"},
                                {"VarCharValue": "1"},
                                {"VarCharValue": "0.84"},
                                {"VarCharValue": "355.2"},
                            ]
                        },
                    ]
                }
            }
        ]
    )
    store = AthenaHistoryStore(cfg, athena_client=athena_ok, s3_client=MockS3AdapterClient(), sleep_fn=lambda _: None)
    summary = store.get_summary_metrics()
    assert summary == {
        "total": 5,
        "safe": 3,
        "flagged": 1,
        "review": 1,
        "avg_confidence": 0.84,
        "avg_processing_time_ms": 355.2,
    }

    athena_fail = MockAthenaClient(statuses=["RUNNING", "FAILED"], fail_reason="Table not found")
    bad_store = AthenaHistoryStore(cfg, athena_client=athena_fail, s3_client=MockS3AdapterClient(), sleep_fn=lambda _: None)
    with pytest.raises(AWSStorageError, match="Athena query FAILED"):
        bad_store.get_summary_metrics()

    with pytest.raises(ValueError, match="Unsafe Athena database"):
        AthenaHistoryStore(
            AWSConfig(backend="aws", s3_bucket="b", athena_database="bad;db"),
            athena_client=athena_ok,
            s3_client=MockS3AdapterClient(),
        )


def test_athena_store_idempotent_save_and_scoped_prefix_clear() -> None:
    cfg = _aws_cfg()
    s3 = MockS3AdapterClient()
    s3.objects["athena-queries/keep.csv"] = b"keep"
    store = AthenaHistoryStore(cfg, athena_client=MockAthenaClient(), s3_client=s3, sleep_fn=lambda _: None)

    rec = {
        "filename": "photo.png",
        "s3_key": "uploads/photo.png",
        "predicted_label": "safe_normal",
        "confidence": 0.99,
        "all_scores": {"safe_normal": 0.99},
        "decision": "SAFE",
        "processing_time_ms": 200.0,
        "explanation": "SAFE",
        "timestamp": "2026-12-16 13:30:00",
    }
    first_id = store.save_record(rec)
    second_id = store.save_record(rec)
    assert first_id == second_id
    assert len(s3.put_calls) == 1  # Duplicate save skipped cleanly

    s3.objects["uploads/photo.png"] = b"img"
    deleted_res, deleted_img = store.clear_all_records(clear_test_images=False)
    assert deleted_res == 1
    assert deleted_img == 0
    assert "uploads/photo.png" in s3.objects
    assert "athena-queries/keep.csv" in s3.objects

    deleted_res2, deleted_img2 = store.clear_all_records(clear_test_images=True)
    assert deleted_res2 == 0
    assert deleted_img2 == 1
    assert "athena-queries/keep.csv" in s3.objects


def test_aws_moderation_service_uploads_polls_async_lambda_and_validates() -> None:
    cfg = _aws_cfg()
    raw_png = make_harmless_image_bytes("PNG", "RGB")
    lambda_verdict = {
        "id": "abc123",
        "filename": "sample.png",
        "predicted_label": "safe_normal",
        "confidence": 0.98,
        "all_scores": {"safe_normal": 0.98},
        "decision": "SAFE",
        "processing_time_ms": 290.0,
        "explanation": "SAFE: Rekognition detected no moderation labels.",
        "model_id": "aws-rekognition:7.0",
        "timestamp": "2026-12-16 13:35:00",
    }
    s3 = MockS3AdapterClient(auto_lambda_payload=lambda_verdict, appear_on_poll=3)
    service = AWSModerationService(
        cfg,
        thresholds=ModerationThresholds(safe_threshold=0.80, flag_threshold=0.65),
        s3_client=s3,
        sleep_fn=lambda _: None,
        poll_timeout_sec=5.0,
        poll_interval_sec=0.01,
    )

    record = service.analyze_and_save(raw_bytes=raw_png, original_filename="sample.png")
    assert record["decision"] == "SAFE"
    assert record["s3_key"].startswith("uploads/")
    assert record["width"] == 256 and record["height"] == 256
    assert record["local_image_path"] is None

    # Uploaded image and Lambda JSON result use separate prefixes
    uploaded_key = s3.put_calls[0]["Key"]
    expected_result_key = derive_result_key(uploaded_key, "results/", "uploads/")
    assert uploaded_key.startswith("uploads/")
    assert expected_result_key.startswith("results/")
    assert s3.put_calls[0]["Metadata"]["safe-threshold"] == "0.8000"
    assert s3.put_calls[0]["Metadata"]["image-width"] == "256"
    assert s3.put_calls[0]["Metadata"]["image-height"] == "256"
    assert s3.put_calls[0]["Metadata"]["image-mode"] == "RGB"
    assert service.fetch_image_bytes(uploaded_key) == raw_png

    # Invalid image fails locally before any S3 upload
    before_puts = len(s3.put_calls)
    with pytest.raises(Exception):
        service.analyze_and_save(raw_bytes=b"not-an-image", original_filename="bad.png")
    assert len(s3.put_calls) == before_puts


def test_aws_moderation_service_converts_webp_and_enforces_rekognition_limits(monkeypatch) -> None:
    cfg = _aws_cfg()
    raw_webp = make_harmless_image_bytes("WEBP", "RGB")
    lambda_verdict = {
        "decision": "SAFE",
        "predicted_label": "safe_normal",
        "confidence": 0.0,
        "all_scores": {},
        "rekognition_labels": [],
        "processing_time_ms": 180.0,
        "explanation": "SAFE: no labels.",
        "model_id": "aws-rekognition:7.0",
        "timestamp": "2026-12-16 14:00:00",
    }
    s3 = MockS3AdapterClient(auto_lambda_payload=lambda_verdict, appear_on_poll=1)
    service = AWSModerationService(
        cfg,
        s3_client=s3,
        sleep_fn=lambda _: None,
        poll_timeout_sec=2.0,
        poll_interval_sec=0.0,
    )

    rec = service.analyze_and_save(raw_bytes=raw_webp, original_filename="sunset.webp")
    assert rec["converted_from_webp"] is True
    assert rec["processing_mode"] == "aws"
    assert rec["processing_status"] == "Completed"
    assert len(s3.put_calls) == 1
    put = s3.put_calls[0]
    assert put["Key"].endswith("_sunset.png")
    assert put["ContentType"] == "image/png"
    assert put["Body"].startswith(b"\x89PNG")
    assert put["Metadata"]["original-filename"] == "sunset.webp"

    # Reject images smaller than 80x80 locally before uploading to S3
    tiny_buf = io.BytesIO()
    Image.new("RGB", (64, 64), (100, 150, 200)).save(tiny_buf, format="PNG")
    tiny_png = tiny_buf.getvalue()
    with pytest.raises(UnsupportedImageFormatError, match="80×80"):
        service.analyze_and_save(raw_bytes=tiny_png, original_filename="tiny.png")
    assert len(s3.put_calls) == 1

    # Reject images exceeding MAX_REKOGNITION_IMAGE_BYTES locally before uploading to S3
    normal_png = make_harmless_image_bytes("PNG", "RGB")
    monkeypatch.setattr(aws_mod_module, "MAX_REKOGNITION_IMAGE_BYTES", len(normal_png) - 1)
    with pytest.raises(UnsupportedImageFormatError, match="15 MB"):
        service.analyze_and_save(raw_bytes=normal_png, original_filename="huge.png")
    assert len(s3.put_calls) == 1


def test_aws_moderation_service_times_out_cleanly_if_lambda_never_writes() -> None:
    cfg = _aws_cfg()
    raw_png = make_harmless_image_bytes("PNG", "RGB")
    s3 = MockS3AdapterClient(auto_lambda_payload=None)
    callbacks: List[tuple[float, float]] = []
    service = AWSModerationService(
        cfg,
        s3_client=s3,
        sleep_fn=lambda _: None,
        poll_timeout_sec=0.05,
        poll_interval_sec=0.0,
    )
    with pytest.raises(AWSModerationTimeoutError, match="Timed out waiting for AWS Lambda") as exc_info:
        service.analyze_and_save(
            raw_bytes=raw_png,
            original_filename="slow.png",
            status_callback=lambda elapsed, total: callbacks.append((elapsed, total)),
        )

    err = exc_info.value
    assert isinstance(err, AWSModerationError)
    assert err.upload_key.startswith("uploads/")
    assert err.result_key.startswith("results/")
    assert len(callbacks) >= 1

    # check_result returns None while pending, then the parsed dict once Lambda writes it
    assert service.check_result(err.result_key) is None
    s3.objects[err.result_key] = json.dumps({"decision": "SAFE", "predicted_label": "safe_normal"}).encode("utf-8")
    ready = service.check_result(err.result_key)
    assert ready == {"decision": "SAFE", "predicted_label": "safe_normal"}
