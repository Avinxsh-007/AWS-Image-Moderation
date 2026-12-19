"""Milestone 6: Comprehensive end-to-end offline validation for Local AI & AWS Cloud modes.

Every AWS interaction in this module uses in-memory mocks — zero live AWS API calls,
zero Athena SQL executions, zero Lambda deployments, and zero changes to existing data.
"""

import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from aws_lambda.handler import derive_result_key, lambda_handler
from database.cached_store import CachedHistoryStore
from database.sqlite_store import ModerationHistoryStore
from models.classifier import LocalImageModeratorModel
from services.aws_moderation_service import (
    AWSModerationService,
    prepare_image_for_rekognition,
)
from services.decision_engine import ModerationThresholds
from services.moderation_service import ImageModerationService
from tests.conftest import make_harmless_image_bytes
from utils.aws_config import AWSConfig
from utils.exceptions import UnsupportedImageFormatError


def _make_client_error(code: str, operation: str = "MockOp", http_status: int = 404):
    botocore_exc = pytest.importorskip("botocore.exceptions")
    return botocore_exc.ClientError(
        error_response={
            "Error": {"Code": code, "Message": f"Mock {code}"},
            "ResponseMetadata": {"HTTPStatusCode": http_status},
        },
        operation_name=operation,
    )


class _BytesBody:
    def __init__(self, data: bytes) -> None:
        self._buf = io.BytesIO(data)

    def read(self) -> bytes:
        return self._buf.read()


class _IntegratedS3Mock:
    """In-memory S3 mock that optionally triggers the real local lambda_handler on poll N."""

    def __init__(
        self,
        rekognition_client: Any,
        trigger_on_poll: int = 2,
    ) -> None:
        self.objects: Dict[str, Dict[str, Any]] = {}
        self.put_calls: List[Dict[str, Any]] = []
        self.get_attempts: Dict[str, int] = {}
        self.rekognition_client = rekognition_client
        self.trigger_on_poll = trigger_on_poll
        self.lambda_responses: List[Dict[str, Any]] = []
        self._last_uploaded: Optional[tuple[str, str, str]] = None

    def put_object(self, **kwargs: Any) -> Dict[str, Any]:
        key = kwargs["Key"]
        if kwargs.get("IfNoneMatch") == "*" and key in self.objects:
            raise _make_client_error("PreconditionFailed", "PutObject", 412)
        self.put_calls.append(kwargs)
        self.objects[key] = {
            "Body": kwargs["Body"],
            "ContentType": kwargs.get("ContentType", ""),
            "Metadata": dict(kwargs.get("Metadata") or {}),
        }
        if key.startswith("uploads/"):
            self._last_uploaded = (kwargs["Bucket"], key, "etag-001")
        return {"ETag": '"etag-001"'}

    def head_object(self, Bucket: str, Key: str) -> Dict[str, Any]:
        if Key not in self.objects:
            raise _make_client_error("NoSuchKey", "HeadObject", 404)
        obj = self.objects[Key]
        return {
            "ContentLength": len(obj["Body"]),
            "ContentType": obj["ContentType"],
            "Metadata": obj["Metadata"],
        }

    def get_object(self, Bucket: str, Key: str) -> Dict[str, Any]:
        count = self.get_attempts.get(Key, 0) + 1
        self.get_attempts[Key] = count
        if (
            Key.startswith("results/")
            and Key not in self.objects
            and self._last_uploaded is not None
            and count >= self.trigger_on_poll
        ):
            up_bucket, up_key, up_etag = self._last_uploaded
            event = {
                "Records": [
                    {
                        "eventName": "ObjectCreated:Put",
                        "s3": {
                            "bucket": {"name": up_bucket},
                            "object": {"key": up_key, "eTag": up_etag},
                        },
                    }
                ]
            }
            resp = lambda_handler(
                event,
                s3_client=self,
                rekognition_client=self.rekognition_client,
                sleep_fn=lambda _: None,
            )
            self.lambda_responses.append(resp)

        if Key not in self.objects:
            raise _make_client_error("NoSuchKey", "GetObject", 404)
        return {"Body": _BytesBody(self.objects[Key]["Body"])}


class _IntegratedRekognitionMock:
    def __init__(self, labels: List[Dict[str, Any]], version: str = "7.0") -> None:
        self.labels = labels
        self.version = version
        self.calls: List[Dict[str, Any]] = []

    def detect_moderation_labels(self, **kwargs: Any) -> Dict[str, Any]:
        self.calls.append(kwargs)
        return {
            "ModerationLabels": list(self.labels),
            "ModerationModelVersion": self.version,
        }


class _AthenaRowsMock:
    """In-memory Athena mock returning configurable paginated ResultSet rows."""

    def __init__(self, row_batches: List[List[List[str]]]) -> None:
        self.row_batches = list(row_batches)
        self.call_idx = 0
        self.queries_executed = 0

    def start_query_execution(self, **kwargs: Any) -> Dict[str, Any]:
        self.queries_executed += 1
        return {"QueryExecutionId": f"q-{self.queries_executed}"}

    def get_query_execution(self, QueryExecutionId: str) -> Dict[str, Any]:
        return {"QueryExecution": {"Status": {"State": "SUCCEEDED"}}}

    def get_query_results(self, QueryExecutionId: str, NextToken: str | None = None) -> Dict[str, Any]:
        batch = self.row_batches[min(self.call_idx, len(self.row_batches) - 1)]
        self.call_idx += 1
        header = {"Data": [{"VarCharValue": f"c{i}"} for i in range(18)]}
        rows = [header] + [{"Data": [{"VarCharValue": str(v)} for v in r]} for r in batch]
        return {"ResultSet": {"Rows": rows}}


def test_prepare_image_for_rekognition_format_matrix() -> None:
    # Uppercase JPEG extension keeps JPEG format and normalizes content type
    jpg_bytes = make_harmless_image_bytes("JPEG", "RGB")
    out_bytes, out_name, ctype, meta, converted = prepare_image_for_rekognition(jpg_bytes, "photo.JPEG")
    assert out_bytes == jpg_bytes
    assert out_name == "photo.JPEG"
    assert ctype == "image/jpeg"
    assert converted is False
    assert meta["width"] == 256 and meta["height"] == 256

    # WebP converts cleanly to PNG with .png filename and image/png content type
    webp_bytes = make_harmless_image_bytes("WEBP", "RGB")
    out_bytes, out_name, ctype, _, converted = prepare_image_for_rekognition(
        webp_bytes, "clip.webp"
    )
    assert out_bytes.startswith(b"\x89PNG")
    assert out_name == "clip.png"
    assert ctype == "image/png"
    assert converted is True

    # GIF bytes are rejected before upload
    gif_buf = io.BytesIO()
    Image.new("RGB", (128, 128), (10, 20, 30)).save(gif_buf, format="GIF")
    with pytest.raises(UnsupportedImageFormatError):
        prepare_image_for_rekognition(gif_buf.getvalue(), "anim.gif")


def test_local_ai_mode_complete_offline_workflow(
    tmp_path: Path,
    local_moderator_model: LocalImageModeratorModel,
    sample_png_bytes: bytes,
    sample_jpeg_bytes: bytes,
    sample_webp_bytes: bytes,
) -> None:
    """Local AI Mode: real Falconsai inference -> decision engine -> SQLite -> restart."""
    db_path = tmp_path / "local_e2e.db"
    test_data_dir = tmp_path / "test_data"
    test_data_dir.mkdir()

    store = ModerationHistoryStore(db_path)
    service = ImageModerationService(model=local_moderator_model)

    for raw, name in (
        (sample_png_bytes, "e2e_safe.png"),
        (sample_jpeg_bytes, "e2e_safe.jpg"),
        (sample_webp_bytes, "e2e_safe.webp"),
    ):
        rec = service.analyze_and_save(
            raw_bytes=raw,
            original_filename=name,
            store=store,
            test_data_dir=test_data_dir,
        )
        assert rec["processing_mode"] == "local"
        assert rec["model_id"] == "Falconsai/nsfw_image_detection"
        assert set(rec["all_scores"].keys()) == {"normal", "nsfw"}
        assert sum(rec["all_scores"].values()) == pytest.approx(1.0, abs=1e-3)
        assert rec["decision"] in ("SAFE", "REVIEW", "FLAGGED")
        assert Path(rec["local_image_path"]).is_file()

    # Restart simulation: brand-new store reads all 3 persisted rows
    restarted = ModerationHistoryStore(db_path)
    rows = restarted.fetch_records()
    assert len(rows) == 3
    assert all(r["processing_mode"] == "local" for r in rows)
    summary = restarted.get_summary_metrics()
    assert summary["total"] == 3
    assert summary["avg_processing_time_ms"] > 0.0


def test_aws_cloud_mode_end_to_end_pipeline_with_duplicate_and_legacy_athena(
    monkeypatch,
) -> None:
    """Full mocked AWS pipeline: WebP->PNG -> S3 -> Lambda -> Rekognition -> S3 JSON -> Athena."""
    pytest.importorskip("botocore", reason="Optional AWS SDK (boto3/botocore) not installed")
    from database.athena_store import AthenaHistoryStore

    cfg = AWSConfig(
        backend="aws",
        region="ap-south-1",
        s3_bucket="image-moderation-pipeline-2026-unique",
        s3_uploads_prefix="uploads/",
        s3_results_prefix="results/",
        athena_results_prefix="athena-results/",
        athena_database="image_moderation_db",
        athena_table="moderation_results",
        athena_workgroup="primary",
    )

    rek = _IntegratedRekognitionMock(
        labels=[{"Name": "Violence", "ParentName": "", "Confidence": 81.25}],
        version="7.0",
    )
    s3 = _IntegratedS3Mock(rekognition_client=rek, trigger_on_poll=2)
    service = AWSModerationService(
        cfg,
        thresholds=ModerationThresholds(safe_threshold=0.75, flag_threshold=0.60),
        s3_client=s3,
        sleep_fn=lambda _: None,
        poll_timeout_sec=5.0,
        poll_interval_sec=0.0,
    )

    # Track pending polls reported via status_callback
    poll_updates: List[tuple[float, float]] = []
    webp_bytes = make_harmless_image_bytes("WEBP", "RGB")
    verdict = service.analyze_and_save(
        raw_bytes=webp_bytes,
        original_filename="scene.webp",
        status_callback=lambda elapsed, total: poll_updates.append((elapsed, total)),
    )

    # 1. Verify WebP was converted to PNG before S3 upload & key renamed to .png
    upload_put = s3.put_calls[0]
    assert upload_put["Key"].startswith("uploads/")
    assert upload_put["Key"].endswith("_scene.png")
    assert upload_put["ContentType"] == "image/png"
    assert upload_put["Body"].startswith(b"\x89PNG")
    assert upload_put["Metadata"]["original-filename"] == "scene.webp"
    assert len(poll_updates) >= 1  # Poll 1 returned NoSuchKey (pending)

    # 2. Verify actual lambda_handler ran and wrote dual-compatible single-line JSON
    assert len(s3.lambda_responses) == 1
    assert s3.lambda_responses[0]["statusCode"] == 200
    assert s3.lambda_responses[0]["processed"] == 1
    result_key = derive_result_key(upload_put["Key"], "results/", "uploads/")
    raw_json = s3.objects[result_key]["Body"].decode("utf-8")
    assert "\n" not in raw_json
    saved_json = json.loads(raw_json)
    assert saved_json["image"] == upload_put["Key"]
    assert saved_json["bucket"] == cfg.s3_bucket
    assert saved_json["status"] == "FLAGGED"
    assert saved_json["decision"] == "FLAGGED"
    assert saved_json["processing_mode"] == "aws"
    assert saved_json["original_filename"] == "scene.webp"
    assert saved_json["moderation_model_version"] == "7.0"
    assert saved_json["processed_at"] == saved_json["timestamp"]

    # 3. Verify service returned aligned record
    assert verdict["converted_from_webp"] is True
    assert verdict["processing_mode"] == "aws"
    assert verdict["processing_status"] == "Completed"
    assert verdict["decision"] == "FLAGGED"
    assert verdict["rekognition_labels"][0]["raw_confidence"] == pytest.approx(81.25)

    # 4. Duplicate S3 event for the exact same upload must be skipped without calling Rekognition again
    dup_resp = lambda_handler(
        {
            "Records": [
                {
                    "eventName": "ObjectCreated:Put",
                    "s3": {
                        "bucket": {"name": cfg.s3_bucket},
                        "object": {"key": upload_put["Key"], "eTag": "etag-001"},
                    },
                }
            ]
        },
        s3_client=s3,
        rekognition_client=rek,
        sleep_fn=lambda _: None,
    )
    assert dup_resp["duplicates_skipped"] == 1
    assert len(rek.calls) == 1

    # 5. Athena reads BOTH the new dual-compatible record and a legacy 6-column record
    new_row = [
        saved_json["id"],
        saved_json["filename"],
        saved_json["s3_key"],
        saved_json["predicted_label"],
        str(saved_json["confidence"]),
        json.dumps(saved_json["all_scores"]),
        saved_json["decision"],
        str(saved_json["processing_time_ms"]),
        saved_json["explanation"],
        saved_json["limitations_note"],
        saved_json["model_id"],
        saved_json["processing_mode"],
        str(saved_json["width"]),
        str(saved_json["height"]),
        saved_json["mode"],
        saved_json["timestamp"],
        json.dumps(saved_json["rekognition_labels"]),
        json.dumps(saved_json["moderation_labels"]),
    ]
    legacy_clean_row = [
        "uploads/legacy_test_1.jpg",
        "legacy_test_1.jpg",
        "uploads/legacy_test_1.jpg",
        "",
        "0.0",
        "",
        "SAFE",
        "0.0",
        "",
        "",
        "aws-rekognition:7.0",
        "aws",
        "",
        "",
        "",
        "2026-12-01 09:00:00",
        "",
        "[]",
    ]
    updated_batch = [new_row, legacy_clean_row]
    athena_mock = _AthenaRowsMock(row_batches=[[new_row], updated_batch])
    raw_store = AthenaHistoryStore(cfg, athena_client=athena_mock, s3_client=s3, sleep_fn=lambda _: None)
    cached_store = CachedHistoryStore(raw_store, ttl_seconds=60.0)

    first = cached_store.fetch_records()
    second = cached_store.fetch_records()
    assert len(first) == 1 and len(second) == 1
    assert athena_mock.queries_executed == 1  # Served from cache

    cached_store.invalidate_cache()
    refreshed = cached_store.fetch_records()
    assert athena_mock.queries_executed == 2
    assert len(refreshed) == 2
    assert refreshed[0]["decision"] == "FLAGGED"
    assert refreshed[0]["rekognition_labels"][0]["name"] == "Violence"
    assert refreshed[1]["decision"] == "SAFE"
    assert refreshed[1]["rekognition_labels"] == []
    assert refreshed[1]["all_scores"] == {}


def test_dashboard_aws_refresh_and_pending_result_check_e2e(
    monkeypatch,
    tmp_path: Path,
) -> None:
    """Verify Refresh AWS Data and Check Pending AWS Result buttons in Streamlit UI."""
    temp_db = tmp_path / "dash_m6.db"
    ModerationHistoryStore(temp_db)

    query_count = {"fetch": 0}
    new_record_arrived = {"value": False}
    pending_ready = {"value": False}

    initial_record = {
        "id": "aws-1",
        "filename": "initial_aws.png",
        "s3_key": "uploads/initial_aws.png",
        "local_image_path": None,
        "predicted_label": "safe_normal",
        "confidence": 0.0,
        "all_scores": {},
        "rekognition_labels": [],
        "decision": "SAFE",
        "processing_mode": "aws",
        "processing_time_ms": 210.0,
        "explanation": "SAFE: No moderation labels detected.",
        "limitations_note": "Rekognition note.",
        "model_id": "aws-rekognition:7.0",
        "width": 256,
        "height": 256,
        "mode": "RGB",
        "timestamp": "2026-12-18 14:00:00",
    }
    second_record = {
        "id": "aws-2",
        "filename": "after_refresh.png",
        "s3_key": "uploads/after_refresh.png",
        "local_image_path": None,
        "predicted_label": "Violence",
        "confidence": 0.78,
        "all_scores": {"Violence": 0.78},
        "rekognition_labels": [
            {"name": "Violence", "parent_name": "", "confidence": 0.78, "raw_confidence": 78.0}
        ],
        "decision": "FLAGGED",
        "processing_mode": "aws",
        "processing_time_ms": 265.0,
        "explanation": "FLAGGED: Violence label detected.",
        "limitations_note": "Rekognition note.",
        "model_id": "aws-rekognition:7.0",
        "width": 256,
        "height": 256,
        "mode": "RGB",
        "timestamp": "2026-12-18 14:05:00",
    }

    class DynamicFakeAthena:
        def __init__(self, aws_config=None) -> None:
            self.aws_config = aws_config

        def save_record(self, record):
            return "id"

        def fetch_records(self, search_query="", decisions=None, limit=None):
            query_count["fetch"] += 1
            if new_record_arrived["value"]:
                return [second_record, initial_record]
            return [initial_record]

        def get_summary_metrics(self):
            rows = [second_record, initial_record] if new_record_arrived["value"] else [initial_record]
            return {
                "total": len(rows),
                "safe": sum(1 for r in rows if r["decision"] == "SAFE"),
                "flagged": sum(1 for r in rows if r["decision"] == "FLAGGED"),
                "review": 0,
                "avg_confidence": 0.78 if len(rows) == 2 else 0.0,
                "avg_processing_time_ms": 237.5,
            }

        def clear_all_records(self, clear_test_images=False, test_data_dir=None):
            return 0, 0

    class PendingFakeAWSService:
        def __init__(self, aws_config=None, thresholds=None) -> None:
            self.aws_config = aws_config
            self.thresholds = thresholds

        def update_thresholds(self, thresholds) -> None:
            self.thresholds = thresholds

        def fetch_image_bytes(self, s3_key: str) -> bytes:
            return make_harmless_image_bytes("PNG", "RGB")

        def moderate_image(self, source, thresholds=None):
            raise NotImplementedError

        def analyze_and_save(self, raw_bytes, original_filename, thresholds=None, store=None, test_data_dir=None, status_callback=None):
            return second_record

        def check_result(self, result_key: str):
            return dict(second_record) if pending_ready["value"] else None

    monkeypatch.delenv("MODERATION_BACKEND", raising=False)
    monkeypatch.setattr("utils.config.DB_PATH", temp_db)
    monkeypatch.setenv("AWS_REGION", "ap-south-1")
    monkeypatch.setenv("AWS_S3_BUCKET", "image-moderation-pipeline-2026-unique")
    monkeypatch.setenv("AWS_ATHENA_DATABASE", "image_moderation_db")
    monkeypatch.setenv("AWS_ATHENA_TABLE", "moderation_results")
    monkeypatch.setattr("database.athena_store.AthenaHistoryStore", DynamicFakeAthena)
    monkeypatch.setattr("services.aws_moderation_service.AWSModerationService", PendingFakeAWSService)

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception

    # Switch to AWS Cloud Mode
    [b for b in at.button if "AWS Cloud Mode" in b.label][0].click().run()
    assert not at.exception
    assert at.session_state["processing_mode"] == "aws"

    # Go to Moderation History -> initial fetch shows 1 record
    [b for b in at.button if b.label.endswith("Moderation History")][0].click().run()
    assert len(at.dataframe[0].value) == 1
    assert at.dataframe[0].value["Image Filename"].tolist() == ["initial_aws.png"]
    calls_before_refresh = query_count["fetch"]

    # Simulate a new record arriving in Athena, then click Refresh AWS Data
    new_record_arrived["value"] = True
    [b for b in at.button if b.label == "🔄 Refresh AWS Data"][0].click().run()
    assert not at.exception
    assert query_count["fetch"] > calls_before_refresh
    assert len(at.dataframe[0].value) == 2
    assert "after_refresh.png" in at.dataframe[0].value["Image Filename"].tolist()

    # Open Analytics and verify charts render cleanly with mix of zero-label & labeled AWS records
    [b for b in at.button if b.label.endswith("Analytics")][0].click().run()
    assert not at.exception

    # Navigate to Image Upload with a pending AWS job
    at.session_state["pending_aws_job"] = {
        "upload_key": "uploads/after_refresh.png",
        "result_key": "results/after_refresh.json",
        "filename": "after_refresh.png",
    }
    [b for b in at.button if b.label.endswith("Image Upload")][0].click().run()
    assert not at.exception

    # First check while pending -> stays in pending state with info message
    [b for b in at.button if b.label == "🔄 Check Pending AWS Result"][0].click().run()
    assert not at.exception
    assert at.session_state["pending_aws_job"] is not None
    assert any("Still waiting" in m.value for m in at.info)

    # Mark result ready -> second check clears pending_aws_job and shows success
    pending_ready["value"] = True
    [b for b in at.button if b.label == "🔄 Check Pending AWS Result"][0].click().run()
    assert not at.exception
    assert "pending_aws_job" not in at.session_state
    assert any("ready" in s.value.lower() for s in at.success)
    assert at.session_state["latest_record"]["decision"] == "FLAGGED"
