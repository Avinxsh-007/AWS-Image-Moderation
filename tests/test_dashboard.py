"""Tests for Plotly chart builders and local Streamlit dashboard pages."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest
from streamlit.testing.v1 import AppTest

from database.cached_store import CachedHistoryStore
from database.sqlite_store import ModerationHistoryStore
from frontend.charts import (
    build_activity_timeline_chart,
    build_category_distribution_chart,
    build_confidence_histogram,
    build_decision_breakdown_chart,
    build_single_prediction_chart,
)
from services.backend_factory import build_backend
from services.decision_engine import ModerationThresholds
from services.interfaces import HistoryStoreProtocol, ModerationServiceProtocol


def test_plotly_charts_generate_valid_figures() -> None:
    df = pd.DataFrame(
        [
            {
                "filename": "safe_one.png",
                "predicted_label": "normal",
                "confidence": 0.98,
                "decision": "SAFE",
                "processing_time_ms": 420.0,
                "timestamp": "2026-12-17 10:00:00",
            },
            {
                "filename": "review_one.jpg",
                "predicted_label": "normal",
                "confidence": 0.62,
                "decision": "REVIEW",
                "processing_time_ms": 450.0,
                "timestamp": "2026-12-17 10:01:00",
            },
        ]
    )

    figs = [
        build_single_prediction_chart({"normal": 0.98, "nsfw": 0.02}),
        build_decision_breakdown_chart(df),
        build_category_distribution_chart(df),
        build_confidence_histogram(df),
        build_activity_timeline_chart(df),
    ]
    for fig in figs:
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 1


def test_streamlit_dashboard_navigation_and_persistence(monkeypatch, tmp_path: Path) -> None:
    temp_db = tmp_path / "ui_test.db"
    store = ModerationHistoryStore(temp_db)
    store.save_record(
        {
            "filename": "harmless_test.png",
            "local_image_path": str(Path("test_data/sample_safe_test.png")),
            "predicted_label": "normal",
            "confidence": 0.995,
            "all_scores": {"normal": 0.995, "nsfw": 0.005},
            "decision": "SAFE",
            "processing_time_ms": 410.0,
            "explanation": "SAFE: Harmless test image.",
            "model_id": "Falconsai/nsfw_image_detection",
            "width": 320,
            "height": 240,
            "mode": "RGB",
            "timestamp": "2026-12-17 10:05:00",
        }
    )

    monkeypatch.delenv("MODERATION_BACKEND", raising=False)
    monkeypatch.setattr("utils.config.DB_PATH", temp_db)

    app_path = Path(__file__).resolve().parent.parent / "app.py"

    pages = [
        "Dashboard Overview",
        "Image Upload",
        "Moderation Results",
        "Moderation History",
        "Analytics",
        "Settings",
        "About",
    ]

    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.sidebar) == 0

    for page_name in pages:
        nav_btn = [b for b in at.button if b.label.endswith(page_name)][0]
        nav_btn.click().run()
        assert not at.exception, f"Exception on page: {page_name}"
        assert at.session_state["active_page"] == page_name

    # Verify Settings threshold adjustment works cleanly
    settings_btn = [b for b in at.button if b.label.endswith("Settings")][0]
    settings_btn.click().run()
    at.slider[0].set_value(0.85).run()
    apply_btn = [b for b in at.button if b.label == "Apply Thresholds"][0]
    apply_btn.click().run()
    assert not at.exception
    assert at.session_state["thresholds"].safe_threshold == 0.85

    # Simulate fresh app restart reading the same persisted SQLite DB
    at_restarted = AppTest.from_file(app_path, default_timeout=20)
    at_restarted.run()
    assert not at_restarted.exception
    assert len(at_restarted.dataframe) >= 1


def test_backend_factory_supports_local_default_and_optional_aws(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("MODERATION_BACKEND", raising=False)
    monkeypatch.delenv("AWS_S3_BUCKET", raising=False)
    local_bundle = build_backend(
        local_model_loader=lambda: None,
        db_path=tmp_path / "factory_local.db",
    )
    assert local_bundle.mode == "local"
    assert local_bundle.model_label == "Falconsai/nsfw_image_detection"
    assert local_bundle.aws_config is None
    assert isinstance(local_bundle.store, HistoryStoreProtocol)
    assert isinstance(local_bundle.get_service(ModerationThresholds()), ModerationServiceProtocol)

    # Switching explicitly to AWS Mode without required S3 bucket fails clearly
    with pytest.raises(ValueError, match="AWS_S3_BUCKET"):
        build_backend(local_model_loader=lambda: None, mode="aws")

    # Switching to AWS Mode with ap-south-1 config builds cached Athena + S3/Rekognition bundle
    monkeypatch.setenv("AWS_REGION", "ap-south-1")
    monkeypatch.setenv("AWS_S3_BUCKET", "image-moderation-pipeline-2026-unique")
    monkeypatch.setenv("AWS_ATHENA_DATABASE", "image_moderation_db")
    monkeypatch.setenv("AWS_ATHENA_TABLE", "moderation_results")

    aws_bundle = build_backend(local_model_loader=lambda: None, mode="aws")
    assert aws_bundle.mode == "aws"
    assert aws_bundle.device_label == "AWS CLOUD"
    assert aws_bundle.aws_config is not None
    assert aws_bundle.aws_config.region == "ap-south-1"
    assert aws_bundle.aws_config.athena_table == "moderation_results"
    assert isinstance(aws_bundle.store, CachedHistoryStore)
    assert isinstance(aws_bundle.store, HistoryStoreProtocol)
    assert isinstance(aws_bundle.get_service(ModerationThresholds()), ModerationServiceProtocol)


def test_cached_history_store_reduces_queries_and_invalidates() -> None:
    calls = {"summary": 0, "fetch": 0}
    now = [100.0]

    class CountingStore:
        def save_record(self, record):
            return "id-1"

        def fetch_records(self, search_query="", decisions=None, limit=None):
            calls["fetch"] += 1
            return [{"id": "1", "filename": "a.png"}]

        def get_summary_metrics(self):
            calls["summary"] += 1
            return {
                "total": 1,
                "safe": 1,
                "flagged": 0,
                "review": 0,
                "avg_confidence": 0.9,
                "avg_processing_time_ms": 100.0,
            }

        def clear_all_records(self, clear_test_images=False, test_data_dir=None):
            return 1, 0

    cached = CachedHistoryStore(CountingStore(), ttl_seconds=20.0, clock_fn=lambda: now[0])
    assert cached.get_summary_metrics()["total"] == 1
    assert cached.get_summary_metrics()["total"] == 1
    assert calls["summary"] == 1

    assert len(cached.fetch_records()) == 1
    assert len(cached.fetch_records()) == 1
    assert calls["fetch"] == 1

    cached.save_record({"filename": "b.png"})
    cached.get_summary_metrics()
    assert calls["summary"] == 2

    now[0] += 25.0
    cached.get_summary_metrics()
    assert calls["summary"] == 3

    cached.clear_all_records()
    cached.fetch_records()
    assert calls["fetch"] == 2


def test_plotly_charts_aws_mode_never_fabricates_safe_scores() -> None:
    # Zero detected Rekognition labels -> no fabricated safety bar chart
    assert (
        build_single_prediction_chart(
            {"safe_normal": 0.75},
            mode="aws",
            rekognition_labels=[],
        )
        is None
    )

    # Detected Rekognition labels -> horizontal bar chart with original label confidence
    labeled_fig = build_single_prediction_chart(
        {"Explicit Nudity": 0.885, "safe_normal": 0.115},
        mode="aws",
        rekognition_labels=[
            {
                "name": "Explicit Nudity",
                "parent_name": "",
                "confidence": 0.885,
                "raw_confidence": 88.5,
            }
        ],
    )
    assert isinstance(labeled_fig, go.Figure)
    assert list(labeled_fig.data[0].y) == ["Explicit Nudity"]
    assert list(labeled_fig.data[0].x) == [88.5]

    # Confidence histogram excludes zero-label AWS records and stays valid
    aws_df = pd.DataFrame(
        [
            {
                "filename": "clean.png",
                "predicted_label": "safe_normal",
                "confidence": 0.75,
                "decision": "SAFE",
                "processing_time_ms": 200.0,
                "timestamp": "2026-12-18 12:00:00",
                "has_detected_labels": False,
            }
        ]
    )
    hist_fig = build_confidence_histogram(aws_df, mode="aws")
    assert isinstance(hist_fig, go.Figure)
    assert len(hist_fig.layout.annotations) >= 1


def test_live_mode_switching_local_and_mocked_aws_without_restart(
    monkeypatch,
    tmp_path: Path,
) -> None:
    from tests.conftest import make_harmless_image_bytes

    temp_db = tmp_path / "switch_test.db"
    local_store = ModerationHistoryStore(temp_db)
    local_store.save_record(
        {
            "filename": "local_sample.png",
            "local_image_path": str(Path("test_data/sample_safe_test.png")),
            "predicted_label": "normal",
            "confidence": 0.992,
            "all_scores": {"normal": 0.992, "nsfw": 0.008},
            "decision": "SAFE",
            "processing_time_ms": 380.0,
            "explanation": "SAFE: Local Falconsai verdict.",
            "model_id": "Falconsai/nsfw_image_detection",
            "width": 256,
            "height": 256,
            "mode": "RGB",
            "timestamp": "2026-12-18 12:00:00",
        }
    )

    sample_png = make_harmless_image_bytes("PNG", "RGB")
    aws_records = [
        {
            "id": "aws-labeled-1",
            "filename": "aws_flagged.png",
            "s3_key": "uploads/aws_flagged.png",
            "local_image_path": None,
            "predicted_label": "Explicit Nudity",
            "confidence": 0.885,
            "all_scores": {"Explicit Nudity": 0.885, "safe_normal": 0.115},
            "rekognition_labels": [
                {
                    "name": "Explicit Nudity",
                    "parent_name": "",
                    "confidence": 0.885,
                    "raw_confidence": 88.5,
                }
            ],
            "decision": "FLAGGED",
            "processing_time_ms": 310.0,
            "explanation": "FLAGGED: Rekognition detected Explicit Nudity.",
            "limitations_note": "Rekognition note.",
            "model_id": "aws-rekognition:7.0",
            "width": 256,
            "height": 256,
            "mode": "RGB",
            "timestamp": "2026-12-18 12:05:00",
        },
        {
            "id": "aws-clean-2",
            "filename": "aws_clean.png",
            "s3_key": "uploads/aws_clean.png",
            "local_image_path": None,
            "predicted_label": "safe_normal",
            "confidence": 0.75,
            "all_scores": {"safe_normal": 0.75},
            "rekognition_labels": [],
            "decision": "SAFE",
            "processing_time_ms": 260.0,
            "explanation": "SAFE: No moderation labels detected.",
            "limitations_note": "Rekognition note.",
            "model_id": "aws-rekognition:7.0",
            "width": 256,
            "height": 256,
            "mode": "RGB",
            "timestamp": "2026-12-18 12:04:00",
        },
    ]

    class FakeAthenaStore:
        def __init__(self, aws_config=None) -> None:
            self.aws_config = aws_config

        def save_record(self, record):
            return "aws-new-1"

        def fetch_records(self, search_query="", decisions=None, limit=None):
            return list(aws_records)

        def get_summary_metrics(self):
            return {
                "total": 2,
                "safe": 1,
                "flagged": 1,
                "review": 0,
                "avg_confidence": 0.8175,
                "avg_processing_time_ms": 285.0,
            }

        def clear_all_records(self, clear_test_images=False, test_data_dir=None):
            return 2, 0

    class FakeAWSService:
        def __init__(self, aws_config=None, thresholds=None) -> None:
            self.aws_config = aws_config
            self.thresholds = thresholds

        def update_thresholds(self, thresholds) -> None:
            self.thresholds = thresholds

        def fetch_image_bytes(self, s3_key: str) -> bytes:
            return sample_png

        def moderate_image(self, source, thresholds=None):
            raise NotImplementedError

        def analyze_and_save(self, raw_bytes, original_filename, thresholds=None, store=None, test_data_dir=None):
            return aws_records[0]

    monkeypatch.delenv("MODERATION_BACKEND", raising=False)
    monkeypatch.setattr("utils.config.DB_PATH", temp_db)
    monkeypatch.setenv("AWS_REGION", "ap-south-1")
    monkeypatch.setenv("AWS_S3_BUCKET", "image-moderation-pipeline-2026-unique")
    monkeypatch.setenv("AWS_ATHENA_DATABASE", "image_moderation_db")
    monkeypatch.setenv("AWS_ATHENA_TABLE", "moderation_results")
    monkeypatch.setattr("database.athena_store.AthenaHistoryStore", FakeAthenaStore)
    monkeypatch.setattr("services.aws_moderation_service.AWSModerationService", FakeAWSService)

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception
    assert at.session_state["processing_mode"] == "local"

    # Switch live to AWS Cloud Mode without restarting
    aws_btn = [b for b in at.button if "AWS Cloud Mode" in b.label][0]
    aws_btn.click().run()
    assert not at.exception
    assert at.session_state["processing_mode"] == "aws"

    # Walk all 7 pages in AWS Cloud Mode
    pages = [
        "Dashboard Overview",
        "Image Upload",
        "Moderation Results",
        "Moderation History",
        "Analytics",
        "Settings",
        "About",
    ]
    for page_name in pages:
        nav_btn = [b for b in at.button if b.label.endswith(page_name)][0]
        nav_btn.click().run()
        assert not at.exception, f"AWS Mode exception on page: {page_name}"

    # Verify History displays "No labels detected" for clean Rekognition record
    hist_btn = [b for b in at.button if b.label.endswith("Moderation History")][0]
    hist_btn.click().run()
    hist_df = at.dataframe[0].value
    assert "No labels detected" in hist_df["Confidence / Score Info"].tolist()
    assert "88.50% (Label)" in hist_df["Confidence / Score Info"].tolist()

    # Verify Settings threshold adjustment in AWS mode works
    settings_btn = [b for b in at.button if b.label.endswith("Settings")][0]
    settings_btn.click().run()
    at.slider[0].set_value(0.80).run()
    apply_btn = [b for b in at.button if b.label == "Apply Thresholds"][0]
    apply_btn.click().run()
    assert not at.exception
    assert at.session_state["thresholds"].safe_threshold == 0.80

    # Switch back to Local AI Mode cleanly without restarting
    local_btn = [b for b in at.button if "Local AI Mode" in b.label][0]
    local_btn.click().run()
    assert not at.exception
    assert at.session_state["processing_mode"] == "local"

    overview_btn = [b for b in at.button if b.label.endswith("Dashboard Overview")][0]
    overview_btn.click().run()
    assert not at.exception
    local_df = at.dataframe[0].value
    assert local_df["Image Filename"].tolist() == ["local_sample.png"]


def test_aws_mode_missing_config_and_athena_errors_are_handled_gracefully(
    monkeypatch,
    tmp_path: Path,
) -> None:
    temp_db = tmp_path / "err_local.db"
    ModerationHistoryStore(temp_db)

    monkeypatch.delenv("MODERATION_BACKEND", raising=False)
    monkeypatch.setenv("AWS_S3_BUCKET", "")
    monkeypatch.setattr("utils.config.DB_PATH", temp_db)

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=20)
    at.run()
    assert not at.exception

    # Switch to AWS Mode without AWS_S3_BUCKET -> clear error, no crash
    aws_btn = [b for b in at.button if "AWS Cloud Mode" in b.label][0]
    aws_btn.click().run()
    assert not at.exception
    assert len(at.error) >= 1
    assert "AWS_S3_BUCKET" in at.error[0].value

    # Switch back to Local AI Mode -> works cleanly
    local_btn = [b for b in at.button if "Local AI Mode" in b.label][0]
    local_btn.click().run()
    assert not at.exception
    assert at.session_state["processing_mode"] == "local"

    # Simulate Athena failure when configured
    class FailingAthenaStore:
        def __init__(self, aws_config=None) -> None:
            self.aws_config = aws_config

        def save_record(self, record):
            raise RuntimeError("Mock Athena failure")

        def fetch_records(self, search_query="", decisions=None, limit=None):
            raise RuntimeError("Mock Athena query failure")

        def get_summary_metrics(self):
            raise RuntimeError("Mock Athena connection error")

        def clear_all_records(self, clear_test_images=False, test_data_dir=None):
            raise RuntimeError("Mock S3 failure")

    monkeypatch.setenv("AWS_S3_BUCKET", "image-moderation-pipeline-2026-unique")
    monkeypatch.setenv("AWS_REGION", "ap-south-1")
    monkeypatch.setattr("database.athena_store.AthenaHistoryStore", FailingAthenaStore)

    aws_btn = [b for b in at.button if "AWS Cloud Mode" in b.label][0]
    aws_btn.click().run()
    assert not at.exception
    assert len(at.error) >= 1
    assert "Mock Athena connection error" in at.error[0].value
