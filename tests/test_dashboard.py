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


def test_backend_factory_defaults_to_local_and_disables_aws(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("MODERATION_BACKEND", raising=False)
    local_bundle = build_backend(
        local_model_loader=lambda: None,
        db_path=tmp_path / "factory_local.db",
    )
    assert local_bundle.mode == "local"
    assert local_bundle.model_label == "Falconsai/nsfw_image_detection"
    assert isinstance(local_bundle.store, HistoryStoreProtocol)
    assert isinstance(local_bundle.get_service(ModerationThresholds()), ModerationServiceProtocol)

    # AWS integration must remain disabled in this local version
    monkeypatch.setenv("MODERATION_BACKEND", "aws")
    with pytest.raises(ValueError, match="disabled in this local version"):
        build_backend(local_model_loader=lambda: None)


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
