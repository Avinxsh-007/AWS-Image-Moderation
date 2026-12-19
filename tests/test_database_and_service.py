"""Tests for SQLite persistence across restarts, filtering, and safe clearing."""

from pathlib import Path
import sqlite3

from database.sqlite_store import ModerationHistoryStore
from models.classifier import LocalImageModeratorModel
from services.moderation_service import ImageModerationService


def test_sqlite_persistence_survives_restart_and_supports_filters(
    tmp_path: Path,
    local_moderator_model: LocalImageModeratorModel,
    sample_png_bytes: bytes,
    sample_jpeg_bytes: bytes,
) -> None:
    db_path = tmp_path / "data" / "moderation_history.db"
    test_data_dir = tmp_path / "test_data"
    test_data_dir.mkdir()
    (test_data_dir / ".gitkeep").write_text("")

    # Original file outside test_data_dir must remain untouched
    originals_dir = tmp_path / "originals"
    originals_dir.mkdir()
    original_img = originals_dir / "user_photo.png"
    original_img.write_bytes(sample_png_bytes)

    store_session_1 = ModerationHistoryStore(db_path)
    service = ImageModerationService(model=local_moderator_model)

    rec1 = service.analyze_and_save(
        raw_bytes=sample_png_bytes,
        original_filename="beach_sunset.png",
        store=store_session_1,
        test_data_dir=test_data_dir,
    )
    rec2 = service.analyze_and_save(
        raw_bytes=sample_jpeg_bytes,
        original_filename="mountain_view.jpg",
        store=store_session_1,
        test_data_dir=test_data_dir,
    )
    assert rec1["id"] == 1
    assert rec2["id"] == 2
    assert rec1["processing_mode"] == "local"
    assert rec2["processing_mode"] == "local"

    # Simulate an application restart by creating a brand-new ModerationHistoryStore
    store_after_restart = ModerationHistoryStore(db_path)
    summary = store_after_restart.get_summary_metrics()
    assert summary["total"] == 2
    assert summary["safe"] == 2
    assert summary["flagged"] == 0
    assert summary["review"] == 0
    assert summary["avg_confidence"] > 0.5
    assert summary["avg_processing_time_ms"] > 0.0

    # Newest record should appear first
    all_records = store_after_restart.fetch_records()
    assert [r["filename"] for r in all_records] == ["mountain_view.jpg", "beach_sunset.png"]

    # Search and decision filters
    assert len(store_after_restart.fetch_records(search_query="beach")) == 1
    assert len(store_after_restart.fetch_records(decisions=["SAFE"])) == 2
    assert len(store_after_restart.fetch_records(decisions=["FLAGGED"])) == 0
    assert len(store_after_restart.fetch_records(decisions=[])) == 0

    # Clear DB records only (keep test_data copies)
    rows_deleted, files_deleted = store_after_restart.clear_all_records(
        clear_test_images=False,
        test_data_dir=test_data_dir,
    )
    assert rows_deleted == 2
    assert files_deleted == 0
    assert Path(rec1["local_image_path"]).is_file()

    # Re-add one record and clear both DB + test_data copies safely
    service.analyze_and_save(
        raw_bytes=sample_png_bytes,
        original_filename="extra_test.png",
        store=store_after_restart,
        test_data_dir=test_data_dir,
    )
    rows_deleted, files_deleted = store_after_restart.clear_all_records(
        clear_test_images=True,
        test_data_dir=test_data_dir,
    )
    assert rows_deleted == 1
    assert files_deleted == 3
    assert (test_data_dir / ".gitkeep").is_file()
    assert original_img.is_file()


def test_sqlite_migrates_legacy_schema_without_processing_mode(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            """
            CREATE TABLE moderation_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                local_image_path TEXT,
                predicted_label TEXT NOT NULL,
                confidence REAL NOT NULL,
                all_scores_json TEXT NOT NULL,
                decision TEXT NOT NULL,
                processing_time_ms REAL NOT NULL,
                explanation TEXT NOT NULL,
                limitations_note TEXT NOT NULL,
                model_id TEXT NOT NULL,
                width INTEGER,
                height INTEGER,
                mode TEXT,
                timestamp TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO moderation_records (
                filename, local_image_path, predicted_label, confidence,
                all_scores_json, decision, processing_time_ms, explanation,
                limitations_note, model_id, width, height, mode, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "old_sample.png",
                None,
                "normal",
                0.98,
                '{"normal": 0.98, "nsfw": 0.02}',
                "SAFE",
                123.4,
                "Legacy local record",
                "Local model limitations",
                "Falconsai/nsfw_image_detection",
                256,
                256,
                "RGB",
                "2026-12-01 10:00:00",
            ),
        )
        conn.commit()

    store = ModerationHistoryStore(db_path)
    records = store.fetch_records()
    assert len(records) == 1
    assert records[0]["filename"] == "old_sample.png"
    assert records[0]["processing_mode"] == "local"
    assert records[0]["decision"] == "SAFE"
