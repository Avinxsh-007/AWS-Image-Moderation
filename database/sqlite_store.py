"""Local SQLite persistence for moderation history and analytics."""

from contextlib import contextmanager
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from utils.config import DB_PATH, MODEL_ID, TEST_DATA_DIR


class ModerationHistoryStore:
    """Stores and queries moderation results locally using SQLite.

    Designed with a clean repository interface so a future AWS implementation
    can replace this store with Amazon S3 + Amazon Athena without changing the UI.
    """

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def initialize(self) -> None:
        """Create the moderation_records table if it does not already exist."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS moderation_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    local_image_path TEXT,
                    predicted_label TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    all_scores_json TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    processing_time_ms REAL NOT NULL,
                    explanation TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    processing_mode TEXT NOT NULL DEFAULT 'local',
                    width INTEGER,
                    height INTEGER,
                    mode TEXT,
                    timestamp TEXT NOT NULL
                )
                """
            )
            # Non-destructive migration for existing SQLite databases created before processing_mode
            existing_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(moderation_records)").fetchall()
            }
            if "processing_mode" not in existing_cols:
                conn.execute(
                    "ALTER TABLE moderation_records ADD COLUMN processing_mode TEXT NOT NULL DEFAULT 'local'"
                )
            conn.commit()

    def save_record(self, record: Dict[str, Any]) -> int:
        """Insert a moderation analysis record into SQLite and return its row ID."""
        all_scores_json = json.dumps(record.get("all_scores", {}))
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO moderation_records (
                    filename,
                    local_image_path,
                    predicted_label,
                    confidence,
                    all_scores_json,
                    decision,
                    processing_time_ms,
                    explanation,
                    model_id,
                    processing_mode,
                    width,
                    height,
                    mode,
                    timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["filename"],
                    record.get("local_image_path"),
                    record["predicted_label"],
                    float(record["confidence"]),
                    all_scores_json,
                    record["decision"],
                    float(record["processing_time_ms"]),
                    record["explanation"],
                    record.get("model_id", MODEL_ID),
                    record.get("processing_mode", "local"),
                    record.get("width"),
                    record.get("height"),
                    record.get("mode"),
                    record["timestamp"],
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def fetch_records(
        self,
        search_query: str = "",
        decisions: Optional[List[str]] = None,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Query stored moderation records ordered newest-first with optional filters."""
        if decisions is not None and len(decisions) == 0:
            return []

        clauses: List[str] = []
        params: List[Any] = []

        if search_query and search_query.strip():
            clauses.append("LOWER(filename) LIKE ?")
            params.append(f"%{search_query.strip().lower()}%")

        if decisions:
            placeholders = ", ".join("?" for _ in decisions)
            clauses.append(f"decision IN ({placeholders})")
            params.extend(decisions)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        limit_sql = f"LIMIT {int(limit)}" if limit is not None and limit > 0 else ""

        query = f"""
            SELECT
                id,
                filename,
                local_image_path,
                predicted_label,
                confidence,
                all_scores_json,
                decision,
                processing_time_ms,
                explanation,
                model_id,
                processing_mode,
                width,
                height,
                mode,
                timestamp
            FROM moderation_records
            {where_sql}
            ORDER BY id DESC
            {limit_sql}
        """

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

        results: List[Dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                item["all_scores"] = json.loads(item.pop("all_scores_json"))
            except json.JSONDecodeError:
                item["all_scores"] = {}
            results.append(item)
        return results

    def get_summary_metrics(self) -> Dict[str, Any]:
        """Return aggregate counts and averages for Dashboard KPIs."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN decision = 'SAFE' THEN 1 ELSE 0 END) AS safe_count,
                    SUM(CASE WHEN decision = 'FLAGGED' THEN 1 ELSE 0 END) AS flagged_count,
                    SUM(CASE WHEN decision = 'REVIEW' THEN 1 ELSE 0 END) AS review_count,
                    AVG(confidence) AS avg_confidence,
                    AVG(processing_time_ms) AS avg_processing_time_ms
                FROM moderation_records
                """
            ).fetchone()

        return {
            "total": int(row["total"] or 0),
            "safe": int(row["safe_count"] or 0),
            "flagged": int(row["flagged_count"] or 0),
            "review": int(row["review_count"] or 0),
            "avg_confidence": float(row["avg_confidence"] or 0.0),
            "avg_processing_time_ms": float(row["avg_processing_time_ms"] or 0.0),
        }

    def clear_all_records(
        self,
        clear_test_images: bool = False,
        test_data_dir: Path = TEST_DATA_DIR,
    ) -> Tuple[int, int]:
        """Delete stored SQLite records and optionally remove saved copies in test_data/.

        Original user images stored outside test_data_dir are never modified or deleted.
        """
        with self._connect() as conn:
            count_row = conn.execute("SELECT COUNT(*) AS cnt FROM moderation_records").fetchone()
            deleted_rows = int(count_row["cnt"] or 0)
            conn.execute("DELETE FROM moderation_records")
            conn.commit()

        deleted_files = 0
        if clear_test_images and test_data_dir.exists() and test_data_dir.is_dir():
            resolved_root = test_data_dir.resolve()
            for entry in test_data_dir.iterdir():
                if entry.name == ".gitkeep" or entry.is_symlink():
                    continue
                if entry.is_file() and entry.resolve().parent == resolved_root:
                    entry.unlink()
                    deleted_files += 1

        return deleted_rows, deleted_files
