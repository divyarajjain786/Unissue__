"""SQLite storage for CivicConnect complaints.

Two kinds of records are stored:
- Reference complaints (is_reference=1): labelled examples used for routing.
- Submitted complaints (is_reference=0): incoming citizen reports and review queue.

Embeddings are stored as JSON so no separate vector database is required.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable


class ComplaintDatabase:
    """SQLite repository for labelled examples and citizen routing history."""

    def __init__(self, db_path: str | Path = "data/civicconnect.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._create_or_migrate_tables()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=30)
        connection.row_factory = sqlite3.Row
        return connection

    def _create_or_migrate_tables(self) -> None:
        with contextlib.closing(self._connect()) as connection:
            with connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS complaints (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        complaint_text TEXT NOT NULL,
                        cleaned_text TEXT,
                        department TEXT,
                        suggested_department TEXT,
                        language TEXT,
                        ward TEXT,
                        embedding TEXT,
                        is_reference INTEGER NOT NULL DEFAULT 0,
                        status TEXT NOT NULL DEFAULT 'submitted',
                        review_reason TEXT,
                        flags_json TEXT,
                        top_similarity REAL,
                        confidence REAL,
                        margin REAL,
                        api_called INTEGER NOT NULL DEFAULT 1,
                        repeat_of_id INTEGER,
                        repeat_flag TEXT,
                        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    )
                    """
                )

                info = connection.execute("PRAGMA table_info(complaints)").fetchall()
                existing_cols = {row["name"]: row for row in info}

                # Migrate legacy tables where `embedding` had a NOT NULL constraint.
                if "embedding" in existing_cols and existing_cols["embedding"]["notnull"] == 1:
                    self._rebuild_table_nullable_embedding(connection, set(existing_cols))
                    info = connection.execute("PRAGMA table_info(complaints)").fetchall()
                    existing_cols = {row["name"]: row for row in info}

                migrations = {
                    "cleaned_text": "TEXT",
                    "suggested_department": "TEXT",
                    "ward": "TEXT",
                    "review_reason": "TEXT",
                    "flags_json": "TEXT",
                    "top_similarity": "REAL",
                    "confidence": "REAL",
                    "margin": "REAL",
                    "api_called": "INTEGER NOT NULL DEFAULT 1",
                    "repeat_of_id": "INTEGER",
                    "repeat_flag": "TEXT",
                }
                for col_name, col_def in migrations.items():
                    if col_name not in existing_cols:
                        connection.execute(
                            f"ALTER TABLE complaints ADD COLUMN {col_name} {col_def}"
                        )

                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_complaints_reference "
                    "ON complaints(is_reference)"
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_complaints_status "
                    "ON complaints(status)"
                )

    @staticmethod
    def _rebuild_table_nullable_embedding(
        connection: sqlite3.Connection,
        old_cols: set[str],
    ) -> None:
        connection.execute(
            """
            CREATE TABLE complaints_new (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                complaint_text TEXT NOT NULL,
                cleaned_text TEXT,
                department TEXT,
                suggested_department TEXT,
                language TEXT,
                ward TEXT,
                embedding TEXT,
                is_reference INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'submitted',
                review_reason TEXT,
                flags_json TEXT,
                top_similarity REAL,
                confidence REAL,
                margin REAL,
                api_called INTEGER NOT NULL DEFAULT 1,
                repeat_of_id INTEGER,
                repeat_flag TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        shared = [
            col
            for col in (
                "id",
                "complaint_text",
                "cleaned_text",
                "department",
                "suggested_department",
                "language",
                "ward",
                "embedding",
                "is_reference",
                "status",
                "review_reason",
                "flags_json",
                "top_similarity",
                "confidence",
                "margin",
                "api_called",
                "repeat_of_id",
                "repeat_flag",
                "created_at",
            )
            if col in old_cols
        ]
        cols_csv = ", ".join(shared)
        connection.execute(
            f"INSERT INTO complaints_new ({cols_csv}) SELECT {cols_csv} FROM complaints"
        )
        connection.execute("DROP TABLE complaints")
        connection.execute("ALTER TABLE complaints_new RENAME TO complaints")

    @staticmethod
    def _validate_embedding(embedding: Iterable[float]) -> list[float]:
        try:
            vector = [float(value) for value in embedding]
        except (TypeError, ValueError) as exc:
            raise ValueError("Embedding must be an iterable of numbers.") from exc
        if not vector:
            raise ValueError("Embedding cannot be empty.")
        return vector

    def add_reference_complaints(self, records: Iterable[dict[str, Any]]) -> int:
        """Atomically insert multiple labelled reference examples in one transaction."""
        rows = []
        for record in records:
            text = str(record.get("complaint_text", "")).strip()
            cleaned = str(record.get("cleaned_text") or text).strip()
            department = str(record.get("department", "")).strip()
            if not text or not department:
                raise ValueError("Every reference record needs complaint_text and department.")
            vector = self._validate_embedding(record.get("embedding", []))
            rows.append(
                (
                    text,
                    cleaned,
                    department,
                    record.get("language"),
                    json.dumps(vector),
                    1,
                )
            )

        if not rows:
            return 0

        with contextlib.closing(self._connect()) as connection:
            with connection:
                connection.executemany(
                    """
                    INSERT INTO complaints
                        (complaint_text, cleaned_text, department, language, embedding, is_reference, status, api_called)
                    VALUES (?, ?, ?, ?, ?, 1, 'reference', ?)
                    """,
                    rows,
                )
        return len(rows)

    def clear_reference_complaints(self) -> int:
        """Delete only labelled reference records (preserves citizen submissions)."""
        with contextlib.closing(self._connect()) as connection:
            with connection:
                cursor = connection.execute("DELETE FROM complaints WHERE is_reference = 1")
                return int(cursor.rowcount)

    def add_submitted_complaint(
        self,
        complaint_text: str,
        *,
        cleaned_text: str | None = None,
        embedding: Iterable[float] | None = None,
        department: str | None = None,
        suggested_department: str | None = None,
        language: str | None = None,
        ward: str | None = None,
        status: str = "routed",
        review_reason: str | None = None,
        flags: list[str] | None = None,
        top_similarity: float | None = None,
        confidence: float | None = None,
        margin: float | None = None,
        api_called: bool = True,
        repeat_of_id: int | None = None,
        repeat_flag: str | None = None,
    ) -> int:
        """Save a citizen complaint submission; not used as a reference until approved."""
        text = complaint_text.strip() if isinstance(complaint_text, str) else ""
        if not text:
            raise ValueError("Complaint text cannot be empty.")

        emb_json = json.dumps(self._validate_embedding(embedding)) if embedding is not None else None
        flags_json = json.dumps(flags or [])

        with contextlib.closing(self._connect()) as connection:
            with connection:
                cursor = connection.execute(
                    """
                    INSERT INTO complaints
                        (complaint_text, cleaned_text, department, suggested_department,
                         language, ward, embedding, is_reference, status, review_reason,
                         flags_json, top_similarity, confidence, margin, api_called,
                         repeat_of_id, repeat_flag)
                    VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        text,
                        cleaned_text,
                        department,
                        suggested_department,
                        language,
                        (ward or "").strip() or None,
                        emb_json,
                        status,
                        review_reason,
                        flags_json,
                        top_similarity,
                        confidence,
                        margin,
                        1 if api_called else 0,
                        repeat_of_id,
                        repeat_flag,
                    ),
                )
                return int(cursor.lastrowid)

    @staticmethod
    def _decode_row(row: sqlite3.Row, *, include_embedding: bool = True) -> dict[str, Any]:
        item = dict(row)
        raw_emb = item.get("embedding")
        item["has_embedding"] = bool(raw_emb)
        if include_embedding:
            if raw_emb:
                decoded = json.loads(raw_emb)
                item["embedding"] = decoded if decoded else None
                item["has_embedding"] = bool(decoded)
            else:
                item["embedding"] = None
        else:
            item.pop("embedding", None)

        raw_flags = item.get("flags_json")
        item["flags"] = json.loads(raw_flags) if raw_flags else []
        item["is_reference"] = bool(item.get("is_reference"))
        item["api_called"] = bool(item.get("api_called"))
        return item

    def get_reference_complaints(self) -> list[dict[str, Any]]:
        """Return labelled examples that have valid embeddings."""
        with contextlib.closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT * FROM complaints
                WHERE is_reference = 1 AND department IS NOT NULL AND embedding IS NOT NULL
                ORDER BY id
                """
            ).fetchall()
        return [decoded for row in rows if (decoded := self._decode_row(row))["embedding"]]

    def get_recent_submitted_for_repeats(
        self,
        *,
        department: str,
        window_hours: int = 72,
        limit: int = 250,
    ) -> list[dict[str, Any]]:
        """Return recent routed citizen submissions in the same department for repeat advisories."""
        if window_hours < 1:
            raise ValueError("window_hours must be at least 1.")
        if limit < 1:
            raise ValueError("limit must be at least 1.")

        window_modifier = f"-{int(window_hours)} hours"
        with contextlib.closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT id, complaint_text, department, language, ward, embedding, created_at
                FROM complaints
                WHERE is_reference = 0
                  AND embedding IS NOT NULL
                  AND status = 'routed'
                  AND department = ?
                  AND created_at >= datetime('now', ?)
                ORDER BY id DESC
                LIMIT ?
                """,
                (department, window_modifier, limit),
            ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            try:
                vector = json.loads(item["embedding"])
            except (TypeError, ValueError):
                continue
            if vector:
                item["embedding"] = vector
                results.append(item)
        return results

    def get_submitted_complaints(self, status: str | None = None) -> list[dict[str, Any]]:
        """Return incoming citizen submissions without loading large JSON vectors."""
        query = (
            "SELECT id, complaint_text, cleaned_text, department, suggested_department, "
            "language, ward, (embedding IS NOT NULL) AS has_emb_flag, "
            "is_reference, status, review_reason, flags_json, top_similarity, confidence, "
            "margin, api_called, repeat_of_id, repeat_flag, created_at "
            "FROM complaints WHERE is_reference = 0"
        )
        params: tuple[Any, ...] = ()
        if status:
            query += " AND status = ?"
            params = (status,)
        query += " ORDER BY id DESC"

        with contextlib.closing(self._connect()) as connection:
            rows = connection.execute(query, params).fetchall()

        results = []
        for row in rows:
            item = dict(row)
            item["has_embedding"] = bool(item.pop("has_emb_flag", 0))
            item["flags"] = json.loads(item["flags_json"]) if item.get("flags_json") else []
            item["is_reference"] = bool(item.get("is_reference"))
            item["api_called"] = bool(item.get("api_called"))
            results.append(item)
        return results

    def get_department_counts(self, reference_only: bool = True) -> dict[str, int]:
        where = "WHERE is_reference = 1" if reference_only else ""
        query = (
            f"SELECT COALESCE(department, 'Unassigned') AS dept, COUNT(*) AS cnt "
            f"FROM complaints {where} GROUP BY dept ORDER BY cnt DESC, dept ASC"
        )
        with contextlib.closing(self._connect()) as connection:
            rows = connection.execute(query).fetchall()
        return {str(row["dept"]): int(row["cnt"]) for row in rows}

    def get_complaint_count(self, reference_only: bool = False) -> int:
        query = "SELECT COUNT(*) FROM complaints"
        if reference_only:
            query += " WHERE is_reference = 1"
        with contextlib.closing(self._connect()) as connection:
            return int(connection.execute(query).fetchone()[0])

    def get_complaint(self, complaint_id: int) -> dict[str, Any] | None:
        with contextlib.closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM complaints WHERE id = ?", (complaint_id,)
            ).fetchone()
        return self._decode_row(row) if row else None

    def reassign_ticket(self, complaint_id: int, department: str) -> bool:
        """Manually route a submitted ticket to a verified department."""
        label = department.strip()
        if not label:
            raise ValueError("Department cannot be empty.")
        with contextlib.closing(self._connect()) as connection:
            with connection:
                cursor = connection.execute(
                    """
                    UPDATE complaints
                    SET department = ?, status = 'routed', review_reason = NULL
                    WHERE id = ? AND is_reference = 0
                    """,
                    (label, complaint_id),
                )
                return cursor.rowcount > 0

    def promote_to_reference(self, complaint_id: int, department: str) -> bool:
        """Human-in-the-loop: promote a vetted complaint into reference examples.

        Reuses its existing stored embedding (zero extra Param 2 API calls).
        Refuses records without a stored embedding (e.g., pre-filtered spam/XSS).
        """
        label = department.strip()
        if not label:
            raise ValueError("Department cannot be empty.")
        with contextlib.closing(self._connect()) as connection:
            with connection:
                cursor = connection.execute(
                    """
                    UPDATE complaints
                    SET department = ?, is_reference = 1, status = 'reference', review_reason = NULL
                    WHERE id = ? AND is_reference = 0 AND embedding IS NOT NULL
                    """,
                    (label, complaint_id),
                )
                return cursor.rowcount > 0