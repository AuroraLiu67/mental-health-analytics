from __future__ import annotations

import json
import sqlite3
from io import StringIO
import csv
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    anonymous_user_id TEXT NOT NULL,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    completed INTEGER NOT NULL DEFAULT 0
    ,app_version TEXT NOT NULL DEFAULT 'legacy'
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
    content TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS emotion_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id INTEGER NOT NULL,
    vader_scores_json TEXT NOT NULL,
    dominant_emotion TEXT NOT NULL,
    emotion_scores_json TEXT NOT NULL,
    model_version TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(message_id) REFERENCES messages(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id INTEGER NOT NULL,
    explicit_rating INTEGER,
    continued_chat INTEGER,
    rephrased_question INTEGER,
    exercise_completed INTEGER,
    created_at TEXT NOT NULL,
    FOREIGN KEY(message_id) REFERENCES messages(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS retrieval_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id INTEGER NOT NULL,
    document_id TEXT NOT NULL,
    chunk_id TEXT NOT NULL,
    relevance_score REAL,
    source_title TEXT NOT NULL,
    source_url TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(message_id) REFERENCES messages(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    user_message_id INTEGER NOT NULL,
    app_version TEXT NOT NULL,
    status TEXT NOT NULL,
    emotion_ms REAL NOT NULL,
    retrieval_ms REAL NOT NULL,
    generation_ms REAL NOT NULL,
    total_ms REAL NOT NULL,
    rag_used INTEGER NOT NULL,
    fallback_used INTEGER NOT NULL,
    error_type TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE,
    FOREIGN KEY(user_message_id) REFERENCES messages(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS safety_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id INTEGER NOT NULL,
    risk_level TEXT NOT NULL,
    matched_signals_json TEXT NOT NULL,
    action_taken TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(message_id) REFERENCES messages(id) ON DELETE CASCADE
);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def initialize(self) -> None:
        with self.connect() as connection:
            connection.executescript(SCHEMA)
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(sessions)").fetchall()
            }
            if "app_version" not in columns:
                connection.execute(
                    "ALTER TABLE sessions ADD COLUMN app_version TEXT "
                    "NOT NULL DEFAULT 'legacy'"
                )

    def create_session(self, anonymous_user_id: str, app_version: str = "legacy") -> int:
        with self.connect() as connection:
            cursor = connection.execute(
                "INSERT INTO sessions "
                "(anonymous_user_id, started_at, app_version) VALUES (?, ?, ?)",
                (anonymous_user_id, utc_now(), app_version),
            )
            return int(cursor.lastrowid)

    def add_message(self, session_id: int, role: str, content: str | None) -> int:
        with self.connect() as connection:
            cursor = connection.execute(
                "INSERT INTO messages (session_id, role, content, created_at) "
                "VALUES (?, ?, ?, ?)",
                (session_id, role, content, utc_now()),
            )
            return int(cursor.lastrowid)

    def add_emotion_record(
        self,
        message_id: int,
        vader_scores: dict[str, float],
        dominant_emotion: str,
        emotion_scores: dict[str, float],
        model_version: str,
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO emotion_records (
                    message_id, vader_scores_json, dominant_emotion,
                    emotion_scores_json, model_version, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    message_id,
                    json.dumps(vader_scores),
                    dominant_emotion,
                    json.dumps(emotion_scores),
                    model_version,
                    utc_now(),
                ),
            )

    def add_safety_event(
        self,
        message_id: int,
        risk_level: str,
        matched_signals: list[str],
        action_taken: str,
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO safety_events (
                    message_id, risk_level, matched_signals_json,
                    action_taken, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    message_id,
                    risk_level,
                    json.dumps(matched_signals),
                    action_taken,
                    utc_now(),
                ),
            )

    def add_feedback(
        self,
        message_id: int,
        explicit_rating: int,
        continued_chat: bool | None = None,
        rephrased_question: bool | None = None,
        exercise_completed: bool | None = None,
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO feedback (
                    message_id, explicit_rating, continued_chat,
                    rephrased_question, exercise_completed, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    message_id,
                    explicit_rating,
                    self._to_sql_bool(continued_chat),
                    self._to_sql_bool(rephrased_question),
                    self._to_sql_bool(exercise_completed),
                    utc_now(),
                ),
            )

    def add_retrieval_records(
        self, message_id: int, records: list[dict[str, Any]]
    ) -> None:
        if not records:
            return
        with self.connect() as connection:
            connection.executemany(
                """
                INSERT INTO retrieval_records (
                    message_id, document_id, chunk_id, relevance_score,
                    source_title, source_url, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        message_id,
                        record["document_id"],
                        record["chunk_id"],
                        record.get("relevance_score"),
                        record["source_title"],
                        record["source_url"],
                        utc_now(),
                    )
                    for record in records
                ],
            )

    def list_messages(self, session_id: int) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT id, role, content, created_at FROM messages "
                "WHERE session_id = ? ORDER BY id",
                (session_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def list_emotion_records(
        self, anonymous_user_id: str, days: int = 30
    ) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    er.id,
                    er.dominant_emotion,
                    er.emotion_scores_json,
                    er.vader_scores_json,
                    er.model_version,
                    er.created_at
                FROM emotion_records er
                JOIN messages m ON m.id = er.message_id
                JOIN sessions s ON s.id = m.session_id
                WHERE s.anonymous_user_id = ?
                  AND datetime(er.created_at) >= datetime('now', ?)
                ORDER BY er.created_at
                """,
                (anonymous_user_id, f"-{int(days)} days"),
            ).fetchall()
        records = []
        for row in rows:
            record = dict(row)
            record["emotion_scores"] = json.loads(record.pop("emotion_scores_json"))
            record["vader_scores"] = json.loads(record.pop("vader_scores_json"))
            records.append(record)
        return records

    def export_user_csv(self, anonymous_user_id: str) -> str:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT
                    s.id AS session_id,
                    m.id AS message_id,
                    m.role,
                    m.content,
                    m.created_at,
                    er.dominant_emotion,
                    er.emotion_scores_json,
                    er.vader_scores_json,
                    se.risk_level,
                    f.explicit_rating
                FROM sessions s
                JOIN messages m ON m.session_id = s.id
                LEFT JOIN emotion_records er ON er.message_id = m.id
                LEFT JOIN safety_events se ON se.message_id = m.id
                LEFT JOIN feedback f ON f.message_id = m.id
                WHERE s.anonymous_user_id = ?
                ORDER BY m.created_at
                """,
                (anonymous_user_id,),
            ).fetchall()

        output = StringIO()
        fieldnames = [
            "session_id",
            "message_id",
            "role",
            "content",
            "created_at",
            "dominant_emotion",
            "emotion_scores_json",
            "vader_scores_json",
            "risk_level",
            "explicit_rating",
        ]
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(dict(row) for row in rows)
        return output.getvalue()

    def delete_user_data(self, anonymous_user_id: str) -> int:
        with self.connect() as connection:
            cursor = connection.execute(
                "DELETE FROM sessions WHERE anonymous_user_id = ?",
                (anonymous_user_id,),
            )
            return int(cursor.rowcount)

    def product_metrics(self) -> list[dict[str, Any]]:
        """Compute versioned session metrics from stable completion rules."""
        with self.connect() as connection:
            rows = connection.execute(
                """
                WITH session_stats AS (
                    SELECT
                        s.id,
                        s.app_version,
                        COUNT(DISTINCT CASE WHEN m.role = 'user' THEN m.id END)
                            AS user_messages,
                        COUNT(DISTINCT f.id) AS feedback_count
                    FROM sessions s
                    LEFT JOIN messages m ON m.session_id = s.id
                    LEFT JOIN feedback f ON f.message_id = m.id
                    GROUP BY s.id, s.app_version
                )
                SELECT
                    app_version,
                    COUNT(*) AS sessions,
                    SUM(
                        CASE WHEN user_messages >= 3 OR feedback_count >= 1
                        THEN 1 ELSE 0 END
                    ) AS completed_sessions,
                    AVG(user_messages) AS average_user_messages
                FROM session_stats
                GROUP BY app_version
                ORDER BY app_version
                """
            ).fetchall()
        metrics = []
        for row in rows:
            item = dict(row)
            item["completion_rate"] = (
                item["completed_sessions"] / item["sessions"]
                if item["sessions"]
                else 0.0
            )
            metrics.append(item)
        return metrics

    def add_pipeline_run(
        self,
        session_id: int,
        user_message_id: int,
        app_version: str,
        status: str,
        emotion_ms: float,
        retrieval_ms: float,
        generation_ms: float,
        total_ms: float,
        rag_used: bool,
        fallback_used: bool,
        error_type: str | None = None,
    ) -> None:
        with self.connect() as connection:
            connection.execute(
                """
                INSERT INTO pipeline_runs (
                    session_id, user_message_id, app_version, status,
                    emotion_ms, retrieval_ms, generation_ms, total_ms,
                    rag_used, fallback_used, error_type, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    user_message_id,
                    app_version,
                    status,
                    emotion_ms,
                    retrieval_ms,
                    generation_ms,
                    total_ms,
                    int(rag_used),
                    int(fallback_used),
                    error_type,
                    utc_now(),
                ),
            )

    def pipeline_metrics(self, app_version: str | None = None) -> dict[str, Any]:
        where = "WHERE app_version = ?" if app_version else ""
        params = (app_version,) if app_version else ()
        with self.connect() as connection:
            row = connection.execute(
                f"""
                SELECT
                    COUNT(*) AS runs,
                    AVG(total_ms) AS average_total_ms,
                    AVG(emotion_ms) AS average_emotion_ms,
                    AVG(retrieval_ms) AS average_retrieval_ms,
                    AVG(generation_ms) AS average_generation_ms,
                    AVG(rag_used) AS rag_usage_rate,
                    AVG(fallback_used) AS fallback_rate,
                    AVG(CASE WHEN status = 'success' THEN 1.0 ELSE 0.0 END)
                        AS success_rate
                FROM pipeline_runs
                {where}
                """,
                params,
            ).fetchone()
            latencies = [
                item["total_ms"]
                for item in connection.execute(
                    f"SELECT total_ms FROM pipeline_runs {where} ORDER BY total_ms",
                    params,
                ).fetchall()
            ]
        result = dict(row)
        result = {key: (value if value is not None else 0) for key, value in result.items()}
        result["p50_total_ms"] = self._percentile(latencies, 0.50)
        result["p95_total_ms"] = self._percentile(latencies, 0.95)
        return result

    def safety_route_metrics(self) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """
                SELECT risk_level, COUNT(*) AS events
                FROM safety_events
                GROUP BY risk_level
                ORDER BY CASE risk_level
                    WHEN 'high' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END
                """
            ).fetchall()
        return [dict(row) for row in rows]

    @staticmethod
    def _percentile(values: list[float], percentile: float) -> float:
        if not values:
            return 0.0
        position = (len(values) - 1) * percentile
        lower = int(position)
        upper = min(lower + 1, len(values) - 1)
        weight = position - lower
        return values[lower] * (1 - weight) + values[upper] * weight

    @staticmethod
    def _to_sql_bool(value: bool | None) -> int | None:
        return None if value is None else int(value)

