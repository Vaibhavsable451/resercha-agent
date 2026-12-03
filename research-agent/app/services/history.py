from contextlib import contextmanager
import json
import sqlite3
from pathlib import Path
from typing import Any, Iterator


class ResearchHistory:
    def __init__(self, database_path: str) -> None:
        self.database_path = database_path
        Path(database_path).parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS research_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    tools_used TEXT NOT NULL,
                    sources TEXT NOT NULL,
                    analysis TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            columns = {
                row["name"]
                for row in connection.execute(
                    "PRAGMA table_info(research_history)"
                ).fetchall()
            }
            if "analysis" not in columns:
                connection.execute(
                    "ALTER TABLE research_history "
                    "ADD COLUMN analysis TEXT NOT NULL DEFAULT '{}'"
                )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def add(
        self,
        question: str,
        answer: str,
        tools_used: list[str],
        sources: list[str],
        analysis: dict[str, Any] | None = None,
    ) -> int:
        with self._connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO research_history
                    (question, answer, tools_used, sources, analysis)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    question,
                    answer,
                    json.dumps(tools_used),
                    json.dumps(sources),
                    json.dumps(analysis or {}),
                ),
            )
            return int(cursor.lastrowid)

    def list(self, limit: int = 20, query: str | None = None) -> list[dict[str, Any]]:
        with self._connection() as connection:
            if query:
                rows = connection.execute(
                    """
                    SELECT id, question, answer, tools_used, sources, analysis, created_at
                    FROM research_history
                    WHERE question LIKE ? OR answer LIKE ?
                    ORDER BY id DESC LIMIT ?
                    """,
                    (f"%{query}%", f"%{query}%", limit),
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT id, question, answer, tools_used, sources, analysis, created_at
                    FROM research_history
                    ORDER BY id DESC LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        return [self._decode(row) for row in rows]

    def get(self, research_id: int) -> dict[str, Any] | None:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT id, question, answer, tools_used, sources, analysis, created_at
                FROM research_history WHERE id = ?
                """,
                (research_id,),
            ).fetchone()
        return self._decode(row) if row else None

    def delete(self, research_id: int) -> bool:
        with self._connection() as connection:
            cursor = connection.execute(
                "DELETE FROM research_history WHERE id = ?",
                (research_id,),
            )
            return cursor.rowcount > 0

    @staticmethod
    def _decode(row: sqlite3.Row) -> dict[str, Any]:
        analysis = json.loads(row["analysis"] or "{}")
        return {
            "research_id": row["id"],
            "question": row["question"],
            "answer": row["answer"],
            "tools_used": json.loads(row["tools_used"]),
            "sources": json.loads(row["sources"]),
            "analysis": analysis or None,
            "created_at": row["created_at"],
        }
