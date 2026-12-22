"""Small SQLite repository for documents, knowledge bases, and conversations."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any


SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS knowledge_bases (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, collection_name TEXT NOT NULL UNIQUE,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
  id TEXT PRIMARY KEY, knowledge_base_id TEXT NOT NULL, filename TEXT NOT NULL,
  content_type TEXT NOT NULL, status TEXT NOT NULL, chunk_count INTEGER NOT NULL DEFAULT 0,
  error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
  FOREIGN KEY (knowledge_base_id) REFERENCES knowledge_bases(id)
);
CREATE TABLE IF NOT EXISTS chat_sessions (
  id TEXT PRIMARY KEY, knowledge_base_id TEXT NOT NULL, created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL, FOREIGN KEY (knowledge_base_id) REFERENCES knowledge_bases(id)
);
CREATE TABLE IF NOT EXISTS chat_messages (
  id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, role TEXT NOT NULL,
  content TEXT NOT NULL, sources_json TEXT NOT NULL DEFAULT '[]', created_at TEXT NOT NULL,
  FOREIGN KEY (session_id) REFERENCES chat_sessions(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS messages_by_session ON chat_messages(session_id, id);
"""


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class Database:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize(self) -> None:
        with self.connect() as connection:
            connection.executescript(SCHEMA)

    def ensure_knowledge_base(self, kb_id: str = "default", name: str = "Default",
                              collection_name: str = "rag") -> dict[str, Any]:
        with self.connect() as connection:
            connection.execute(
                "INSERT OR IGNORE INTO knowledge_bases VALUES (?, ?, ?, ?)",
                (kb_id, name, collection_name, now()),
            )
            row = connection.execute("SELECT * FROM knowledge_bases WHERE id=?", (kb_id,)).fetchone()
        return dict(row)

    def upsert_document(self, document_id: str, filename: str, content_type: str,
                        status: str, *, kb_id: str = "default", chunk_count: int = 0,
                        error: str | None = None) -> dict[str, Any]:
        timestamp = now()
        with self.connect() as connection:
            connection.execute(
                """INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET status=excluded.status,
                filename=CASE WHEN documents.status='deleted' THEN excluded.filename ELSE documents.filename END,
                content_type=CASE WHEN documents.status='deleted' THEN excluded.content_type ELSE documents.content_type END,
                created_at=CASE WHEN documents.status='deleted' THEN excluded.created_at ELSE documents.created_at END,
                chunk_count=excluded.chunk_count, error=excluded.error, updated_at=excluded.updated_at""",
                (document_id, kb_id, filename, content_type, status, chunk_count, error,
                 timestamp, timestamp),
            )
            row = connection.execute("SELECT * FROM documents WHERE id=?", (document_id,)).fetchone()
        return dict(row)

    def list_documents(self, kb_id: str = "default") -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM documents WHERE knowledge_base_id=? AND status!='deleted' ORDER BY created_at DESC", (kb_id,)
            ).fetchall()
        return [dict(row) for row in rows]

    def get_document(self, document_id: str) -> dict[str, Any] | None:
        with self.connect() as connection:
            row = connection.execute("SELECT * FROM documents WHERE id=?", (document_id,)).fetchone()
        return dict(row) if row else None

    def set_document_status(self, document_id: str, status: str, error: str | None = None) -> None:
        with self.connect() as connection:
            connection.execute("UPDATE documents SET status=?, error=?, updated_at=? WHERE id=?",
                               (status, error, now(), document_id))

    def ensure_session(self, session_id: str, kb_id: str = "default") -> None:
        timestamp = now()
        with self.connect() as connection:
            connection.execute("INSERT OR IGNORE INTO chat_sessions VALUES (?, ?, ?, ?)",
                               (session_id, kb_id, timestamp, timestamp))

    def list_sessions(self, kb_id: str = "default") -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute(
                """SELECT s.id, s.updated_at, (
                    SELECT substr(content, 1, 36) FROM chat_messages
                    WHERE session_id=s.id AND role='human' ORDER BY id LIMIT 1
                ) AS title FROM chat_sessions s WHERE s.knowledge_base_id=?
                ORDER BY s.updated_at DESC, s.rowid DESC""", (kb_id,)
            ).fetchall()
        return [dict(row) for row in rows]

    def add_message(self, session_id: str, role: str, content: str, sources_json: str = "[]") -> None:
        self.ensure_session(session_id)
        with self.connect() as connection:
            connection.execute(
                "INSERT INTO chat_messages(session_id, role, content, sources_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (session_id, role, content, sources_json, now()),
            )
            connection.execute("UPDATE chat_sessions SET updated_at=? WHERE id=?", (now(), session_id))

    def list_messages(self, session_id: str) -> list[dict[str, Any]]:
        with self.connect() as connection:
            rows = connection.execute("SELECT * FROM chat_messages WHERE session_id=? ORDER BY id",
                                      (session_id,)).fetchall()
        return [dict(row) for row in rows]
