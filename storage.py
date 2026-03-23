"""
SQLite persistence for documents, sessions, and chat history.

Uses the standard library `sqlite3` module so no extra dependency is needed.
The DB file path is derived from `settings.DATABASE_URL` (sqlite URL only).
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Optional

from config import settings
from models import ChatTurn, Citation, DocumentRecord, MultiDocSession


_DB_LOCK = threading.Lock()


def _db_path() -> str:
    url = settings.DATABASE_URL
    if url.startswith("sqlite:///"):
        return url[len("sqlite:///"):]
    if url.startswith("sqlite://"):
        return url[len("sqlite://"):]
    return url


@contextmanager
def _conn():
    path = _db_path()
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id            TEXT PRIMARY KEY,
    filename      TEXT NOT NULL,
    uploaded_at   TEXT NOT NULL,
    total_chunks  INTEGER NOT NULL DEFAULT 0,
    file_size     INTEGER NOT NULL DEFAULT 0,
    content_type  TEXT
);

CREATE TABLE IF NOT EXISTS sessions (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS session_documents (
    session_id  TEXT NOT NULL,
    document_id TEXT NOT NULL,
    PRIMARY KEY (session_id, document_id),
    FOREIGN KEY (session_id)  REFERENCES sessions(id)  ON DELETE CASCADE,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS chat_history (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id     TEXT NOT NULL,
    question       TEXT NOT NULL,
    answer         TEXT NOT NULL,
    citations_json TEXT NOT NULL DEFAULT '[]',
    created_at     TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
);
"""


def init_db() -> None:
    with _DB_LOCK, _conn() as c:
        c.executescript(SCHEMA)


def healthy() -> bool:
    try:
        with _conn() as c:
            c.execute("SELECT 1").fetchone()
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------

def register_document(
    filename: str,
    total_chunks: int,
    file_size: int,
    content_type: Optional[str] = None,
    doc_id: Optional[str] = None,
) -> DocumentRecord:
    init_db()
    rec = DocumentRecord(
        id=doc_id or str(uuid.uuid4()),
        filename=filename,
        uploaded_at=datetime.utcnow(),
        total_chunks=total_chunks,
        file_size=file_size,
        content_type=content_type,
    )
    with _conn() as c:
        c.execute(
            "INSERT OR REPLACE INTO documents "
            "(id, filename, uploaded_at, total_chunks, file_size, content_type) "
            "VALUES (?,?,?,?,?,?)",
            (
                rec.id,
                rec.filename,
                rec.uploaded_at.isoformat(),
                rec.total_chunks,
                rec.file_size,
                rec.content_type,
            ),
        )
    return rec


def list_documents() -> list[DocumentRecord]:
    init_db()
    with _conn() as c:
        rows = c.execute(
            "SELECT * FROM documents ORDER BY uploaded_at DESC"
        ).fetchall()
    return [
        DocumentRecord(
            id=r["id"],
            filename=r["filename"],
            uploaded_at=datetime.fromisoformat(r["uploaded_at"]),
            total_chunks=r["total_chunks"],
            file_size=r["file_size"],
            content_type=r["content_type"],
        )
        for r in rows
    ]


def get_document(doc_id: str) -> Optional[DocumentRecord]:
    init_db()
    with _conn() as c:
        row = c.execute(
            "SELECT * FROM documents WHERE id = ?", (doc_id,)
        ).fetchone()
    if not row:
        return None
    return DocumentRecord(
        id=row["id"],
        filename=row["filename"],
        uploaded_at=datetime.fromisoformat(row["uploaded_at"]),
        total_chunks=row["total_chunks"],
        file_size=row["file_size"],
        content_type=row["content_type"],
    )


def delete_document(doc_id: str) -> bool:
    init_db()
    with _conn() as c:
        cur = c.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
        c.execute("DELETE FROM session_documents WHERE document_id = ?", (doc_id,))
        return cur.rowcount > 0


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

def create_session(name: str, session_id: Optional[str] = None) -> MultiDocSession:
    init_db()
    sid = session_id or str(uuid.uuid4())
    created = datetime.utcnow()
    with _conn() as c:
        c.execute(
            "INSERT OR REPLACE INTO sessions (id, name, created_at) VALUES (?,?,?)",
            (sid, name, created.isoformat()),
        )
    return MultiDocSession(id=sid, name=name, created_at=created, document_ids=[])


def list_sessions() -> list[MultiDocSession]:
    init_db()
    with _conn() as c:
        rows = c.execute("SELECT * FROM sessions ORDER BY created_at DESC").fetchall()
        out: list[MultiDocSession] = []
        for r in rows:
            doc_rows = c.execute(
                "SELECT document_id FROM session_documents WHERE session_id = ?",
                (r["id"],),
            ).fetchall()
            out.append(
                MultiDocSession(
                    id=r["id"],
                    name=r["name"],
                    created_at=datetime.fromisoformat(r["created_at"]),
                    document_ids=[d["document_id"] for d in doc_rows],
                )
            )
    return out


def get_session(session_id: str) -> Optional[MultiDocSession]:
    init_db()
    with _conn() as c:
        row = c.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        if not row:
            return None
        doc_rows = c.execute(
            "SELECT document_id FROM session_documents WHERE session_id = ?",
            (session_id,),
        ).fetchall()
    return MultiDocSession(
        id=row["id"],
        name=row["name"],
        created_at=datetime.fromisoformat(row["created_at"]),
        document_ids=[d["document_id"] for d in doc_rows],
    )


def delete_session(session_id: str) -> bool:
    init_db()
    with _conn() as c:
        cur = c.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        c.execute("DELETE FROM session_documents WHERE session_id = ?", (session_id,))
        c.execute("DELETE FROM chat_history WHERE session_id = ?", (session_id,))
    return cur.rowcount > 0


def attach_document_to_session(session_id: str, document_id: str) -> None:
    init_db()
    with _conn() as c:
        c.execute(
            "INSERT OR IGNORE INTO session_documents (session_id, document_id) VALUES (?,?)",
            (session_id, document_id),
        )


# ---------------------------------------------------------------------------
# Chat history
# ---------------------------------------------------------------------------

def save_chat_turn(turn: ChatTurn) -> ChatTurn:
    init_db()
    created = (turn.created_at or datetime.utcnow()).isoformat()
    citations_json = json.dumps(
        [c.model_dump() for c in turn.citations], default=str
    )
    with _conn() as c:
        cur = c.execute(
            "INSERT INTO chat_history "
            "(session_id, question, answer, citations_json, created_at) "
            "VALUES (?,?,?,?,?)",
            (turn.session_id, turn.question, turn.answer, citations_json, created),
        )
        turn.id = cur.lastrowid
        turn.created_at = datetime.fromisoformat(created)
    return turn


def get_chat_history(session_id: str, limit: int = 100) -> list[ChatTurn]:
    init_db()
    with _conn() as c:
        rows = c.execute(
            "SELECT * FROM chat_history WHERE session_id = ? "
            "ORDER BY id ASC LIMIT ?",
            (session_id, limit),
        ).fetchall()
    out: list[ChatTurn] = []
    for r in rows:
        try:
            cits = [Citation(**c) for c in json.loads(r["citations_json"] or "[]")]
        except Exception:
            cits = []
        out.append(
            ChatTurn(
                id=r["id"],
                session_id=r["session_id"],
                question=r["question"],
                answer=r["answer"],
                citations=cits,
                created_at=datetime.fromisoformat(r["created_at"]),
            )
        )
    return out


def clear_chat_history(session_id: str) -> int:
    init_db()
    with _conn() as c:
        cur = c.execute(
            "DELETE FROM chat_history WHERE session_id = ?", (session_id,)
        )
    return cur.rowcount
