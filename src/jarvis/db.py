"""Postgres storage for the web app (Neon + pgvector): users, notes, documents, metrics, evals.

Every query that touches user data takes a `user_id` and filters on it, so one account can
never read or change another account's rows. All SQL is parameterized.

Table names are schema-qualified rather than relying on `search_path`, because Neon's pooled
endpoint runs PgBouncer in transaction mode, where session settings do not stick.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any, LiteralString

import psycopg
from pgvector.psycopg import register_vector
from psycopg import errors
from psycopg_pool import ConnectionPool

EMBEDDING_DIMS = 384
_SCHEMA_NAME = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")

Vector = Sequence[float]

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS {s}.users (
    id            BIGSERIAL PRIMARY KEY,
    username      TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS {s}.login_attempts (
    username     TEXT NOT NULL,
    success      BOOLEAN NOT NULL,
    attempted_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS login_attempts_user_time
    ON {s}.login_attempts (username, attempted_at);
CREATE TABLE IF NOT EXISTS {s}.notes (
    id         TEXT PRIMARY KEY,
    user_id    BIGINT NOT NULL REFERENCES {s}.users (id) ON DELETE CASCADE,
    text       TEXT NOT NULL,
    created_at TEXT NOT NULL,
    embedding  vector(384) NOT NULL
);
CREATE INDEX IF NOT EXISTS notes_user ON {s}.notes (user_id);
-- created_at has one-second resolution; seq orders notes saved within the same second.
ALTER TABLE {s}.notes ADD COLUMN IF NOT EXISTS seq BIGSERIAL;
CREATE TABLE IF NOT EXISTS {s}.documents (
    id         BIGSERIAL PRIMARY KEY,
    user_id    BIGINT NOT NULL REFERENCES {s}.users (id) ON DELETE CASCADE,
    filename   TEXT NOT NULL,
    pages      INTEGER NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS {s}.chunks (
    id          BIGSERIAL PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES {s}.documents (id) ON DELETE CASCADE,
    user_id     BIGINT NOT NULL REFERENCES {s}.users (id) ON DELETE CASCADE,
    page        INTEGER NOT NULL,
    content     TEXT NOT NULL,
    embedding   vector(384) NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_user ON {s}.chunks (user_id);
CREATE INDEX IF NOT EXISTS chunks_embedding
    ON {s}.chunks USING hnsw (embedding vector_cosine_ops);
CREATE TABLE IF NOT EXISTS {s}.interactions (
    id                BIGSERIAL PRIMARY KEY,
    user_id           BIGINT NOT NULL REFERENCES {s}.users (id) ON DELETE CASCADE,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    model             TEXT NOT NULL,
    prompt_tokens     INTEGER NOT NULL,
    completion_tokens INTEGER NOT NULL,
    latency_ms        INTEGER NOT NULL,
    tool_calls        INTEGER NOT NULL,
    blocked           BOOLEAN NOT NULL DEFAULT false
);
CREATE INDEX IF NOT EXISTS interactions_user_time ON {s}.interactions (user_id, created_at);
-- Added later; nullable so rows recorded before them stay valid. cost_usd is NULL when the
-- model has no published price, so unknown costs are never counted as zero.
ALTER TABLE {s}.interactions ADD COLUMN IF NOT EXISTS conversation_id TEXT;
ALTER TABLE {s}.interactions ADD COLUMN IF NOT EXISTS cost_usd DOUBLE PRECISION;
CREATE TABLE IF NOT EXISTS {s}.eval_results (
    id         BIGSERIAL PRIMARY KEY,
    user_id    BIGINT NOT NULL REFERENCES {s}.users (id) ON DELETE CASCADE,
    run_id     TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    model      TEXT NOT NULL,
    question   TEXT NOT NULL,
    expected   TEXT NOT NULL,
    answer     TEXT NOT NULL,
    score      INTEGER NOT NULL,
    reasoning  TEXT NOT NULL,
    latency_ms INTEGER NOT NULL
);
"""


class UsernameTaken(ValueError):
    """Raised when signing up with a username that already exists."""


@dataclass(frozen=True)
class UserRow:
    id: int
    username: str
    password_hash: str


@dataclass(frozen=True)
class NoteRow:
    id: str
    text: str
    created_at: str


@dataclass(frozen=True)
class DocumentRow:
    id: int
    filename: str
    pages: int
    chunks: int
    created_at: datetime


@dataclass(frozen=True)
class ChunkHit:
    document_id: int
    filename: str
    page: int
    content: str
    similarity: float


@dataclass(frozen=True)
class InteractionRow:
    created_at: datetime
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int
    tool_calls: int
    blocked: bool
    conversation_id: str | None = None
    cost_usd: float | None = None


@dataclass(frozen=True)
class EvalRow:
    run_id: str
    created_at: datetime
    model: str
    question: str
    expected: str
    answer: str
    score: int
    reasoning: str
    latency_ms: int


class Database:
    def __init__(self, url: str, schema: str = "jarvis", *, max_size: int = 5) -> None:
        if not _SCHEMA_NAME.match(schema):
            raise ValueError(f"invalid schema name: {schema!r}")
        self.schema = schema
        self.url = url
        # prepare_threshold=None: PgBouncer in transaction mode cannot track prepared statements.
        self._kwargs: dict[str, Any] = {"autocommit": True, "prepare_threshold": None}
        self._pool = ConnectionPool(
            url,
            min_size=1,
            max_size=max_size,
            kwargs=self._kwargs,
            configure=register_vector,
            open=False,
        )

    def _q(self, text: LiteralString) -> LiteralString:
        # The schema name is validated against _SCHEMA_NAME in __init__, so it is safe to inline.
        return text.replace("{s}", f'"{self.schema}"')

    def migrate(self) -> None:
        """Create the extension, schema and tables if needed, then open the pool."""
        with psycopg.connect(self.url, **self._kwargs) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(self._q("CREATE SCHEMA IF NOT EXISTS {s}"))
            conn.execute(self._q(_SCHEMA_SQL))
        self._pool.open(wait=True, timeout=30)

    def close(self) -> None:
        self._pool.close()

    def drop_schema(self) -> None:
        """Delete everything this Database owns. Used by tests on their throwaway schema."""
        with psycopg.connect(self.url, **self._kwargs) as conn:
            conn.execute(self._q("DROP SCHEMA IF EXISTS {s} CASCADE"))

    @contextmanager
    def _conn(self) -> Iterator[psycopg.Connection[Any]]:
        with self._pool.connection() as conn:
            yield conn

    # --- users -----------------------------------------------------------------------------

    def create_user(self, username: str, password_hash: str) -> int:
        try:
            with self._conn() as conn:
                row = conn.execute(
                    self._q(
                        "INSERT INTO {s}.users (username, password_hash) VALUES (%s, %s) "
                        "RETURNING id"
                    ),
                    (username, password_hash),
                ).fetchone()
        except errors.UniqueViolation:
            raise UsernameTaken(username) from None
        assert row is not None
        return int(row[0])

    def get_user(self, username: str) -> UserRow | None:
        with self._conn() as conn:
            row = conn.execute(
                self._q("SELECT id, username, password_hash FROM {s}.users WHERE username = %s"),
                (username,),
            ).fetchone()
        return UserRow(int(row[0]), row[1], row[2]) if row else None

    def record_login(self, username: str, success: bool) -> None:
        with self._conn() as conn:
            conn.execute(
                self._q("INSERT INTO {s}.login_attempts (username, success) VALUES (%s, %s)"),
                (username, success),
            )

    def recent_login_failures(self, username: str, window_seconds: int) -> int:
        with self._conn() as conn:
            row = conn.execute(
                self._q(
                    "SELECT count(*) FROM {s}.login_attempts WHERE username = %s "
                    "AND NOT success AND attempted_at > now() - make_interval(secs => %s)"
                ),
                (username, window_seconds),
            ).fetchone()
        return int(row[0]) if row else 0

    # --- notes -----------------------------------------------------------------------------

    def add_note(self, user_id: int, note: NoteRow, embedding: Vector) -> None:
        with self._conn() as conn:
            conn.execute(
                self._q(
                    "INSERT INTO {s}.notes (id, user_id, text, created_at, embedding) "
                    "VALUES (%s, %s, %s, %s, %s)"
                ),
                (note.id, user_id, note.text, note.created_at, list(embedding)),
            )

    def recent_notes(self, user_id: int, limit: int) -> list[NoteRow]:
        with self._conn() as conn:
            rows = conn.execute(
                self._q(
                    "SELECT id, text, created_at FROM {s}.notes WHERE user_id = %s "
                    "ORDER BY seq DESC LIMIT %s"
                ),
                (user_id, limit),
            ).fetchall()
        return [NoteRow(*r) for r in rows]

    def similar_notes(self, user_id: int, embedding: Vector, limit: int) -> list[NoteRow]:
        with self._conn() as conn:
            rows = conn.execute(
                self._q(
                    "SELECT id, text, created_at FROM {s}.notes WHERE user_id = %s "
                    "ORDER BY embedding <=> %s::vector LIMIT %s"
                ),
                (user_id, list(embedding), limit),
            ).fetchall()
        return [NoteRow(*r) for r in rows]

    def delete_note(self, user_id: int, note_id: str) -> bool:
        with self._conn() as conn:
            cur = conn.execute(
                self._q("DELETE FROM {s}.notes WHERE user_id = %s AND id = %s"),
                (user_id, note_id),
            )
        return cur.rowcount > 0

    # --- documents -------------------------------------------------------------------------

    def add_document(
        self, user_id: int, filename: str, pages: int, chunks: Sequence[tuple[int, str, Vector]]
    ) -> int:
        with self._conn() as conn, conn.transaction():
            row = conn.execute(
                self._q(
                    "INSERT INTO {s}.documents (user_id, filename, pages) VALUES (%s, %s, %s) "
                    "RETURNING id"
                ),
                (user_id, filename, pages),
            ).fetchone()
            assert row is not None
            doc_id = int(row[0])
            with conn.cursor() as cur:
                cur.executemany(
                    self._q(
                        "INSERT INTO {s}.chunks (document_id, user_id, page, content, embedding) "
                        "VALUES (%s, %s, %s, %s, %s)"
                    ),
                    [(doc_id, user_id, page, text, list(vec)) for page, text, vec in chunks],
                )
        return doc_id

    def list_documents(self, user_id: int) -> list[DocumentRow]:
        with self._conn() as conn:
            rows = conn.execute(
                self._q(
                    "SELECT d.id, d.filename, d.pages, count(c.id), d.created_at "
                    "FROM {s}.documents d LEFT JOIN {s}.chunks c ON c.document_id = d.id "
                    "WHERE d.user_id = %s GROUP BY d.id ORDER BY d.created_at DESC, d.id DESC"
                ),
                (user_id,),
            ).fetchall()
        return [DocumentRow(int(r[0]), r[1], int(r[2]), int(r[3]), r[4]) for r in rows]

    def delete_document(self, user_id: int, document_id: int) -> bool:
        with self._conn() as conn:
            cur = conn.execute(
                self._q("DELETE FROM {s}.documents WHERE user_id = %s AND id = %s"),
                (user_id, document_id),
            )
        return cur.rowcount > 0

    def search_chunks(self, user_id: int, embedding: Vector, limit: int) -> list[ChunkHit]:
        with self._conn() as conn:
            rows = conn.execute(
                self._q(
                    "SELECT c.document_id, d.filename, c.page, c.content, "
                    "1 - (c.embedding <=> %s::vector) AS similarity "
                    "FROM {s}.chunks c JOIN {s}.documents d ON d.id = c.document_id "
                    "WHERE c.user_id = %s ORDER BY c.embedding <=> %s::vector LIMIT %s"
                ),
                (list(embedding), user_id, list(embedding), limit),
            ).fetchall()
        return [ChunkHit(int(r[0]), r[1], int(r[2]), r[3], float(r[4])) for r in rows]

    # --- metrics ---------------------------------------------------------------------------

    def record_interaction(
        self,
        user_id: int,
        *,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: int,
        tool_calls: int,
        blocked: bool = False,
        conversation_id: str | None = None,
        cost_usd: float | None = None,
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                self._q(
                    "INSERT INTO {s}.interactions (user_id, model, prompt_tokens, "
                    "completion_tokens, latency_ms, tool_calls, blocked, conversation_id, "
                    "cost_usd) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)"
                ),
                (
                    user_id,
                    model,
                    prompt_tokens,
                    completion_tokens,
                    latency_ms,
                    tool_calls,
                    blocked,
                    conversation_id,
                    cost_usd,
                ),
            )

    def count_interactions(self, user_id: int, window_seconds: int) -> int:
        with self._conn() as conn:
            row = conn.execute(
                self._q(
                    "SELECT count(*) FROM {s}.interactions WHERE user_id = %s "
                    "AND created_at > now() - make_interval(secs => %s)"
                ),
                (user_id, window_seconds),
            ).fetchone()
        return int(row[0]) if row else 0

    def interactions(self, user_id: int, limit: int = 500) -> list[InteractionRow]:
        with self._conn() as conn:
            rows = conn.execute(
                self._q(
                    "SELECT created_at, model, prompt_tokens, completion_tokens, latency_ms, "
                    "tool_calls, blocked, conversation_id, cost_usd FROM {s}.interactions "
                    "WHERE user_id = %s "
                    "ORDER BY created_at DESC LIMIT %s"
                ),
                (user_id, limit),
            ).fetchall()
        return [InteractionRow(*r) for r in rows]

    # --- evals -----------------------------------------------------------------------------

    def record_eval(self, user_id: int, row: EvalRow) -> None:
        with self._conn() as conn:
            conn.execute(
                self._q(
                    "INSERT INTO {s}.eval_results (user_id, run_id, model, question, expected, "
                    "answer, score, reasoning, latency_ms) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)"
                ),
                (
                    user_id,
                    row.run_id,
                    row.model,
                    row.question,
                    row.expected,
                    row.answer,
                    row.score,
                    row.reasoning,
                    row.latency_ms,
                ),
            )

    def eval_results(self, user_id: int, limit: int = 200) -> list[EvalRow]:
        with self._conn() as conn:
            rows = conn.execute(
                self._q(
                    "SELECT run_id, created_at, model, question, expected, answer, score, "
                    "reasoning, latency_ms FROM {s}.eval_results WHERE user_id = %s "
                    "ORDER BY created_at DESC, id DESC LIMIT %s"
                ),
                (user_id, limit),
            ).fetchall()
        return [EvalRow(*r) for r in rows]
