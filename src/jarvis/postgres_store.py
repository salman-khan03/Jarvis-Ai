"""Notes stored in PostgreSQL (for example a free Neon database), for the hosted web app.

Behaves exactly like the JSON-file `MemoryStore`; `tests/test_note_stores.py` runs the same
contract tests against both.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import psycopg
from psycopg import sql

from jarvis.memory_store import MemoryStoreError, Note, new_note

DEFAULT_TABLE = "jarvis_notes"


class PostgresStore:
    """Opens a short-lived connection per operation.

    Serverless databases such as Neon close idle connections, so holding one open between
    chat messages would fail; a fresh connection per operation is simple and always valid.
    """

    def __init__(self, url: str, *, table: str = DEFAULT_TABLE, connect_timeout: int = 10) -> None:
        self._url = url
        self._table_name = table
        self._table = sql.Identifier(table)
        self._connect_timeout = connect_timeout
        self._schema_ready = False

    def __repr__(self) -> str:
        # Never show the connection URL: it contains the database password.
        return f"PostgresStore(table={self._table_name!r})"

    @contextmanager
    def _cursor(self) -> Iterator[psycopg.Cursor[tuple[str, str, str]]]:
        try:
            with (
                psycopg.connect(
                    self._url, autocommit=True, connect_timeout=self._connect_timeout
                ) as conn,
                conn.cursor() as cur,
            ):
                if not self._schema_ready:
                    cur.execute(
                        sql.SQL(
                            "CREATE TABLE IF NOT EXISTS {} ("
                            " seq bigserial PRIMARY KEY,"
                            " id text NOT NULL UNIQUE,"
                            " text text NOT NULL,"
                            " created_at text NOT NULL)"
                        ).format(self._table)
                    )
                    self._schema_ready = True
                yield cur
        except psycopg.Error as exc:
            # psycopg messages name the host and database but never the password.
            raise MemoryStoreError(f"notes database error: {exc}".strip()) from exc

    def all(self) -> list[Note]:
        with self._cursor() as cur:
            cur.execute(
                sql.SQL("SELECT id, text, created_at FROM {} ORDER BY seq").format(self._table)
            )
            return [Note(*row) for row in cur.fetchall()]

    def add(self, text: str) -> Note:
        note = new_note(text)
        with self._cursor() as cur:
            cur.execute(
                sql.SQL("INSERT INTO {} (id, text, created_at) VALUES (%s, %s, %s)").format(
                    self._table
                ),
                (note.id, note.text, note.created_at),
            )
        return note

    def search(self, query: str = "", limit: int = 20) -> list[Note]:
        """Notes containing every word of `query` (case-insensitive), newest first."""
        words = query.lower().split()
        # strpos, not LIKE, so `%` and `_` in a query match literally, as in MemoryStore.
        conditions = [sql.SQL("strpos(lower(text), %s) > 0") for _ in words]
        where = sql.SQL(" WHERE ") + sql.SQL(" AND ").join(conditions) if words else sql.SQL("")
        with self._cursor() as cur:
            cur.execute(
                sql.SQL("SELECT id, text, created_at FROM {}{} ORDER BY seq DESC LIMIT %s").format(
                    self._table, where
                ),
                [*words, max(limit, 0)],
            )
            return [Note(*row) for row in cur.fetchall()]

    def delete(self, note_id: str) -> bool:
        with self._cursor() as cur:
            cur.execute(sql.SQL("DELETE FROM {} WHERE id = %s").format(self._table), (note_id,))
            return cur.rowcount > 0
