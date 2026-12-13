"""Long-term notes for one web-app user, in Postgres, recalled by meaning rather than keywords."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from jarvis.db import Database, NoteRow
from jarvis.embeddings import Embedder
from jarvis.memory_store import Note


class PgMemoryStore:
    """A `NoteStore` scoped to one user: notes are only ever read or written for `user_id`."""

    def __init__(self, db: Database, user_id: int, embed: Embedder) -> None:
        self.db = db
        self.user_id = user_id
        self.embed = embed

    def add(self, text: str) -> Note:
        text = text.strip()
        if not text:
            raise ValueError("note text must not be empty")
        row = NoteRow(
            id=uuid.uuid4().hex[:8],
            text=text,
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        self.db.add_note(self.user_id, row, self.embed([text])[0])
        return Note(row.id, row.text, row.created_at)

    def search(self, query: str = "", limit: int = 20) -> list[Note]:
        """Most similar notes first; with an empty query, the newest notes."""
        query = query.strip()
        if query:
            rows = self.db.similar_notes(self.user_id, self.embed([query])[0], limit)
        else:
            rows = self.db.recent_notes(self.user_id, limit)
        return [Note(r.id, r.text, r.created_at) for r in rows]

    def all(self) -> list[Note]:
        return self.search(limit=1000)

    def delete(self, note_id: str) -> bool:
        return self.db.delete_note(self.user_id, note_id)
