"""Long-term notes: the store interface, the JSON-file and in-memory stores, and choosing one."""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from jarvis.config import ConfigError

if TYPE_CHECKING:
    from jarvis.config import Settings


class MemoryStoreError(RuntimeError):
    """Raised when the memory file cannot be read or written."""


@dataclass(frozen=True)
class Note:
    id: str
    text: str
    created_at: str


def new_note(text: str) -> Note:
    """Validate note text and give it an id and a creation time."""
    text = text.strip()
    if not text:
        raise ValueError("note text must not be empty")
    return Note(
        id=uuid.uuid4().hex[:8],
        text=text,
        created_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )


def matching(notes: list[Note], query: str, limit: int) -> list[Note]:
    """The notes containing every word of `query` (case-insensitive), newest first."""
    words = query.lower().split()
    matches = [n for n in notes if all(w in n.text.lower() for w in words)]
    return list(reversed(matches))[: max(limit, 0)]


class NoteStore(Protocol):
    """Where notes live. Every implementation must behave the same way."""

    def all(self) -> list[Note]: ...

    def add(self, text: str) -> Note: ...

    def search(self, query: str = "", limit: int = 20) -> list[Note]:
        """Notes containing every word of `query` (case-insensitive), newest first."""
        ...

    def delete(self, note_id: str) -> bool: ...


def open_store(settings: Settings) -> NoteStore:
    """Postgres when JARVIS_DATABASE_URL is set, otherwise the JSON file in JARVIS_HOME."""
    if settings.database_url is None:
        return MemoryStore(settings.memory_path)
    try:
        from jarvis.postgres_store import PostgresStore
    except ImportError:
        raise ConfigError(
            "JARVIS_DATABASE_URL is set but the Postgres driver is not installed; "
            "run `uv sync --extra postgres`"
        ) from None
    return PostgresStore(settings.database_url)


class MemoryStore:
    """Notes Jarvis remembers between sessions, kept in one JSON file."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def all(self) -> list[Note]:
        if not self.path.exists():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            return [Note(**item) for item in raw["notes"]]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise MemoryStoreError(f"could not read memory file {self.path}: {exc}") from exc

    def add(self, text: str) -> Note:
        note = new_note(text)
        self._write([*self.all(), note])
        return note

    def search(self, query: str = "", limit: int = 20) -> list[Note]:
        """Notes containing every word of `query` (case-insensitive), newest first."""
        return matching(self.all(), query, limit)

    def delete(self, note_id: str) -> bool:
        notes = self.all()
        kept = [n for n in notes if n.id != note_id]
        if len(kept) == len(notes):
            return False
        self._write(kept)
        return True

    def _write(self, notes: list[Note]) -> None:
        payload = json.dumps({"notes": [asdict(n) for n in notes]}, indent=2)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Write to a temp file and rename, so a crash never leaves a half-written file.
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".memory-", suffix=".json")
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp, self.path)
        except OSError as exc:
            raise MemoryStoreError(f"could not write memory file {self.path}: {exc}") from exc


class InMemoryStore:
    """Notes that live only as long as this object: one per visitor in the public demo."""

    def __init__(self) -> None:
        self._notes: list[Note] = []

    def all(self) -> list[Note]:
        return list(self._notes)

    def add(self, text: str) -> Note:
        note = new_note(text)
        self._notes.append(note)
        return note

    def search(self, query: str = "", limit: int = 20) -> list[Note]:
        """Notes containing every word of `query` (case-insensitive), newest first."""
        return matching(self._notes, query, limit)

    def delete(self, note_id: str) -> bool:
        kept = [n for n in self._notes if n.id != note_id]
        deleted = len(kept) < len(self._notes)
        self._notes = kept
        return deleted
