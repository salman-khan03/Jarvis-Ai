"""A small persistent note store backed by a JSON file."""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol


class MemoryStoreError(RuntimeError):
    """Raised when the memory file cannot be read or written."""


@dataclass(frozen=True)
class Note:
    id: str
    text: str
    created_at: str


class NoteStore(Protocol):
    """What the memory tools need; met by the JSON `MemoryStore` and the Postgres store."""

    def add(self, text: str) -> Note: ...

    def search(self, query: str = "", limit: int = 20) -> list[Note]: ...

    def delete(self, note_id: str) -> bool: ...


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
        text = text.strip()
        if not text:
            raise ValueError("note text must not be empty")
        note = Note(
            id=uuid.uuid4().hex[:8],
            text=text,
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        self._write([*self.all(), note])
        return note

    def search(self, query: str = "", limit: int = 20) -> list[Note]:
        """Notes containing every word of `query` (case-insensitive), newest first."""
        words = query.lower().split()
        matches = [n for n in self.all() if all(w in n.text.lower() for w in words)]
        return list(reversed(matches))[:limit]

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
