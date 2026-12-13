"""Shared fixtures.

Database tests need Postgres with pgvector. Set JARVIS_TEST_DATABASE_URL to run them; each
test session creates its own throwaway schema (`jarvis_test_<random>`) and drops it at the
end, so it never touches the app's real tables. Without the variable they are skipped.
"""

from __future__ import annotations

import hashlib
import math
import os
import re
import uuid
from collections.abc import Iterator, Sequence
from types import SimpleNamespace
from typing import Any

import pytest
from argon2 import PasswordHasher

from jarvis.db import EMBEDDING_DIMS, Database


def fake_embed(texts: Sequence[str]) -> list[list[float]]:
    """Deterministic bag-of-words vectors: texts sharing words are similar, like real ones."""
    vectors = []
    for text in texts:
        vec = [0.0] * EMBEDDING_DIMS
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % EMBEDDING_DIMS] += 1.0
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        vectors.append([x / norm for x in vec])
    return vectors


@pytest.fixture(scope="session")
def database() -> Iterator[Database]:
    url = os.environ.get("JARVIS_TEST_DATABASE_URL")
    if not url:
        pytest.skip("set JARVIS_TEST_DATABASE_URL to run database tests")
    db = Database(url, schema=f"jarvis_test_{uuid.uuid4().hex[:10]}", max_size=3)
    db.migrate()
    try:
        yield db
    finally:
        db.close()
        db.drop_schema()


@pytest.fixture
def db(database: Database) -> Database:
    return database


@pytest.fixture
def fast_hasher() -> PasswordHasher:
    # Minimal cost parameters keep the suite fast; production uses argon2's defaults.
    return PasswordHasher(time_cost=1, memory_cost=8, parallelism=1)


def new_user(db: Database, prefix: str = "user") -> int:
    return db.create_user(f"{prefix}_{uuid.uuid4().hex[:8]}", "hash")


def completion(content: str) -> Any:
    """A non-streamed chat completion with one message, as the SDK returns it."""
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


class ScriptedClient:
    """Non-streaming fake: `chat.completions.create` returns the next scripted completion."""

    def __init__(self, contents: Sequence[str | Exception]) -> None:
        self.contents = list(contents)
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        item = self.contents.pop(0)
        if isinstance(item, Exception):
            raise item
        return completion(item)
