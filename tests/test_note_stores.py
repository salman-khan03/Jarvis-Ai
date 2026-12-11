"""One contract, three stores: the JSON file, memory and Postgres must behave identically.

The Postgres cases run when JARVIS_TEST_DATABASE_URL points at a database they may create
tables in (CI starts one); otherwise they are skipped.
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import psycopg
import pytest

from jarvis.config import ConfigError, Settings
from jarvis.memory_store import (
    InMemoryStore,
    MemoryStore,
    MemoryStoreError,
    NoteStore,
    open_store,
)
from jarvis.postgres_store import PostgresStore

TEST_DATABASE_URL = os.environ.get("JARVIS_TEST_DATABASE_URL", "")
needs_postgres = pytest.mark.skipif(
    not TEST_DATABASE_URL, reason="set JARVIS_TEST_DATABASE_URL to run the Postgres tests"
)

StoreFactory = Callable[[], NoteStore]


@pytest.fixture
def pg_table() -> Iterator[str]:
    """A table name unique to one test, dropped afterwards."""
    table = f"jarvis_notes_test_{uuid.uuid4().hex[:8]}"
    yield table
    with psycopg.connect(TEST_DATABASE_URL, autocommit=True) as conn:
        conn.execute(
            psycopg.sql.SQL("DROP TABLE IF EXISTS {}").format(psycopg.sql.Identifier(table))
        )


@pytest.fixture(params=["json", "memory", pytest.param("postgres", marks=needs_postgres)])
def make_store(request: pytest.FixtureRequest, tmp_path: Path) -> StoreFactory:
    """Returns a factory, so a test can open a second store on the same data."""
    if request.param == "json":
        return lambda: MemoryStore(tmp_path / "memory.json")
    if request.param == "memory":
        shared = InMemoryStore()  # "another instance" is the same object: it lives in memory
        return lambda: shared
    table = request.getfixturevalue("pg_table")
    return lambda: PostgresStore(TEST_DATABASE_URL, table=table)


def test_starts_empty(make_store: StoreFactory) -> None:
    store = make_store()
    assert store.all() == []
    assert store.search() == []


def test_notes_persist_across_instances(make_store: StoreFactory) -> None:
    note = make_store().add("  Passport expires in March 2029  ")
    assert note.text == "Passport expires in March 2029"
    assert make_store().all() == [note]


def test_blank_text_is_rejected(make_store: StoreFactory) -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        make_store().add("   ")


def test_search_matches_every_word_newest_first(make_store: StoreFactory) -> None:
    store = make_store()
    old = store.add("Coffee: oat milk flat white")
    store.add("Tea: green, no sugar")
    new = store.add("Coffee beans from the market")
    assert store.search("COFFEE") == [new, old]
    assert store.search("coffee milk") == [old]
    assert store.search("coffee tea") == []
    assert [n.id for n in store.search(limit=2)] == [new.id, store.search()[1].id]


def test_search_treats_wildcards_literally(make_store: StoreFactory) -> None:
    store = make_store()
    store.add("Budget is 100% spent")
    store.add("snake_case naming")
    store.add("plain note")
    assert [n.text for n in store.search("%")] == ["Budget is 100% spent"]
    assert [n.text for n in store.search("_")] == ["snake_case naming"]


def test_delete(make_store: StoreFactory) -> None:
    store = make_store()
    keep = store.add("keep me")
    drop = store.add("drop me")
    assert store.delete(drop.id) is True
    assert store.delete(drop.id) is False
    assert make_store().all() == [keep]


def test_postgres_errors_do_not_leak_the_password() -> None:
    store = PostgresStore(
        "postgresql://jarvis:s3cret-pw@127.0.0.1:1/notes", connect_timeout=2, table="t"
    )
    assert "s3cret-pw" not in repr(store)
    with pytest.raises(MemoryStoreError, match="notes database error") as caught:
        store.all()
    assert "s3cret-pw" not in str(caught.value)


def test_open_store_picks_json_by_default(tmp_path: Path) -> None:
    store = open_store(Settings.from_env({"JARVIS_HOME": str(tmp_path)}))
    assert isinstance(store, MemoryStore)
    assert store.path == tmp_path / "memory.json"


def test_open_store_picks_postgres_when_configured() -> None:
    settings = Settings.from_env({"JARVIS_DATABASE_URL": "postgresql://u:p@db.example/notes"})
    assert isinstance(open_store(settings), PostgresStore)


def test_open_store_explains_a_missing_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    monkeypatch.setitem(sys.modules, "jarvis.postgres_store", None)  # makes the import fail
    settings = Settings.from_env({"JARVIS_DATABASE_URL": "postgresql://u:p@db.example/notes"})
    with pytest.raises(ConfigError, match="uv sync --extra postgres"):
        open_store(settings)
