from pathlib import Path

import pytest

from jarvis.memory_store import MemoryStore, MemoryStoreError


def test_empty_when_file_missing(tmp_path: Path) -> None:
    assert MemoryStore(tmp_path / "memory.json").all() == []


def test_add_persists_across_instances(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "memory.json"
    note = MemoryStore(path).add("  Favourite colour is green  ")
    assert note.text == "Favourite colour is green"
    assert len(note.id) == 8
    assert MemoryStore(path).all() == [note]


def test_add_rejects_blank_text(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="empty"):
        MemoryStore(tmp_path / "memory.json").add("   ")


def test_search_matches_every_word_newest_first(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory.json")
    first = store.add("Dentist appointment on Friday")
    second = store.add("Friday standup moved to 10am")
    store.add("Likes green tea")
    assert store.search("friday") == [second, first]
    assert store.search("FRIDAY dentist") == [first]
    assert store.search("coffee") == []
    assert len(store.search()) == 3
    assert len(store.search(limit=1)) == 1


def test_delete(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory.json")
    keep = store.add("keep me")
    drop = store.add("drop me")
    assert store.delete(drop.id) is True
    assert store.delete(drop.id) is False
    assert store.all() == [keep]


def test_corrupt_file_raises_clear_error(tmp_path: Path) -> None:
    path = tmp_path / "memory.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(MemoryStoreError, match="could not read"):
        MemoryStore(path).all()


def test_write_failure_raises_clear_error(tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("a file where a directory should be", encoding="utf-8")
    with pytest.raises(MemoryStoreError, match="could not write"):
        MemoryStore(blocker / "memory.json").add("note")
