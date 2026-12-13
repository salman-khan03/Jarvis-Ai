import pytest

from jarvis.db import Database
from jarvis.pg_memory import PgMemoryStore
from tests.conftest import fake_embed, new_user


def test_add_search_and_delete(db: Database) -> None:
    store = PgMemoryStore(db, new_user(db), fake_embed)
    passport = store.add("  My passport expires in March 2029  ")
    tea = store.add("I prefer green tea over coffee")

    assert passport.text == "My passport expires in March 2029"
    assert store.search("when does my passport expire", limit=1) == [passport]
    assert store.search("tea or coffee", limit=1) == [tea]
    assert [n.id for n in store.search()] == [tea.id, passport.id]  # empty query: newest
    assert {n.id for n in store.all()} == {tea.id, passport.id}
    assert store.delete(passport.id) is True
    assert store.delete(passport.id) is False
    assert store.all() == [tea]


def test_newest_first_even_within_one_second(db: Database) -> None:
    store = PgMemoryStore(db, new_user(db), fake_embed)
    notes = [store.add(f"fact number {i}") for i in range(6)]  # all within the same second
    assert [n.id for n in store.search()] == [n.id for n in reversed(notes)]


def test_blank_note_is_rejected(db: Database) -> None:
    with pytest.raises(ValueError, match="empty"):
        PgMemoryStore(db, new_user(db), fake_embed).add("   ")


def test_users_do_not_see_each_others_notes(db: Database) -> None:
    alice = PgMemoryStore(db, new_user(db), fake_embed)
    bob = PgMemoryStore(db, new_user(db), fake_embed)
    note = alice.add("secret project codename")
    assert bob.search("secret project codename") == []
    assert bob.delete(note.id) is False
