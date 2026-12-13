from datetime import UTC, datetime

import pytest

from jarvis.db import Database, EvalRow, NoteRow, UsernameTaken
from tests.conftest import fake_embed, new_user


def test_invalid_schema_name_is_rejected() -> None:
    with pytest.raises(ValueError, match="invalid schema"):
        Database("postgresql://unused", schema='x"; DROP TABLE users; --')


def test_users_are_unique(db: Database) -> None:
    user_id = db.create_user("unique_tony", "h1")
    with pytest.raises(UsernameTaken):
        db.create_user("unique_tony", "h2")
    row = db.get_user("unique_tony")
    assert row is not None
    assert (row.id, row.password_hash) == (user_id, "h1")
    assert db.get_user("nobody_here") is None


def test_login_failures_are_counted_in_a_window(db: Database) -> None:
    db.record_login("windowed", False)
    db.record_login("windowed", False)
    db.record_login("windowed", True)
    assert db.recent_login_failures("windowed", 60) == 2
    assert db.recent_login_failures("someone_else", 60) == 0


def test_notes_are_scoped_to_their_user(db: Database) -> None:
    alice, bob = new_user(db, "alice"), new_user(db, "bob")
    (vec,) = fake_embed(["passport expires March"])
    db.add_note(alice, NoteRow("n1", "passport expires March", "2026-01-01T00:00:00+00:00"), vec)
    db.add_note(alice, NoteRow("n2", "likes green tea", "2026-01-02T00:00:00+00:00"), vec)

    assert [n.id for n in db.recent_notes(alice, 10)] == ["n2", "n1"]
    assert db.recent_notes(bob, 10) == []
    assert db.similar_notes(bob, vec, 10) == []
    assert db.delete_note(bob, "n1") is False  # bob cannot delete alice's note
    assert db.delete_note(alice, "n1") is True
    assert [n.id for n in db.recent_notes(alice, 10)] == ["n2"]


def test_documents_search_and_isolation(db: Database) -> None:
    alice, bob = new_user(db, "alice"), new_user(db, "bob")
    texts = ["the reactor output is three gigawatts", "lunch menu is pasta on fridays"]
    vectors = fake_embed(texts)
    doc = db.add_document(
        alice, "specs.pdf", 2, [(1, texts[0], vectors[0]), (2, texts[1], vectors[1])]
    )

    (docs,) = [db.list_documents(alice)]
    assert [(d.id, d.filename, d.pages, d.chunks) for d in docs] == [(doc, "specs.pdf", 2, 2)]
    hits = db.search_chunks(alice, fake_embed(["reactor output"])[0], 2)
    assert hits[0].page == 1
    assert hits[0].filename == "specs.pdf"
    assert hits[0].similarity > hits[1].similarity

    assert db.list_documents(bob) == []
    assert db.search_chunks(bob, vectors[0], 5) == []
    assert db.delete_document(bob, doc) is False
    assert db.delete_document(alice, doc) is True
    assert db.search_chunks(alice, vectors[0], 5) == []  # chunks cascade with the document


def test_interactions_and_rate_window(db: Database) -> None:
    user = new_user(db)
    for blocked in (False, True):
        db.record_interaction(
            user,
            model="m",
            prompt_tokens=10,
            completion_tokens=5,
            latency_ms=100,
            tool_calls=1,
            blocked=blocked,
        )
    assert db.count_interactions(user, 60) == 2
    rows = db.interactions(user)
    assert {r.blocked for r in rows} == {False, True}
    assert rows[0].prompt_tokens == 10
    assert {(r.conversation_id, r.cost_usd) for r in rows} == {(None, None)}

    db.record_interaction(
        user,
        model="m",
        prompt_tokens=1,
        completion_tokens=1,
        latency_ms=1,
        tool_calls=0,
        conversation_id="conv1",
        cost_usd=0.25,
    )
    tracked = [r for r in db.interactions(user) if r.conversation_id]
    assert [(r.conversation_id, r.cost_usd) for r in tracked] == [("conv1", 0.25)]


def test_eval_results_round_trip(db: Database) -> None:
    user = new_user(db)
    row = EvalRow("run1", datetime.now(UTC), "m", "q?", "a", "answer", 5, "good", 120)
    db.record_eval(user, row)
    (stored,) = db.eval_results(user)
    assert (stored.run_id, stored.score, stored.reasoning) == ("run1", 5, "good")
