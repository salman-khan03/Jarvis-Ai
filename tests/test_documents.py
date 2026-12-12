"""The document stores: chunking, the local vector store, and the Pinecone store on a fake."""

from __future__ import annotations

import itertools
import math
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from pinecone.errors.exceptions import UnauthorizedError

from jarvis.config import ConfigError, Settings
from jarvis.documents import (
    EMBED_MODEL,
    UPSERT_BATCH,
    DocumentStore,
    DocumentStoreError,
    LocalDocumentStore,
    PineconeDocumentStore,
    embed,
    make_chunks,
    open_documents,
    source_key,
    split_text,
)
from tests.pinecone_fakes import FakePinecone

PASTA = "Carbonara needs eggs, pecorino, guanciale and black pepper. Never add cream."
GARDEN = "Water the tomato plants every morning and feed them compost once a month."


# --- Chunking ------------------------------------------------------------------------------


def test_short_text_is_one_chunk() -> None:
    assert split_text("  hello world  ") == ["hello world"]
    assert split_text("   ") == []


def test_long_text_is_split_within_the_limit_with_overlap() -> None:
    words = [f"word{i}" for i in range(600)]
    chunks = split_text(" ".join(words), max_chars=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    # Every word survives, and consecutive chunks share some text.
    assert set(" ".join(chunks).split()) == set(words)
    for first, second in itertools.pairwise(chunks):
        assert first.split()[-1] in second.split()[:10]


def test_split_prefers_paragraph_breaks() -> None:
    text = "a" * 150 + "\n\n" + "b" * 150
    assert split_text(text, max_chars=200, overlap=0) == ["a" * 150, "b" * 150]


def test_split_cuts_text_without_spaces() -> None:
    assert split_text("x" * 250, max_chars=100, overlap=0) == ["x" * 100, "x" * 100, "x" * 50]


def test_split_rejects_a_bad_overlap() -> None:
    with pytest.raises(ValueError):
        split_text("text", max_chars=10, overlap=10)


def test_chunk_ids_are_ascii_and_grouped_by_source() -> None:
    chunks = make_chunks(" résumé.md ", "x" * 3000)
    assert len(chunks) > 1
    assert {c.source for c in chunks} == {"résumé.md"}
    assert all(c.id.isascii() and c.id.startswith(source_key("résumé.md") + "#") for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


@pytest.mark.parametrize(("source", "text"), [("", "text"), ("a.md", "  \n ")])
def test_chunks_need_a_name_and_text(source: str, text: str) -> None:
    with pytest.raises(ValueError):
        make_chunks(source, text)


def test_embedding_is_deterministic_and_unit_length() -> None:
    vector = embed("The quick brown fox")
    assert vector == embed("the QUICK brown fox!")
    assert math.isclose(math.sqrt(sum(v * v for v in vector.values())), 1.0)
    assert embed("") == {}


# --- The contract every store meets ---------------------------------------------------------

Factory = Callable[[Path], DocumentStore]


def _pinecone(_tmp: Path) -> DocumentStore:
    return PineconeDocumentStore.connect("key", "jarvis-docs", "default", client=FakePinecone())


STORES: dict[str, Factory] = {
    "memory": lambda _tmp: LocalDocumentStore(),
    "file": lambda tmp: LocalDocumentStore(tmp / "docs.json"),
    "pinecone": _pinecone,
}


@pytest.fixture(params=list(STORES))
def docs(request: pytest.FixtureRequest, tmp_path: Path) -> DocumentStore:
    store: DocumentStore = STORES[request.param](tmp_path)
    return store


def test_empty_store_finds_nothing(docs: DocumentStore) -> None:
    assert docs.search("anything") == []
    assert docs.delete("missing.md") == 0


def test_search_ranks_the_relevant_document_first(docs: DocumentStore) -> None:
    assert docs.add("pasta.md", PASTA) == 1
    docs.add("garden.md", GARDEN)
    hits = docs.search("what goes in carbonara? eggs and pecorino")
    assert hits[0].source == "pasta.md"
    assert hits[0].text == PASTA
    assert all(a.score >= b.score for a, b in itertools.pairwise(hits))
    assert len(docs.search("eggs compost", top_k=1)) == 1
    assert docs.search("eggs", top_k=0) == []


def test_adding_a_name_again_replaces_the_document(docs: DocumentStore) -> None:
    assert docs.add("notes.md", "zebra " * 1000) > 1
    assert docs.add("notes.md", "giraffe facts") == 1
    assert docs.search("zebra") == []
    assert [h.text for h in docs.search("giraffe")] == ["giraffe facts"]


def test_delete_removes_every_chunk(docs: DocumentStore) -> None:
    count = docs.add("long.md", "zebra " * 1000)
    docs.add("pasta.md", PASTA)
    assert docs.delete("long.md") == count
    assert docs.delete("long.md") == 0
    assert docs.search("zebra") == []
    assert docs.search("carbonara")[0].source == "pasta.md"


# --- Local file store ----------------------------------------------------------------------


def test_local_file_persists_between_instances(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "docs.json"
    LocalDocumentStore(path).add("pasta.md", PASTA)
    reopened = LocalDocumentStore(path)
    assert reopened.search("carbonara")[0].source == "pasta.md"
    assert reopened.backend == f"local file {path}"
    assert LocalDocumentStore().backend == "this browser tab only"


def test_local_file_that_is_corrupt_is_reported(tmp_path: Path) -> None:
    path = tmp_path / "docs.json"
    path.write_text("{not json")
    with pytest.raises(DocumentStoreError, match="could not read"):
        LocalDocumentStore(path).search("x")


def test_local_file_that_cannot_be_written_is_reported(tmp_path: Path) -> None:
    blocker = tmp_path / "file"
    blocker.write_text("")
    with pytest.raises(DocumentStoreError, match="could not write"):
        LocalDocumentStore(blocker / "docs.json").add("a.md", "text")


# --- Pinecone ------------------------------------------------------------------------------


def test_connect_creates_a_missing_index_with_integrated_embedding() -> None:
    client = FakePinecone()
    store = PineconeDocumentStore.connect("key", "my-docs", "ns", client=client)
    (created,) = client.indexes.created
    assert created["name"] == "my-docs"
    assert created["schema"]["fields"]["text"]["embed"] == {"model": EMBED_MODEL}
    assert created["deployment"]["region"] == "us-east-1"
    assert client.opened == ["my-docs"]
    assert store.backend == "Pinecone index my-docs"


def test_connect_reuses_an_existing_index() -> None:
    client = FakePinecone(existing={"my-docs"})
    PineconeDocumentStore.connect("key", "my-docs", "ns", client=client)
    assert client.indexes.created == []


def test_connect_reports_pinecone_errors() -> None:
    client = FakePinecone()
    client.indexes.fail = UnauthorizedError()
    with pytest.raises(DocumentStoreError, match="Pinecone error"):
        PineconeDocumentStore.connect("bad", "my-docs", "ns", client=client)


def test_pinecone_upserts_in_batches_and_keeps_namespaces_apart() -> None:
    client = FakePinecone()
    store = PineconeDocumentStore.connect("key", "docs", "alice", client=client)
    other = PineconeDocumentStore.connect("key", "docs", "bob", client=client)
    chunks = store.add("long.md", "zebra " * 6000)
    upserts = [kw for name, kw in client.documents.calls if name == "upsert"]
    assert len(upserts) == math.ceil(chunks / UPSERT_BATCH)
    assert {d["source"] for kw in upserts for d in kw["documents"]} == {"long.md"}
    assert other.search("zebra") == []


@pytest.mark.parametrize("operation", ["add", "search", "delete"])
def test_pinecone_errors_become_document_store_errors(operation: str) -> None:
    client = FakePinecone()
    store = PineconeDocumentStore.connect("key", "docs", "ns", client=client)
    store.add("a.md", "text")
    client.documents.fail = UnauthorizedError()
    with pytest.raises(DocumentStoreError, match="Pinecone error"):
        if operation == "add":
            store.add("b.md", "more text")
        elif operation == "search":
            store.search("text")
        else:
            store.delete("a.md")


# --- Choosing a store ----------------------------------------------------------------------


def test_open_documents_is_local_without_a_pinecone_key(tmp_path: Path) -> None:
    store = open_documents(Settings(home=tmp_path))
    assert isinstance(store, LocalDocumentStore)
    assert store.path == tmp_path / "documents.json"


def test_open_documents_uses_pinecone_with_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, str, str]] = []

    def connect(api_key: str, index: str, namespace: str) -> str:
        seen.append((api_key, index, namespace))
        return "store"

    monkeypatch.setattr(PineconeDocumentStore, "connect", connect)
    settings = Settings(pinecone_api_key="pk", pinecone_index="idx", pinecone_namespace="me")
    assert open_documents(settings) == "store"  # type: ignore[comparison-overlap]
    assert seen == [("pk", "idx", "me")]


def test_open_documents_without_the_sdk_says_how_to_install_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "pinecone", None)
    with pytest.raises(ConfigError, match="--extra pinecone"):
        open_documents(Settings(pinecone_api_key="pk"))
