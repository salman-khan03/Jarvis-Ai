"""The user's documents, split into chunks and kept in a vector store Jarvis can search.

Two stores implement the same interface:

- `PineconeDocumentStore`: a Pinecone index with integrated embedding. Pinecone embeds each
  chunk on write and each query on search with a hosted model, so search matches meaning,
  not just words. Used when `PINECONE_API_KEY` is set.
- `LocalDocumentStore`: no service and no model download. Chunks become hashed
  bag-of-words vectors compared by cosine similarity, so it matches shared words, not
  meaning. Used for the command line without Pinecone, for tests and for the public demo.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

from jarvis.config import ConfigError

if TYPE_CHECKING:
    from jarvis.config import Settings

_T = TypeVar("_T")

CHUNK_CHARS = 1200
_SPACE = re.compile(r"\s")
CHUNK_OVERLAP = 150


class DocumentStoreError(RuntimeError):
    """Raised when the document store cannot be read or written."""


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    text: str


@dataclass(frozen=True)
class Hit:
    source: str
    text: str
    score: float


def source_key(source: str) -> str:
    """A short ASCII id prefix for a source name. Pinecone ids must be ASCII."""
    return hashlib.sha256(source.encode()).hexdigest()[:16]


def split_text(text: str, max_chars: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into chunks of at most `max_chars`, preferring paragraph, line and word
    boundaries. Consecutive chunks share up to `overlap` characters so an answer that
    straddles a boundary is still found whole in one of them."""
    if not 0 <= overlap < max_chars:
        raise ValueError("overlap must be at least 0 and less than max_chars")
    text = text.strip()
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            window = text[start:end]
            for sep in ("\n\n", "\n", " "):
                cut = window.rfind(sep)
                if cut > max_chars // 2:
                    end = start + cut
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        next_start = max(end - overlap, start + 1)
        if not text[next_start - 1].isspace():
            # Start the overlap at a word, not in the middle of one.
            space = _SPACE.search(text, next_start, end)
            if space:
                next_start = space.end()
        start = next_start
    return chunks


def make_chunks(source: str, text: str) -> list[Chunk]:
    source = source.strip()
    if not source:
        raise ValueError("document name must not be empty")
    pieces = split_text(text)
    if not pieces:
        raise ValueError(f"{source} has no text to add")
    key = source_key(source)
    return [Chunk(f"{key}#{i:05d}", source, piece) for i, piece in enumerate(pieces)]


class DocumentStore(Protocol):
    """Where document chunks live. Every implementation must behave the same way."""

    @property
    def backend(self) -> str:
        """A short description for people, such as "Pinecone index jarvis-docs"."""
        ...

    def add(self, source: str, text: str) -> int:
        """Add a document, replacing any earlier one with the same name. Returns its
        number of chunks."""
        ...

    def search(self, query: str, top_k: int = 5) -> list[Hit]:
        """The chunks most relevant to `query`, best first."""
        ...

    def delete(self, source: str) -> int:
        """Remove a document. Returns the number of chunks removed (0 if it was absent)."""
        ...


def open_documents(settings: Settings) -> DocumentStore:
    """Pinecone when PINECONE_API_KEY is set, otherwise the local file in JARVIS_HOME."""
    if settings.pinecone_api_key is None:
        return LocalDocumentStore(settings.documents_path)
    try:
        import pinecone  # noqa: F401
    except ImportError:
        raise ConfigError(
            "PINECONE_API_KEY is set but the Pinecone SDK is not installed; "
            "run `uv sync --extra pinecone`"
        ) from None
    return PineconeDocumentStore.connect(
        settings.pinecone_api_key, settings.pinecone_index, settings.pinecone_namespace
    )


# --- Local store ---------------------------------------------------------------------------

DIMENSIONS = 2**18
_WORD = re.compile(r"\w+")


def embed(text: str) -> dict[int, float]:
    """A unit-length sparse vector of hashed words and word pairs (the hashing trick).

    Deterministic across processes, unlike Python's salted `hash()`.
    """
    words = _WORD.findall(text.lower())
    features = words + [f"{a} {b}" for a, b in itertools.pairwise(words)]
    vector: dict[int, float] = {}
    for feature in features:
        digest = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        number = int.from_bytes(digest, "big")
        index = number % DIMENSIONS
        sign = 1.0 if number >> 63 else -1.0
        vector[index] = vector.get(index, 0.0) + sign
    norm = math.sqrt(sum(v * v for v in vector.values()))
    return {i: v / norm for i, v in vector.items() if v} if norm else {}


def cosine(a: dict[int, float], b: dict[int, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(v * b.get(i, 0.0) for i, v in a.items())


class LocalDocumentStore:
    """Chunks with hashed bag-of-words vectors, in memory and optionally in a JSON file."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._chunks: list[Chunk] | None = None if path is not None else []
        self._vectors: dict[str, dict[int, float]] = {}

    @property
    def backend(self) -> str:
        return f"local file {self.path}" if self.path is not None else "this browser tab only"

    def add(self, source: str, text: str) -> int:
        new = make_chunks(source, text)
        kept = [c for c in self._load() if c.source != new[0].source]
        self._save([*kept, *new])
        return len(new)

    def search(self, query: str, top_k: int = 5) -> list[Hit]:
        wanted = embed(query)
        scored = []
        for chunk in self._load():
            score = cosine(wanted, self._vector(chunk))
            if score > 0:
                scored.append(Hit(chunk.source, chunk.text, score))
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[: max(top_k, 0)]

    def delete(self, source: str) -> int:
        chunks = self._load()
        kept = [c for c in chunks if c.source != source]
        removed = len(chunks) - len(kept)
        if removed:
            self._save(kept)
        return removed

    def _vector(self, chunk: Chunk) -> dict[int, float]:
        if chunk.id not in self._vectors:
            self._vectors[chunk.id] = embed(chunk.text)
        return self._vectors[chunk.id]

    def _load(self) -> list[Chunk]:
        if self._chunks is not None:
            return self._chunks
        assert self.path is not None
        if not self.path.exists():
            self._chunks = []
            return self._chunks
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self._chunks = [Chunk(**item) for item in raw["chunks"]]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise DocumentStoreError(f"could not read documents file {self.path}: {exc}") from exc
        return self._chunks

    def _save(self, chunks: list[Chunk]) -> None:
        if self.path is not None:
            payload = json.dumps({"chunks": [asdict(c) for c in chunks]}, indent=1)
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                # Write to a temp file and rename, so a crash never leaves a half-written file.
                fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".docs-", suffix=".json")
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(payload)
                os.replace(tmp, self.path)
            except OSError as exc:
                raise DocumentStoreError(
                    f"could not write documents file {self.path}: {exc}"
                ) from exc
        self._chunks = chunks
        live = {c.id for c in chunks}
        self._vectors = {k: v for k, v in self._vectors.items() if k in live}


# --- Pinecone store ------------------------------------------------------------------------

TEXT_FIELD = "text"
EMBED_MODEL = "llama-text-embed-v2"
TEXT_SCHEMA = {"type": "string", "embed": {"model": EMBED_MODEL}}
# Pinecone's free Starter plan serves indexes in this one region.
CLOUD, REGION = "aws", "us-east-1"
UPSERT_BATCH = 20
DELETE_BATCH = 500


class PineconeDocumentStore:
    """Chunks in a Pinecone document index whose `text` field Pinecone embeds itself.

    Each chunk is a document `{"_id": "<source key>#<n>", "text": ..., "source": ...}`, so a
    document's chunks can be listed by id prefix. Pinecone applies writes asynchronously:
    a chunk can take a few seconds to become searchable.
    """

    def __init__(self, index: Any, index_name: str, namespace: str) -> None:
        # `index` is a `pinecone.Index`; typed loosely so tests can pass a fake.
        self._docs = index.documents
        self.index_name = index_name
        self.namespace = namespace

    @classmethod
    def connect(
        cls, api_key: str, index_name: str, namespace: str, client: Any = None
    ) -> PineconeDocumentStore:
        """Open the index, creating it on first use."""
        from pinecone import Pinecone
        from pinecone.errors.exceptions import PineconeError

        try:
            pc = client or Pinecone(api_key=api_key)
            if not pc.indexes.exists(index_name):
                pc.indexes.create(
                    name=index_name,
                    schema={"fields": {TEXT_FIELD: TEXT_SCHEMA}},
                    deployment={"deployment_type": "managed", "cloud": CLOUD, "region": REGION},
                )
            index = pc.index(name=index_name)
        except PineconeError as exc:
            raise DocumentStoreError(f"Pinecone error: {exc}") from exc
        return cls(index, index_name, namespace)

    @property
    def backend(self) -> str:
        return f"Pinecone index {self.index_name}"

    def add(self, source: str, text: str) -> int:
        chunks = make_chunks(source, text)
        with _pinecone_errors():
            old = set(self._ids(chunks[0].source))
            for batch in _batches(chunks, UPSERT_BATCH):
                self._docs.upsert(
                    namespace=self.namespace,
                    documents=[
                        {"_id": c.id, TEXT_FIELD: c.text, "source": c.source} for c in batch
                    ],
                )
            # Upserts overwrite chunks with the same id, so only delete the old chunks past
            # the new end. Deleting first could race the upsert, since both apply later.
            self._delete_ids(sorted(old - {c.id for c in chunks}))
        return len(chunks)

    def search(self, query: str, top_k: int = 5) -> list[Hit]:
        from pinecone.errors.exceptions import NotFoundError

        if not query.strip() or top_k <= 0:
            return []
        with _pinecone_errors():
            try:
                response = self._docs.search(
                    namespace=self.namespace,
                    score_by=[{"type": "embed", "field": TEXT_FIELD, "query": query}],
                    top_k=top_k,
                    include_fields=[TEXT_FIELD, "source"],
                )
            except NotFoundError:
                return []  # nothing has been written to this namespace yet
        return [
            Hit(str(m.get("source", "")), str(m.get(TEXT_FIELD, "")), float(m.score or 0.0))
            for m in response.matches
        ]

    def delete(self, source: str) -> int:
        with _pinecone_errors():
            ids = self._ids(source.strip())
            self._delete_ids(ids)
        return len(ids)

    def _ids(self, source: str) -> list[str]:
        from pinecone.errors.exceptions import NotFoundError

        try:
            listed = self._docs.list(namespace=self.namespace, prefix=f"{source_key(source)}#")
            return [entry.id for entry in listed]
        except NotFoundError:
            return []

    def _delete_ids(self, ids: list[str]) -> None:
        for batch in _batches(ids, DELETE_BATCH):
            self._docs.delete(namespace=self.namespace, ids=batch)


def _batches(items: list[_T], size: int) -> Iterator[list[_T]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


@contextmanager
def _pinecone_errors() -> Iterator[None]:
    """Report Pinecone failures as DocumentStoreError, which the app shows to the user."""
    from pinecone.errors.exceptions import PineconeError

    try:
        yield
    except PineconeError as exc:
        raise DocumentStoreError(f"Pinecone error: {exc}") from exc
