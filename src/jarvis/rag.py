"""Retrieval-augmented generation: ingest a user's documents and find passages to cite."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import PurePath
from typing import Protocol

from jarvis.db import ChunkHit, Database, DocumentRow
from jarvis.embeddings import Embedder

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PAGES = 300
CHUNK_CHARS = 900
CHUNK_OVERLAP = 150
SUPPORTED_TYPES = (".pdf", ".txt", ".md")
_EMBED_BATCH = 64


class IngestError(ValueError):
    """A document that cannot be ingested; the message is safe to show to the user."""


@dataclass(frozen=True)
class IngestResult:
    document_id: int
    filename: str
    pages: int
    chunks: int


def safe_filename(name: str) -> str:
    """The base name only, with unusual characters replaced; never a path."""
    base = PurePath(name.replace("\\", "/")).name
    cleaned = re.sub(r"[^A-Za-z0-9._ -]", "_", base).strip(" .")
    return cleaned[:120] or "document"


def extract_pages(filename: str, data: bytes) -> list[tuple[int, str]]:
    """(page number, text) for each non-empty page. Text files count as one page."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise IngestError(f"{filename} is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
    suffix = PurePath(filename).suffix.lower()
    if suffix not in SUPPORTED_TYPES:
        raise IngestError(f"Unsupported file type {suffix or '(none)'}; use PDF, TXT or MD.")
    if suffix == ".pdf":
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError

        try:
            reader = PdfReader(io.BytesIO(data))
            if reader.is_encrypted:
                raise IngestError(f"{filename} is password-protected.")
            if len(reader.pages) > MAX_PAGES:
                raise IngestError(f"{filename} has more than {MAX_PAGES} pages.")
            pages = [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
        except (PdfReadError, ValueError, KeyError, TypeError) as exc:
            if isinstance(exc, IngestError):
                raise
            raise IngestError(f"Could not read {filename} as a PDF.") from None
    else:
        pages = [(1, data.decode("utf-8", errors="replace"))]
    pages = [(n, text.strip()) for n, text in pages if text.strip()]
    if not pages:
        raise IngestError(f"No text found in {filename} (scanned PDFs need OCR first).")
    return pages


def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split into chunks of at most `size` characters, breaking at whitespace where possible,
    with `overlap` characters repeated between neighbours so no sentence is lost at a cut."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = re.sub(r"\s+", " ", text).strip()
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start + size // 2, end)
            if cut != -1:
                end = cut
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


class PassageSearch(Protocol):
    """What the search_documents tool needs: a `KnowledgeBase`, or the benchmark's index."""

    def search(self, query: str, limit: int = 4) -> list[ChunkHit]: ...


class KnowledgeBase:
    """One user's documents. Every read and write is scoped to `user_id`."""

    def __init__(self, db: Database, user_id: int, embed: Embedder) -> None:
        self.db = db
        self.user_id = user_id
        self.embed = embed

    def ingest(self, filename: str, data: bytes) -> IngestResult:
        filename = safe_filename(filename)
        pages = extract_pages(filename, data)
        pieces = [(page, chunk) for page, text in pages for chunk in chunk_text(text)]
        vectors: list[list[float]] = []
        for i in range(0, len(pieces), _EMBED_BATCH):
            vectors += self.embed([text for _, text in pieces[i : i + _EMBED_BATCH]])
        rows = [(page, text, vec) for (page, text), vec in zip(pieces, vectors, strict=True)]
        doc_id = self.db.add_document(self.user_id, filename, len(pages), rows)
        return IngestResult(doc_id, filename, len(pages), len(rows))

    def search(self, query: str, limit: int = 4) -> list[ChunkHit]:
        if not query.strip():
            return []
        return self.db.search_chunks(self.user_id, self.embed([query])[0], limit)

    def documents(self) -> list[DocumentRow]:
        return self.db.list_documents(self.user_id)

    def delete(self, document_id: int) -> bool:
        return self.db.delete_document(self.user_id, document_id)
