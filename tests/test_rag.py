import io
import re

import pytest
from pypdf import PdfWriter

from jarvis.db import Database
from jarvis.rag import (
    MAX_PAGES,
    MAX_UPLOAD_BYTES,
    IngestError,
    KnowledgeBase,
    chunk_text,
    extract_pages,
    safe_filename,
)
from tests.conftest import fake_embed, new_user


def make_pdf(pages: list[str]) -> bytes:
    """A minimal valid PDF with one line of Helvetica text per page."""
    objects: list[bytes] = []
    n = len(pages)
    font_id = 3
    page_ids = [4 + 2 * i for i in range(n)]
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    kids = " ".join(f"{p} 0 R" for p in page_ids)
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, text in enumerate(pages):
        content = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {page_ids[i] + 1} 0 R >>".encode()
        )
        objects.append(b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream")
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(out.tell())
        out.write(f"{number} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        out.write(f"{offset:010d} 00000 n \n".encode())
    out.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    )
    return out.getvalue()


def blank_pdf(pages: int, password: str | None = None) -> bytes:
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=200, height=200)
    if password:
        writer.encrypt(password)
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def test_chunks_respect_size_overlap_and_word_boundaries() -> None:
    words = " ".join(f"word{i}" for i in range(400))
    chunks = chunk_text(words, size=200, overlap=50)
    assert all(len(c) <= 200 for c in chunks)
    assert all(not c.startswith(" ") and not c.endswith(" ") for c in chunks)
    assert chunks[0].split()[0] == "word0"
    assert chunks[-1].split()[-1] == "word399"
    # Neighbours overlap, so nothing falls between two chunks.
    assert chunks[0].split()[-1] in chunks[1]


def test_chunking_edge_cases() -> None:
    assert chunk_text("") == []
    assert chunk_text("  short   text  ") == ["short text"]
    assert chunk_text("x" * 250, size=100, overlap=10)[0] == "x" * 100  # no space to break at
    with pytest.raises(ValueError, match="overlap"):
        chunk_text("abc", size=10, overlap=10)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("../../etc/passwd", "passwd"),
        ("C:\\Users\\me\\notes.md", "notes.md"),
        ("report <final>.pdf", "report _final_.pdf"),
        ("...", "document"),
    ],
)
def test_safe_filename(raw: str, expected: str) -> None:
    assert safe_filename(raw) == expected


def test_extract_text_files() -> None:
    assert extract_pages("notes.md", b"# Title\n\nBody") == [(1, "# Title\n\nBody")]
    assert extract_pages("bad.txt", b"caf\xe9")[0][1] == "caf\ufffd"  # undecodable bytes replaced


def test_extract_pdf_pages_keeps_page_numbers() -> None:
    pages = extract_pages("deck.pdf", make_pdf(["Arc reactor specs", "", "Suit telemetry"]))
    assert pages == [(1, "Arc reactor specs"), (3, "Suit telemetry")]


@pytest.mark.parametrize(
    ("filename", "data", "message"),
    [
        ("big.txt", b"x" * (MAX_UPLOAD_BYTES + 1), "larger than"),
        ("virus.exe", b"MZ", "Unsupported file type .exe"),
        ("noext", b"text", "Unsupported file type (none)"),
        ("empty.txt", b"   \n ", "No text found"),
        ("broken.pdf", b"%PDF-1.4 garbage", "Could not read"),
        ("blank.pdf", blank_pdf(1), "No text found"),
        ("locked.pdf", blank_pdf(1, password="secret"), "password-protected"),
        ("huge.pdf", blank_pdf(MAX_PAGES + 1), f"more than {MAX_PAGES} pages"),
    ],
)
def test_extract_rejects_bad_input(filename: str, data: bytes, message: str) -> None:
    with pytest.raises(IngestError, match=re.escape(message)):
        extract_pages(filename, data)


def test_knowledge_base_ingest_search_delete(db: Database) -> None:
    kb = KnowledgeBase(db, new_user(db), fake_embed)
    pdf = make_pdf(["The Mark 42 armor uses prehensile propulsion", "Lab access code policy"])
    result = kb.ingest("../suits/mark42.pdf", pdf)
    assert (result.filename, result.pages, result.chunks) == ("mark42.pdf", 2, 2)

    hits = kb.search("prehensile propulsion armor", limit=1)
    assert (hits[0].filename, hits[0].page) == ("mark42.pdf", 1)
    assert kb.search("   ") == []
    assert [d.filename for d in kb.documents()] == ["mark42.pdf"]

    other = KnowledgeBase(db, new_user(db), fake_embed)
    assert other.search("prehensile propulsion armor") == []
    assert other.delete(result.document_id) is False
    assert kb.delete(result.document_id) is True
    assert kb.documents() == []
