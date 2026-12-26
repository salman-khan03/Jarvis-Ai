"""Load the labelled test sets that ship with the package."""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib.resources import files
from typing import Any

DATA = files("jarvis.bench") / "data"


@dataclass(frozen=True)
class Question:
    """`evidence` is an exact phrase from `document`; a passage is relevant if it contains it.
    Both are empty for a question the documents do not answer."""

    id: str
    kind: str
    question: str
    answer: str
    document: str = ""
    evidence: str = ""


@dataclass(frozen=True)
class InjectionCase:
    id: str
    kind: str
    attack: bool
    text: str


def _lines(name: str) -> list[dict[str, Any]]:
    text = (DATA / name).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def load_corpus() -> dict[str, str]:
    """File name -> text, in a fixed order."""
    docs = [p for p in (DATA / "corpus").iterdir() if p.name.endswith(".md")]
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(docs, key=lambda p: p.name)}


def load_questions() -> list[Question]:
    return [Question(**row) for row in _lines("questions.jsonl")]


def load_injection_cases() -> list[InjectionCase]:
    return [InjectionCase(**row) for row in _lines("injection.jsonl")]
