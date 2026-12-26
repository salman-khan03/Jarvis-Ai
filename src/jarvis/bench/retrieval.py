"""Compare ways of finding the right passage.

- `vector`: embeddings of the passage text, as the app does today
- `vector+name`: the same, with the file name put in front of each passage before embedding
- `keyword`: BM25
- `hybrid`: `vector` and `keyword` combined by reciprocal rank fusion
- `hybrid+rerank`: the best of `hybrid`, reordered by a cross-encoder

Runs in memory with the app's own chunking and embedding model. The `vector` method ranks by
cosine similarity, as `Database.search_chunks` does, so its score describes the shipped app.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from jarvis.bench.dataset import Question
from jarvis.bench.metrics import mean_reciprocal_rank, recall_at
from jarvis.db import ChunkHit
from jarvis.embeddings import Embedder
from jarvis.rag import CHUNK_CHARS, CHUNK_OVERLAP, chunk_text

METHODS = ("vector", "vector+name", "keyword", "hybrid", "hybrid+rerank")
RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"  # ~80 MB, runs on CPU
RERANK_POOL = 20
RRF_K = 60  # the constant from the original reciprocal rank fusion paper
BM25_K1, BM25_B = 1.5, 0.75

Reranker = Callable[[str, Sequence[str]], list[float]]


class CrossEncoderReranker:
    """Scores (query, passage) pairs together. Loads the model on first use."""

    def __init__(self, model_name: str = RERANK_MODEL) -> None:
        self.model_name = model_name
        self._model: Any = None

    def __call__(self, query: str, passages: Sequence[str]) -> list[float]:
        if self._model is None:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._model = TextCrossEncoder(self.model_name)
        return [float(s) for s in self._model.rerank(query, list(passages))]


@dataclass(frozen=True)
class Passage:
    document: str
    text: str


def _with_name(passage: Passage) -> str:
    title = re.sub(r"[-_]+", " ", passage.document.rsplit(".", 1)[0])
    return f"{title}: {passage.text}"


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class CorpusIndex:
    """Every passage of a small document set, searchable by each method."""

    def __init__(
        self,
        corpus: dict[str, str],
        embed: Embedder,
        rerank: Reranker | None = None,
        *,
        chunk_chars: int = CHUNK_CHARS,
        overlap: int = CHUNK_OVERLAP,
    ) -> None:
        self.embed = embed
        self.rerank = rerank
        self.passages = [
            Passage(name, piece)
            for name, text in corpus.items()
            for piece in chunk_text(text, chunk_chars, overlap)
        ]
        self._vectors = embed([p.text for p in self.passages])
        self._named_vectors: list[list[float]] | None = None
        self._queries: dict[str, list[float]] = {}
        self._terms = [Counter(_tokens(p.text)) for p in self.passages]
        self._lengths = [sum(t.values()) for t in self._terms]
        self._mean_length = sum(self._lengths) / len(self._lengths)
        self._document_frequency = Counter(word for terms in self._terms for word in terms)

    def similarities(self, query: str, *, named: bool = False) -> list[float]:
        if query not in self._queries:
            [self._queries[query]] = self.embed([query])
        vectors = self._vectors
        if named:
            if self._named_vectors is None:
                self._named_vectors = self.embed([_with_name(p) for p in self.passages])
            vectors = self._named_vectors
        return [_cosine(self._queries[query], v) for v in vectors]

    def keyword_scores(self, query: str) -> list[float]:
        """Okapi BM25."""
        scores = [0.0] * len(self.passages)
        for word in set(_tokens(query)):
            df = self._document_frequency[word]
            if not df:
                continue
            idf = math.log(1 + (len(self.passages) - df + 0.5) / (df + 0.5))
            for i, terms in enumerate(self._terms):
                tf = terms[word]
                norm = BM25_K1 * (1 - BM25_B + BM25_B * self._lengths[i] / self._mean_length)
                scores[i] += idf * tf * (BM25_K1 + 1) / (tf + norm)
        return scores

    def rank(self, query: str, method: str) -> list[int]:
        """Indices of the passages, best first. Keyword search omits passages with no match."""
        if method == "vector":
            return _order(self.similarities(query))
        if method == "vector+name":
            return _order(self.similarities(query, named=True))
        if method == "keyword":
            scores = self.keyword_scores(query)
            return [i for i in _order(scores) if scores[i] > 0]
        if method == "hybrid":
            return fuse([self.rank(query, "vector"), self.rank(query, "keyword")])
        if method == "hybrid+rerank":
            if self.rerank is None:
                raise ValueError("hybrid+rerank needs a re-ranker")
            pool = self.rank(query, "hybrid")[:RERANK_POOL]
            scores = self.rerank(query, [self.passages[i].text for i in pool])
            return [pool[i] for i in _order(scores)]
        raise ValueError(f"unknown method {method!r}; use one of {', '.join(METHODS)}")

    def search(self, query: str, limit: int = 4) -> list[ChunkHit]:
        """The interface of `KnowledgeBase.search`, so the real agent tool can use this index."""
        similarities = self.similarities(query)
        return [
            ChunkHit(i, self.passages[i].document, 1, self.passages[i].text, similarities[i])
            for i in _order(similarities)[:limit]
        ]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b, strict=True)) / norm if norm else 0.0


def _order(scores: Sequence[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: -scores[i])


def fuse(rankings: Sequence[Sequence[int]]) -> list[int]:
    """Reciprocal rank fusion: combine rankings by position, ignoring their raw scores."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for position, i in enumerate(ranking, 1):
            scores[i] = scores.get(i, 0.0) + 1 / (RRF_K + position)
    return sorted(scores, key=lambda i: -scores[i])


def is_relevant(question: Question, document: str, text: str) -> bool:
    return bool(question.evidence) and document == question.document and question.evidence in text


def first_relevant_rank(index: CorpusIndex, question: Question, method: str) -> int | None:
    for position, i in enumerate(index.rank(question.question, method), 1):
        passage = index.passages[i]
        if is_relevant(question, passage.document, passage.text):
            return position
    return None


def run_retrieval(
    index: CorpusIndex, questions: Sequence[Question], methods: Sequence[str] = METHODS
) -> dict[str, Any]:
    """Scores per method, overall and by question kind, with each question's rank."""
    questions = [q for q in questions if q.evidence]
    kinds = sorted({q.kind for q in questions})
    report: dict[str, Any] = {
        "benchmark": "retrieval",
        "questions": len(questions),
        "passages": len(index.passages),
        "methods": {},
    }
    for method in methods:
        ranks = [first_relevant_rank(index, q, method) for q in questions]
        report["methods"][method] = {
            "recall@1": recall_at(ranks, 1),
            "recall@4": recall_at(ranks, 4),
            "recall@8": recall_at(ranks, 8),
            "mrr": mean_reciprocal_rank(ranks),
            "recall@1_by_kind": {
                kind: recall_at(
                    [r for q, r in zip(questions, ranks, strict=True) if q.kind == kind], 1
                )
                for kind in kinds
            },
            "ranks": {q.id: r for q, r in zip(questions, ranks, strict=True)},
        }
    return report
