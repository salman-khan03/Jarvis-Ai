"""Text embeddings computed locally with fastembed: free, no API key, no data leaves the server."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from threading import Lock
from typing import Any

from jarvis.db import EMBEDDING_DIMS

Embedder = Callable[[Sequence[str]], list[list[float]]]

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"  # 384 dimensions, ~67 MB, runs on CPU


class FastEmbedder:
    """Loads the model on first use (the first call downloads it once, then it is cached)."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model: Any = None
        self._lock = Lock()

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        with self._lock:
            if self._model is None:
                from fastembed import TextEmbedding

                self._model = TextEmbedding(self.model_name)
            vectors = [[float(x) for x in v] for v in self._model.embed(list(texts))]
        if vectors and len(vectors[0]) != EMBEDDING_DIMS:
            raise ValueError(
                f"{self.model_name} produces {len(vectors[0])}-dimensional vectors; "
                f"the database expects {EMBEDDING_DIMS}"
            )
        return vectors
