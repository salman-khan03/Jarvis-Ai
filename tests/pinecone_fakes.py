"""A stand-in for the Pinecone client and a document index, held in memory.

Every call is bound against the real SDK method's signature, so a misspelled or missing
argument fails here as it would against Pinecone. Search scores with the local store's
hashed vectors: good enough to rank an obviously relevant chunk first.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any

from pinecone import Document
from pinecone.client.documents import Documents
from pinecone.client.indexes import Indexes
from pinecone.errors.exceptions import NotFoundError

from jarvis.documents import cosine, embed


def _bind(cls: type, method: str, kwargs: dict[str, Any], *args: Any) -> None:
    inspect.signature(getattr(cls, method)).bind(None, *args, **kwargs)


class FakeDocuments:
    def __init__(self) -> None:
        self.records: dict[tuple[str, str], dict[str, Any]] = {}
        self.namespaces: set[str] = set()
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.fail: Exception | None = None

    def _call(self, method: str, kwargs: dict[str, Any]) -> str:
        _bind(Documents, method, kwargs)
        self.calls.append((method, kwargs))
        if self.fail is not None:
            raise self.fail
        namespace: str = kwargs["namespace"]
        return namespace

    def _require(self, namespace: str) -> None:
        if namespace not in self.namespaces:
            raise NotFoundError(f"namespace {namespace} not found")

    def upsert(self, **kwargs: Any) -> None:
        namespace = self._call("upsert", kwargs)
        assert 0 < len(kwargs["documents"]) <= 96
        self.namespaces.add(namespace)
        for doc in kwargs["documents"]:
            assert doc["_id"].isascii()
            self.records[(namespace, doc["_id"])] = dict(doc)

    def list(self, **kwargs: Any) -> list[SimpleNamespace]:
        namespace = self._call("list", kwargs)
        self._require(namespace)
        prefix = kwargs.get("prefix") or ""
        return [
            SimpleNamespace(id=i)
            for (ns, i) in sorted(self.records)
            if ns == namespace and i.startswith(prefix)
        ]

    def delete(self, **kwargs: Any) -> None:
        namespace = self._call("delete", kwargs)
        self._require(namespace)
        for i in kwargs["ids"]:
            self.records.pop((namespace, i), None)

    def search(self, **kwargs: Any) -> SimpleNamespace:
        namespace = self._call("search", kwargs)
        (clause,) = kwargs["score_by"]
        assert clause["type"] == "embed"
        self._require(namespace)
        wanted = embed(clause["query"])
        fields = kwargs.get("include_fields") or []
        matches = []
        for (ns, i), record in self.records.items():
            score = cosine(wanted, embed(record[clause["field"]]))
            if ns == namespace and score > 0:
                kept = {k: v for k, v in record.items() if k in fields}
                matches.append(Document({"_id": i, "_score": score, **kept}))
        matches.sort(key=lambda d: d.score or 0.0, reverse=True)
        return SimpleNamespace(matches=matches[: kwargs["top_k"]])


class FakeIndexes:
    def __init__(self, existing: set[str]) -> None:
        self.existing = existing
        self.created: list[dict[str, Any]] = []
        self.fail: Exception | None = None

    def exists(self, name: str) -> bool:
        _bind(Indexes, "exists", {}, name)
        if self.fail is not None:
            raise self.fail
        return name in self.existing

    def create(self, **kwargs: Any) -> None:
        _bind(Indexes, "create", kwargs)
        self.created.append(kwargs)
        self.existing.add(kwargs["name"])


class FakePinecone:
    def __init__(self, existing: set[str] | None = None) -> None:
        self.indexes = FakeIndexes(set() if existing is None else existing)
        self.documents = FakeDocuments()
        self.opened: list[str] = []

    def index(self, name: str = "", **kwargs: Any) -> SimpleNamespace:
        from pinecone import Pinecone

        _bind(Pinecone, "index", kwargs, name)
        assert name in self.indexes.existing
        self.opened.append(name)
        return SimpleNamespace(documents=self.documents)
