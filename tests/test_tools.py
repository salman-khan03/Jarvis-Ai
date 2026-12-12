from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from jarvis.documents import LocalDocumentStore
from jarvis.memory_store import MemoryStore
from jarvis.tools import ToolRegistry, default_tools

FIXED = datetime(2026, 12, 10, 9, 30, tzinfo=UTC)


def fixed_clock(tz: ZoneInfo | None) -> datetime:
    return FIXED.astimezone(tz) if tz else FIXED


@pytest.fixture
def store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(tmp_path / "memory.json")


@pytest.fixture
def registry(store: MemoryStore) -> ToolRegistry:
    return ToolRegistry(default_tools(store, now=fixed_clock))


def test_tool_params_are_valid_api_definitions(registry: ToolRegistry) -> None:
    params = registry.params()
    assert [p["name"] for p in params] == [
        "get_current_time",
        "calculate",
        "remember",
        "recall",
        "forget",
    ]
    for param in params:
        schema: dict[str, Any] = dict(param["input_schema"])
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert "title" not in schema
        assert param["eager_input_streaming"] is True
        assert param["description"]


def test_get_current_time(registry: ToolRegistry) -> None:
    outcome = registry.run("get_current_time", {})
    assert not outcome.is_error
    assert outcome.content.startswith("2026-12-10T09:30:00+00:00")
    tokyo = registry.run("get_current_time", {"timezone": "Asia/Tokyo"})
    assert tokyo.content.startswith("2026-12-10T18:30:00+09:00")


def test_get_current_time_unknown_zone(registry: ToolRegistry) -> None:
    outcome = registry.run("get_current_time", {"timezone": "Mars/Olympus"})
    assert outcome.is_error
    assert "unknown time zone" in outcome.content


def test_default_clock_returns_aware_time(store: MemoryStore) -> None:
    outcome = ToolRegistry(default_tools(store)).run("get_current_time", {})
    assert not outcome.is_error
    assert datetime.fromisoformat(outcome.content.split(" ")[0]).tzinfo is not None


def test_calculate(registry: ToolRegistry) -> None:
    assert registry.run("calculate", {"expression": "6 * 7"}).content == "42"
    failed = registry.run("calculate", {"expression": "1/0"})
    assert failed.is_error
    assert "division by zero" in failed.content


def test_memory_round_trip(registry: ToolRegistry, store: MemoryStore) -> None:
    saved = registry.run("remember", {"text": "Prefers metric units"})
    assert not saved.is_error
    note_id = store.all()[0].id
    assert note_id in saved.content

    found = registry.run("recall", {"query": "metric"})
    assert "Prefers metric units" in found.content
    assert registry.run("recall", {"query": "imperial"}).content == "No matching notes."

    assert not registry.run("forget", {"note_id": note_id}).is_error
    assert store.all() == []
    missing = registry.run("forget", {"note_id": note_id})
    assert missing.is_error


@pytest.mark.parametrize(
    ("name", "raw_input", "message"),
    [
        ("calculate", {}, "expression: Field required"),
        ("calculate", {"expression": "1", "extra": True}, "extra"),
        ("recall", {"limit": 0}, "limit"),
        ("remember", {"text": ""}, "text"),
        ("calculate", "not an object", "invalid input"),
    ],
)
def test_invalid_input_is_reported_not_run(
    registry: ToolRegistry, name: str, raw_input: object, message: str
) -> None:
    outcome = registry.run(name, raw_input)
    assert outcome.is_error
    assert message in outcome.content


def test_unknown_tool(registry: ToolRegistry) -> None:
    outcome = registry.run("launch_rockets", {})
    assert outcome.is_error
    assert outcome.content == "unknown tool: launch_rockets"


def test_document_search_is_offered_only_with_a_document_store(store: MemoryStore) -> None:
    assert "search_documents" not in ToolRegistry(default_tools(store)).names
    docs = LocalDocumentStore()
    assert "search_documents" in ToolRegistry(default_tools(store, documents=docs)).names


def test_search_documents_returns_passages_with_sources(store: MemoryStore) -> None:
    docs = LocalDocumentStore()
    docs.add("cv.md", "Salman led a team that shipped a payments API in Go.")
    docs.add("recipes.md", "Bake the bread at 220 degrees for 35 minutes.")
    registry = ToolRegistry(default_tools(store, documents=docs))

    outcome = registry.run("search_documents", {"query": "payments API", "top_k": 1})
    assert not outcome.is_error
    assert outcome.content.startswith("[1] source: cv.md (score ")
    assert "payments API in Go" in outcome.content
    assert "recipes.md" not in outcome.content

    none = registry.run("search_documents", {"query": "zebra"})
    assert none.content == "No matching passages in the user's documents."
    assert registry.run("search_documents", {"query": "x", "top_k": 11}).is_error


def test_search_documents_reports_store_errors(store: MemoryStore, tmp_path: Path) -> None:
    (tmp_path / "docs.json").write_text("garbage")
    registry = ToolRegistry(
        default_tools(store, documents=LocalDocumentStore(tmp_path / "docs.json"))
    )
    outcome = registry.run("search_documents", {"query": "anything"})
    assert outcome.is_error
    assert "could not read documents file" in outcome.content
