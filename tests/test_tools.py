from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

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
    assert all(p["type"] == "function" for p in params)
    functions = [p["function"] for p in params]
    assert [f["name"] for f in functions] == [
        "get_current_time",
        "calculate",
        "remember",
        "recall",
        "forget",
    ]
    for function in functions:
        schema: dict[str, Any] = dict(function.get("parameters", {}))
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert "title" not in schema
        assert function.get("description")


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
