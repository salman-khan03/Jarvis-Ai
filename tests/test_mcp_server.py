"""`jarvis mcp`: Jarvis's tools served over MCP, driven by the SDK's in-process client."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import anyio
import mcp.types as types
from mcp import Client

from jarvis.documents import LocalDocumentStore
from jarvis.mcp_server import build_server
from jarvis.memory_store import MemoryStore
from jarvis.tools import ToolRegistry, default_tools


def _text(result: types.CallToolResult) -> str:
    (block,) = result.content
    assert isinstance(block, types.TextContent)
    return block.text


def test_mcp_client_sees_and_calls_jarvis_tools(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory.json")
    docs = LocalDocumentStore()
    docs.add("trip.md", "The Lisbon flight leaves from gate B12.")
    registry = ToolRegistry(default_tools(store, documents=docs))
    seen: dict[str, Any] = {}

    async def session() -> None:
        async with Client(build_server(registry)) as client:
            listed = await client.list_tools()
            seen["tools"] = {t.name: t for t in listed.tools}
            seen["calc"] = await client.call_tool("calculate", {"expression": "6 * 7"})
            seen["saved"] = await client.call_tool("remember", {"text": "Likes green tea"})
            seen["recall"] = await client.call_tool("recall", {"query": "tea"})
            seen["docs"] = await client.call_tool("search_documents", {"query": "Lisbon gate"})
            seen["bad"] = await client.call_tool("calculate", {"expr": "1"})
            seen["unknown"] = await client.call_tool("launch_rockets", {})

    anyio.run(session)

    assert set(seen["tools"]) == set(registry.names)
    assert seen["tools"]["calculate"].input_schema["required"] == ["expression"]
    assert _text(seen["calc"]) == "42" and not seen["calc"].is_error
    assert "Likes green tea" in _text(seen["recall"])
    assert [n.text for n in store.all()] == ["Likes green tea"]
    assert "gate B12" in _text(seen["docs"])
    assert seen["bad"].is_error and "invalid input for calculate" in _text(seen["bad"])
    assert seen["unknown"].is_error and _text(seen["unknown"]) == "unknown tool: launch_rockets"
