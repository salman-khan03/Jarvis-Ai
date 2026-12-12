"""Drive the real Anthropic SDK against a mocked HTTP transport (no network, no key).

This checks what the fake client cannot: that the request Jarvis builds serializes as the
API expects, and that Claude's own response blocks are sent back correctly on the next turn.
"""

import json
from pathlib import Path
from typing import Any

import anthropic
import httpx2

from jarvis.assistant import FALLBACK_BETA, MCP_BETA, Jarvis
from jarvis.config import McpServer, Settings
from jarvis.memory_store import MemoryStore
from jarvis.tools import ToolRegistry, default_tools


def sse(*events: dict[str, Any]) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def message_start(msg_id: str) -> dict[str, Any]:
    return {
        "type": "message_start",
        "message": {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {"input_tokens": 5, "output_tokens": 1},
        },
    }


def message_end(stop_reason: str) -> list[dict[str, Any]]:
    return [
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": 20},
        },
        {"type": "message_stop"},
    ]


TOOL_TURN = sse(
    message_start("msg_1"),
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "thinking", "thinking": "", "signature": ""},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "signature_delta", "signature": "sig-abc"},
    },
    {"type": "content_block_stop", "index": 0},
    {
        "type": "content_block_start",
        "index": 1,
        "content_block": {"type": "tool_use", "id": "tu_1", "name": "calculate", "input": {}},
    },
    {
        "type": "content_block_delta",
        "index": 1,
        "delta": {"type": "input_json_delta", "partial_json": '{"expression": "6 * 7"}'},
    },
    {"type": "content_block_stop", "index": 1},
    *message_end("tool_use"),
)

TEXT_TURN = sse(
    message_start("msg_2"),
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "text", "text": ""},
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "It is 42."},
    },
    {"type": "content_block_stop", "index": 0},
    *message_end("end_turn"),
)


def test_tool_loop_over_real_sdk(tmp_path: Path) -> None:
    requests: list[httpx2.Request] = []
    responses = [TOOL_TURN, TEXT_TURN]

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=responses.pop(0)
        )

    client = anthropic.Anthropic(
        api_key="test-key",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    settings = Settings(home=tmp_path)
    streamed: list[str] = []
    jarvis = Jarvis(
        client,
        settings,
        ToolRegistry(default_tools(MemoryStore(settings.memory_path))),
        on_text=streamed.append,
    )

    reply = jarvis.ask("What is 6 times 7?")

    assert reply.text == "It is 42."
    assert streamed == ["It is 42."]
    assert len(requests) == 2

    first = requests[0]
    assert first.url.path == "/v1/messages"
    assert FALLBACK_BETA in first.headers["anthropic-beta"]
    body = json.loads(first.content)
    assert body["stream"] is True
    assert body["model"] == "claude-opus-5-5"
    assert body["fallbacks"] == "default"
    assert body["cache_control"] == {"type": "ephemeral"}
    assert body["output_config"] == {"effort": "medium"}
    assert "betas" not in body  # sent as a header, not in the body
    assert all(tool["eager_input_streaming"] is True for tool in body["tools"])

    second = json.loads(requests[1].content)["messages"]
    assert second[0] == {"role": "user", "content": "What is 6 times 7?"}
    assert second[1]["role"] == "assistant"
    assert second[1]["content"] == [
        {"type": "thinking", "thinking": "", "signature": "sig-abc"},
        {"type": "tool_use", "id": "tu_1", "name": "calculate", "input": {"expression": "6 * 7"}},
    ]
    assert second[2] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "tu_1", "content": "42", "is_error": False}
        ],
    }


MCP_TURN = sse(
    message_start("msg_3"),
    {
        "type": "content_block_start",
        "index": 0,
        "content_block": {
            "type": "mcp_tool_use",
            "id": "mcptoolu_1",
            "name": "search_issues",
            "server_name": "github",
            "input": {},
        },
    },
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "input_json_delta", "partial_json": '{"query": "bug"}'},
    },
    {"type": "content_block_stop", "index": 0},
    {
        "type": "content_block_start",
        "index": 1,
        "content_block": {
            "type": "mcp_tool_result",
            "tool_use_id": "mcptoolu_1",
            "is_error": False,
            "content": [{"type": "text", "text": "#12 Login fails"}],
        },
    },
    {"type": "content_block_stop", "index": 1},
    {"type": "content_block_start", "index": 2, "content_block": {"type": "text", "text": ""}},
    {
        "type": "content_block_delta",
        "index": 2,
        "delta": {"type": "text_delta", "text": "One open bug: #12."},
    },
    {"type": "content_block_stop", "index": 2},
    *message_end("end_turn"),
)


def test_mcp_servers_on_the_wire(tmp_path: Path) -> None:
    requests: list[httpx2.Request] = []
    responses = [MCP_TURN, TEXT_TURN]

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=responses.pop(0)
        )

    client = anthropic.Anthropic(
        api_key="test-key",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    server = McpServer(
        "github", "https://mcp.example.com/mcp", "gh-token", allowed_tools=("search_issues",)
    )
    settings = Settings(home=tmp_path, mcp_servers=(server,))
    calls: list[tuple[str, object, bool]] = []
    jarvis = Jarvis(
        client,
        settings,
        ToolRegistry(default_tools(MemoryStore(settings.memory_path))),
        on_tool=lambda name, args, outcome: calls.append((name, args, outcome.is_error)),
    )

    reply = jarvis.ask("Any open bugs?")
    assert reply.text == "One open bug: #12."
    # Anthropic ran the MCP tool inside the request: no second round trip for it.
    assert len(requests) == 1
    assert calls == [("github/search_issues", {"query": "bug"}, False)]

    first = requests[0]
    betas = first.headers["anthropic-beta"]
    assert FALLBACK_BETA in betas and MCP_BETA in betas
    body = json.loads(first.content)
    assert body["mcp_servers"] == [
        {
            "type": "url",
            "name": "github",
            "url": "https://mcp.example.com/mcp",
            "authorization_token": "gh-token",
            "tool_configuration": {"allowed_tools": ["search_issues"]},
        }
    ]
    toolsets = [t for t in body["tools"] if t.get("type") == "mcp_toolset"]
    assert toolsets == [{"type": "mcp_toolset", "mcp_server_name": "github"}]

    # The next turn sends the MCP blocks back unchanged.
    jarvis.ask("Thanks")
    history = json.loads(requests[1].content)["messages"]
    assert [b["type"] for b in history[1]["content"]] == [
        "mcp_tool_use",
        "mcp_tool_result",
        "text",
    ]
    assert history[1]["content"][0]["input"] == {"query": "bug"}


def test_no_mcp_fields_without_servers(tmp_path: Path) -> None:
    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream"}, content=TEXT_TURN
        )

    client = anthropic.Anthropic(
        api_key="test-key",
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    settings = Settings(home=tmp_path)
    Jarvis(client, settings, ToolRegistry(default_tools(MemoryStore(settings.memory_path)))).ask(
        "hi"
    )
    assert MCP_BETA not in requests[0].headers["anthropic-beta"]
    assert "mcp_servers" not in json.loads(requests[0].content)
