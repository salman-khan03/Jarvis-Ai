"""Drive the real Groq SDK against a mocked HTTP transport (no network, no key).

This checks what the fake client cannot: that the request Jarvis builds serializes as the
API expects, that streamed tool-call fragments are parsed by the SDK into what the loop
reads, and that the tool results go back in the shape Groq expects on the next turn.
"""

import json
from pathlib import Path
from typing import Any

import groq
import httpx
import pytest

from jarvis.assistant import Jarvis, JarvisError
from jarvis.config import Settings
from jarvis.memory_store import MemoryStore
from jarvis.tools import ToolRegistry, default_tools


def sse(*deltas: tuple[dict[str, Any], str | None]) -> bytes:
    events = [
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "openai/gpt-oss-120b",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
        for delta, finish in deltas
    ]
    return ("".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n").encode()


TOOL_TURN = sse(
    ({"role": "assistant", "content": ""}, None),
    (
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "calculate", "arguments": '{"expression": '},
                }
            ]
        },
        None,
    ),
    ({"tool_calls": [{"index": 0, "function": {"arguments": '"6 * 7"}'}}]}, None),
    ({}, "tool_calls"),
)

TEXT_TURN = sse(
    ({"role": "assistant", "content": "It is "}, None),
    ({"content": "42."}, None),
    ({}, "stop"),
)

ERROR_EVENT = (
    b'data: {"error": {"message": "Failed to call a function.", "type": "invalid_request_error",'
    b' "code": "tool_use_failed"}}\n\n'
)


def make_jarvis(tmp_path: Path, responses: list[bytes]) -> tuple[Jarvis, list[httpx.Request]]:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=responses.pop(0)
        )

    client = groq.Groq(
        api_key="test-key",
        max_retries=0,
        http_client=groq.DefaultHttpxClient(transport=httpx.MockTransport(handler)),
    )
    settings = Settings(home=tmp_path, effort="low")
    streamed: list[str] = []
    jarvis = Jarvis(
        client,
        settings,
        ToolRegistry(default_tools(MemoryStore(settings.memory_path))),
        on_text=streamed.append,
    )
    return jarvis, requests


def test_tool_loop_over_real_sdk(tmp_path: Path) -> None:
    jarvis, requests = make_jarvis(tmp_path, [TOOL_TURN, TEXT_TURN])

    reply = jarvis.ask("What is 6 times 7?")

    assert reply.text == "It is 42."
    assert len(requests) == 2

    first = requests[0]
    assert first.url.path == "/openai/v1/chat/completions"
    assert first.headers["authorization"] == "Bearer test-key"
    body = json.loads(first.content)
    assert body["stream"] is True
    assert body["model"] == "openai/gpt-oss-120b"
    assert body["max_completion_tokens"] == 8192
    assert body["reasoning_effort"] == "low"
    assert body["messages"][0]["role"] == "system"
    assert body["tools"][0]["type"] == "function"
    assert body["tools"][0]["function"]["parameters"]["type"] == "object"

    second = json.loads(requests[1].content)["messages"]
    assert second[1] == {"role": "user", "content": "What is 6 times 7?"}
    assert second[2] == {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "calculate", "arguments": '{"expression": "6 * 7"}'},
            }
        ],
    }
    assert second[3] == {"role": "tool", "tool_call_id": "call_1", "content": "42"}


def test_tool_use_failed_error_event_is_retried(tmp_path: Path) -> None:
    jarvis, requests = make_jarvis(tmp_path, [ERROR_EVENT, TEXT_TURN])
    assert jarvis.ask("Hi").text == "It is 42."
    assert len(requests) == 2


def test_repeated_tool_use_failed_events_give_up(tmp_path: Path) -> None:
    jarvis, _ = make_jarvis(tmp_path, [ERROR_EVENT] * 3)
    with pytest.raises(JarvisError):
        jarvis.ask("Hi")
    assert jarvis.history == []
