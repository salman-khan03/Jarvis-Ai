from pathlib import Path
from typing import Any

import groq
import httpx
import pytest

from jarvis.assistant import SYSTEM_PROMPT, Jarvis, JarvisError, is_tool_use_failed
from jarvis.config import Settings
from jarvis.memory_store import MemoryStore
from jarvis.tools import ToolOutcome, ToolRegistry, default_tools
from tests.fakes import (
    FakeClient,
    Turn,
    chunk,
    text_turn,
    tool_call_chunk,
    tool_turn,
    usage_chunk,
)


def make_jarvis(
    tmp_path: Path, turns: list[Turn], settings: Settings | None = None, **kwargs: Any
) -> tuple[Jarvis, FakeClient, list[str]]:
    client = FakeClient(turns)
    streamed: list[str] = []
    settings = settings or Settings(home=tmp_path)
    registry = ToolRegistry(default_tools(MemoryStore(settings.memory_path)))
    jarvis = Jarvis(client, settings, registry, on_text=streamed.append, **kwargs)
    return jarvis, client, streamed


def tool_use_failed_400() -> groq.BadRequestError:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    body = {"error": {"code": "tool_use_failed", "message": "Failed to call a function."}}
    return groq.BadRequestError(
        "tool_use_failed", response=httpx.Response(400, request=request), body=body
    )


def test_plain_answer_streams_and_is_kept_in_history(tmp_path: Path) -> None:
    jarvis, _, streamed = make_jarvis(tmp_path, [text_turn("Good morning.")])

    reply = jarvis.ask("Hello")

    assert reply.text == "Good morning."
    assert reply.stop_reason == "stop"
    assert not reply.refused
    assert streamed == ["Good morning."]
    assert jarvis.history == [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Good morning."},
    ]


def test_request_shape(tmp_path: Path) -> None:
    jarvis, client, _ = make_jarvis(tmp_path, [text_turn("Hi.")])
    jarvis.ask("Hello")

    call = client.calls[0]
    assert call["model"] == "openai/gpt-oss-120b"
    assert call["max_completion_tokens"] == 8192
    assert call["stream"] is True
    assert call["messages"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Hello"},
    ]
    assert {t["function"]["name"] for t in call["tools"]} == {
        "get_current_time",
        "calculate",
        "remember",
        "recall",
        "forget",
    }
    assert "reasoning_effort" not in call  # only sent when JARVIS_EFFORT is set
    assert "temperature" not in call


def test_effort_is_sent_when_set(tmp_path: Path) -> None:
    settings = Settings(home=tmp_path, effort="high")
    jarvis, client, _ = make_jarvis(tmp_path, [text_turn("Hi.")], settings)
    jarvis.ask("Hello")
    assert client.calls[0]["reasoning_effort"] == "high"


def test_tool_round_trip(tmp_path: Path) -> None:
    seen: list[tuple[str, object, ToolOutcome]] = []
    jarvis, client, streamed = make_jarvis(
        tmp_path,
        [
            tool_turn(
                ("call_1", "calculate", {"expression": "6 * 7"}),
                ("call_2", "remember", {"text": "Likes the number 42"}),
                text="Let me work that out.",
            ),
            text_turn("It is 42, and I'll remember you like it."),
        ],
        on_tool=lambda name, raw, outcome: seen.append((name, raw, outcome)),
    )

    reply = jarvis.ask("What is 6 times 7? Remember I like the answer.")

    assert reply.text == "Let me work that out.\n\nIt is 42, and I'll remember you like it."
    assert streamed == [
        "Let me work that out.",
        "\n\n",
        "It is 42, and I'll remember you like it.",
    ]
    assert [(name, raw) for name, raw, _ in seen] == [
        ("calculate", {"expression": "6 * 7"}),
        ("remember", {"text": "Likes the number 42"}),
    ]
    assert MemoryStore(tmp_path / "memory.json").all()[0].text == "Likes the number 42"

    # Second request: the assistant turn with both tool calls, then one tool message each.
    second = client.calls[1]["messages"]
    assert [m["role"] for m in second] == ["system", "user", "assistant", "tool", "tool"]
    assistant = second[2]
    assert assistant["content"] == "Let me work that out."
    assert assistant["tool_calls"][0] == {
        "id": "call_1",
        "type": "function",
        "function": {"name": "calculate", "arguments": '{"expression": "6 * 7"}'},
    }
    assert [c["id"] for c in assistant["tool_calls"]] == ["call_1", "call_2"]
    assert second[3] == {"role": "tool", "tool_call_id": "call_1", "content": "42"}
    assert second[4]["tool_call_id"] == "call_2"
    assert second[4]["content"].startswith("Saved note ")
    assert [m["role"] for m in jarvis.history] == ["user", "assistant", "tool", "tool", "assistant"]


def test_tool_arguments_split_across_chunks_are_joined(tmp_path: Path) -> None:
    split = Turn(
        [
            tool_call_chunk(0, "call_1", "calculate", '{"expres'),
            tool_call_chunk(0, arguments='sion": "2 ** 10"}'),
            chunk({}, "tool_calls"),
        ]
    )
    jarvis, client, _ = make_jarvis(tmp_path, [split, text_turn("1024.")])
    jarvis.ask("2 to the 10th?")
    assert client.calls[1]["messages"][3]["content"] == "1024"


def test_tool_error_is_sent_back_to_the_model(tmp_path: Path) -> None:
    jarvis, client, _ = make_jarvis(
        tmp_path,
        [
            tool_turn(("call_1", "calculate", {"expression": "1 / 0"})),
            text_turn("You can't divide by zero."),
        ],
    )
    jarvis.ask("What is 1/0?")
    result = client.calls[1]["messages"][3]["content"]
    assert result.startswith("Error: ")
    assert "division by zero" in result


def test_invalid_tool_json_is_reported_to_the_model(tmp_path: Path) -> None:
    seen: list[ToolOutcome] = []
    jarvis, client, _ = make_jarvis(
        tmp_path,
        [tool_turn(("call_1", "calculate", "{not json")), text_turn("Sorry, retrying.")],
        on_tool=lambda _name, _raw, outcome: seen.append(outcome),
    )
    assert jarvis.ask("Hi").text == "Sorry, retrying."
    assert seen[0].is_error
    assert "not valid JSON" in client.calls[1]["messages"][3]["content"]


def test_empty_tool_arguments_mean_no_arguments(tmp_path: Path) -> None:
    jarvis, client, _ = make_jarvis(
        tmp_path, [tool_turn(("call_1", "get_current_time", "")), text_turn("It's noon.")]
    )
    jarvis.ask("Time?")
    assert not client.calls[1]["messages"][3]["content"].startswith("Error")


def test_content_filter_rolls_back_the_exchange(tmp_path: Path) -> None:
    jarvis, _, _ = make_jarvis(
        tmp_path, [text_turn("Earlier answer."), text_turn("", finish_reason="content_filter")]
    )
    jarvis.ask("First question")
    before = list(jarvis.history)

    reply = jarvis.ask("Something declined")

    assert reply.refused
    assert reply.stop_reason == "content_filter"
    assert jarvis.history == before


def test_truncated_tool_call_raises_and_rolls_back(tmp_path: Path) -> None:
    truncated = tool_turn(("call_1", "remember", '{"text": "par"}'), finish_reason="length")
    jarvis, _, _ = make_jarvis(tmp_path, [truncated])

    with pytest.raises(JarvisError, match="cut off"):
        jarvis.ask("Remember a long story")

    assert jarvis.history == []
    assert MemoryStore(tmp_path / "memory.json").all() == []


def test_tool_use_failed_is_retried(tmp_path: Path) -> None:
    broken = Turn([], error=tool_use_failed_400())
    jarvis, client, _ = make_jarvis(tmp_path, [broken, text_turn("Recovered.")])
    assert jarvis.ask("Hi").text == "Recovered."
    assert len(client.calls) == 2


def test_tool_use_failed_gives_up_after_retries(tmp_path: Path) -> None:
    broken = [Turn([], error=tool_use_failed_400()) for _ in range(3)]
    jarvis, _, _ = make_jarvis(tmp_path, broken)
    with pytest.raises(JarvisError, match="could not parse"):
        jarvis.ask("Hi")
    assert jarvis.history == []


def test_other_api_errors_propagate_and_roll_back(tmp_path: Path) -> None:
    request = httpx.Request("POST", "https://api.groq.com")
    error = groq.APIConnectionError(request=request)
    jarvis, _, _ = make_jarvis(tmp_path, [Turn([], error=error)])
    with pytest.raises(groq.APIConnectionError):
        jarvis.ask("Hello")
    assert jarvis.history == []


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({"error": {"code": "tool_use_failed"}}, True),  # HTTP 400 body
        ({"code": "tool_use_failed", "message": "x"}, True),  # error event inside a stream
        ({"error": {"code": "rate_limit_exceeded"}}, False),
        ({"error": "plain string"}, False),
        (None, False),
    ],
)
def test_is_tool_use_failed(body: object, expected: bool) -> None:
    request = httpx.Request("POST", "https://api.groq.com")
    assert is_tool_use_failed(groq.APIError("boom", request, body=body)) is expected


def test_tool_round_limit(tmp_path: Path) -> None:
    loop = [tool_turn((f"call_{i}", "calculate", {"expression": "1+1"})) for i in range(3)]
    jarvis, _, _ = make_jarvis(tmp_path, loop, max_tool_rounds=2)
    with pytest.raises(JarvisError, match="2 rounds"):
        jarvis.ask("Loop forever")
    assert jarvis.history == []


def test_chunks_without_choices_are_skipped(tmp_path: Path) -> None:
    empty = chunk({})
    empty.choices = []
    turn = text_turn("Hi.")
    turn.chunks.insert(0, empty)
    jarvis, _, _ = make_jarvis(tmp_path, [turn])
    assert jarvis.ask("Hello").text == "Hi."


def test_reset_clears_history(tmp_path: Path) -> None:
    jarvis, _, _ = make_jarvis(tmp_path, [text_turn("Hi.")])
    jarvis.ask("Hello")
    jarvis.reset()
    assert jarvis.history == []


def test_token_usage_and_tool_calls_are_summed_across_rounds(tmp_path: Path) -> None:
    first = tool_turn(
        ("c1", "calculate", {"expression": "1+1"}), ("c2", "calculate", {"expression": "2"})
    )
    first.chunks.append(usage_chunk(100, 10, via="usage"))
    second = text_turn("2.")
    second.chunks.append(usage_chunk(150, 5, via="x_groq"))
    jarvis, _, _ = make_jarvis(tmp_path, [first, second])

    reply = jarvis.ask("1+1?")

    assert (reply.prompt_tokens, reply.completion_tokens, reply.tool_calls) == (250, 15, 2)


def test_custom_system_prompt(tmp_path: Path) -> None:
    client = FakeClient([text_turn("Hi.")])
    settings = Settings(home=tmp_path)
    registry = ToolRegistry(default_tools(MemoryStore(settings.memory_path)))
    Jarvis(client, settings, registry, system_prompt="Be brief.").ask("Hello")
    assert client.calls[0]["messages"][0] == {"role": "system", "content": "Be brief."}
