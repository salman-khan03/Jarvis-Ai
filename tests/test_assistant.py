from pathlib import Path
from typing import Any

import pytest

from jarvis.assistant import FALLBACK_BETA, SYSTEM_PROMPT, Jarvis, JarvisError
from jarvis.config import Settings
from jarvis.memory_store import MemoryStore
from jarvis.tools import ToolOutcome, ToolRegistry, default_tools
from tests.fakes import FakeClient, Turn, make_message, text_turn, tool_turn


def make_jarvis(
    tmp_path: Path, turns: list[Turn], **kwargs: Any
) -> tuple[Jarvis, FakeClient, list[str]]:
    client = FakeClient(turns)
    streamed: list[str] = []
    settings = Settings(home=tmp_path)
    registry = ToolRegistry(default_tools(MemoryStore(settings.memory_path)))
    jarvis = Jarvis(client, settings, registry, on_text=streamed.append, **kwargs)
    return jarvis, client, streamed


def test_plain_answer_streams_and_is_kept_in_history(tmp_path: Path) -> None:
    jarvis, _, streamed = make_jarvis(tmp_path, [text_turn("Good morning.")])

    reply = jarvis.ask("Hello")

    assert reply.text == "Good morning."
    assert reply.stop_reason == "end_turn"
    assert not reply.refused
    assert streamed == ["Good morning."]
    assert [m["role"] for m in jarvis.history] == ["user", "assistant"]


def test_request_shape(tmp_path: Path) -> None:
    jarvis, client, _ = make_jarvis(tmp_path, [text_turn("Hi.")])
    jarvis.ask("Hello")

    call = client.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["max_tokens"] == 64_000
    assert call["system"] == SYSTEM_PROMPT
    assert call["output_config"] == {"effort": "medium"}
    assert call["cache_control"] == {"type": "ephemeral"}
    assert call["betas"] == [FALLBACK_BETA]
    assert call["fallbacks"] == "default"
    assert call["messages"] == [{"role": "user", "content": "Hello"}]
    assert {t["name"] for t in call["tools"]} == {
        "get_current_time",
        "calculate",
        "remember",
        "recall",
        "forget",
    }
    assert "thinking" not in call  # Opus 5.5 always thinks; effort controls depth.
    assert "temperature" not in call


def test_tool_round_trip(tmp_path: Path) -> None:
    seen: list[tuple[str, object, ToolOutcome]] = []
    jarvis, client, streamed = make_jarvis(
        tmp_path,
        [
            tool_turn(
                ("tu_1", "calculate", {"expression": "6 * 7"}),
                ("tu_2", "remember", {"text": "Likes the number 42"}),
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
    assert [name for name, _, _ in seen] == ["calculate", "remember"]
    assert MemoryStore(tmp_path / "memory.json").all()[0].text == "Likes the number 42"

    # Second request: the assistant turn is sent back whole (thinking block included),
    # followed by both tool results in one user message.
    second = client.calls[1]["messages"]
    assert [m["role"] for m in second] == ["user", "assistant", "user"]
    assert [block.type for block in second[1]["content"]] == [
        "thinking",
        "text",
        "tool_use",
        "tool_use",
    ]
    results = second[2]["content"]
    assert [r["tool_use_id"] for r in results] == ["tu_1", "tu_2"]
    assert results[0]["content"] == "42"
    assert results[0]["is_error"] is False
    assert [m["role"] for m in jarvis.history] == ["user", "assistant", "user", "assistant"]


def test_tool_error_is_sent_back_to_claude(tmp_path: Path) -> None:
    jarvis, client, _ = make_jarvis(
        tmp_path,
        [
            tool_turn(("tu_1", "calculate", {"expression": "1 / 0"})),
            text_turn("You can't divide by zero."),
        ],
    )
    jarvis.ask("What is 1/0?")
    result = client.calls[1]["messages"][2]["content"][0]
    assert result["is_error"] is True
    assert "division by zero" in result["content"]


def test_refusal_rolls_back_the_exchange(tmp_path: Path) -> None:
    jarvis, _, _ = make_jarvis(
        tmp_path,
        [
            text_turn("Earlier answer."),
            Turn(make_message([], "refusal"), []),
        ],
    )
    jarvis.ask("First question")
    before = list(jarvis.history)

    reply = jarvis.ask("Something declined")

    assert reply.refused
    assert reply.stop_reason == "refusal"
    assert jarvis.history == before


def test_pause_turn_is_continued(tmp_path: Path) -> None:
    jarvis, client, _ = make_jarvis(
        tmp_path,
        [text_turn("Working", stop_reason="pause_turn"), text_turn(" done.")],
    )
    reply = jarvis.ask("Go")
    assert reply.text == "Working\n\n done."
    assert [m["role"] for m in client.calls[1]["messages"]] == ["user", "assistant"]


def test_truncated_tool_call_raises_and_rolls_back(tmp_path: Path) -> None:
    truncated = make_message(
        [{"type": "tool_use", "id": "tu_1", "name": "remember", "input": {"text": "par"}}],
        "max_tokens",
    )
    jarvis, _, _ = make_jarvis(tmp_path, [Turn(truncated, [])])

    with pytest.raises(JarvisError, match="cut off"):
        jarvis.ask("Remember a long story")

    assert jarvis.history == []
    assert MemoryStore(tmp_path / "memory.json").all() == []


def test_unparseable_tool_json_is_retried(tmp_path: Path) -> None:
    broken = Turn(make_message([], "tool_use"), [], error=ValueError("bad json"))
    jarvis, client, _ = make_jarvis(tmp_path, [broken, text_turn("Recovered.")])
    assert jarvis.ask("Hi").text == "Recovered."
    assert len(client.calls) == 2


def test_unparseable_tool_json_gives_up_after_retries(tmp_path: Path) -> None:
    broken = [Turn(make_message([], "tool_use"), [], error=ValueError("bad")) for _ in range(3)]
    jarvis, _, _ = make_jarvis(tmp_path, broken)
    with pytest.raises(JarvisError, match="could not be parsed"):
        jarvis.ask("Hi")
    assert jarvis.history == []


def test_tool_round_limit(tmp_path: Path) -> None:
    loop = [tool_turn((f"tu_{i}", "calculate", {"expression": "1+1"})) for i in range(3)]
    jarvis, _, _ = make_jarvis(tmp_path, loop, max_tool_rounds=2)
    with pytest.raises(JarvisError, match="2 rounds"):
        jarvis.ask("Loop forever")
    assert jarvis.history == []


def test_api_errors_propagate_and_roll_back(tmp_path: Path) -> None:
    jarvis, _, _ = make_jarvis(tmp_path, [])  # the fake raises: no scripted turns
    with pytest.raises(AssertionError):
        jarvis.ask("Hello")
    assert jarvis.history == []


def test_reset_clears_history(tmp_path: Path) -> None:
    jarvis, _, _ = make_jarvis(tmp_path, [text_turn("Hi.")])
    jarvis.ask("Hello")
    jarvis.reset()
    assert jarvis.history == []
