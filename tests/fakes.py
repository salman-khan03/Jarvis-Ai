"""A stand-in for `anthropic.Anthropic` that replays scripted streamed turns."""

from __future__ import annotations

import copy
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace, TracebackType
from typing import Any

from anthropic.types.beta import BetaMessage


def make_message(content: list[dict[str, Any]], stop_reason: str) -> BetaMessage:
    return BetaMessage.model_validate(
        {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 10},
        }
    )


def text_turn(text: str, stop_reason: str = "end_turn") -> Turn:
    return Turn(make_message([{"type": "text", "text": text}], stop_reason), [text])


def tool_turn(*calls: tuple[str, str, Any], text: str = "") -> Turn:
    content: list[dict[str, Any]] = [{"type": "thinking", "thinking": "", "signature": "sig"}]
    if text:
        content.append({"type": "text", "text": text})
    content += [{"type": "tool_use", "id": i, "name": n, "input": inp} for i, n, inp in calls]
    return Turn(make_message(content, "tool_use"), [text] if text else [])


@dataclass
class Turn:
    message: BetaMessage
    text_chunks: list[str]
    error: Exception | None = None


class FakeStream:
    def __init__(self, turn: Turn) -> None:
        self.turn = turn

    def __enter__(self) -> FakeStream:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None

    def __iter__(self) -> Iterator[SimpleNamespace]:
        for chunk in self.turn.text_chunks:
            yield SimpleNamespace(type="text", text=chunk)
        if self.turn.error is not None:
            raise self.turn.error

    def get_final_message(self) -> BetaMessage:
        return self.turn.message


@dataclass
class FakeMessages:
    turns: list[Turn]
    calls: list[dict[str, Any]] = field(default_factory=list)

    def stream(self, **kwargs: Any) -> FakeStream:
        # Snapshot the request: the real SDK serializes `messages` at call time.
        self.calls.append({**kwargs, "messages": copy.deepcopy(list(kwargs["messages"]))})
        if not self.turns:
            raise AssertionError("the fake client ran out of scripted turns")
        return FakeStream(self.turns.pop(0))


class FakeClient:
    def __init__(self, turns: Sequence[Turn]) -> None:
        self.messages = FakeMessages(list(turns))
        self.beta = SimpleNamespace(messages=self.messages)

    @property
    def calls(self) -> list[dict[str, Any]]:
        return self.messages.calls
