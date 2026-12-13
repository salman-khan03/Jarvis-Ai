"""A stand-in for `groq.Groq` that replays scripted streamed turns."""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace, TracebackType
from typing import Any

import groq
import httpx
from groq.types.chat import ChatCompletionChunk


def chunk(delta: dict[str, Any], finish_reason: str | None = None) -> ChatCompletionChunk:
    return ChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "openai/gpt-oss-120b",
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
    )


def usage_chunk(prompt: int, completion: int, *, via: str = "usage") -> ChatCompletionChunk:
    """The final chunk Groq sends with token counts, as `usage` or inside `x_groq`."""
    usage = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }
    payload: dict[str, Any] = {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "openai/gpt-oss-120b",
        "choices": [],
    }
    payload["usage" if via == "usage" else "x_groq"] = (
        usage if via == "usage" else {"id": "req_1", "usage": usage}
    )
    return ChatCompletionChunk.model_validate(payload)


def tool_call_chunk(
    index: int, call_id: str | None = None, name: str | None = None, arguments: str = ""
) -> ChatCompletionChunk:
    fragment: dict[str, Any] = {"index": index, "function": {"arguments": arguments}}
    if call_id is not None:
        fragment["id"] = call_id
        fragment["type"] = "function"
    if name is not None:
        fragment["function"]["name"] = name
    return chunk({"tool_calls": [fragment]})


def text_turn(text: str, finish_reason: str = "stop") -> Turn:
    return Turn([chunk({"role": "assistant", "content": text}), chunk({}, finish_reason)])


def tool_turn(
    *calls: tuple[str, str, Any], text: str = "", finish_reason: str = "tool_calls"
) -> Turn:
    chunks = [chunk({"role": "assistant", "content": text})] if text else []
    for index, (call_id, name, args) in enumerate(calls):
        arguments = args if isinstance(args, str) else json.dumps(args)
        chunks.append(tool_call_chunk(index, call_id, name, arguments))
    chunks.append(chunk({}, finish_reason))
    return Turn(chunks)


@dataclass
class Turn:
    chunks: list[ChatCompletionChunk]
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

    def __iter__(self) -> Iterator[ChatCompletionChunk]:
        yield from self.turn.chunks
        if self.turn.error is not None:
            raise self.turn.error


@dataclass
class FakeCompletions:
    turns: list[Turn]
    calls: list[dict[str, Any]] = field(default_factory=list)

    def create(self, **kwargs: Any) -> FakeStream:
        # Snapshot the request: the real SDK serializes `messages` at call time.
        self.calls.append({**kwargs, "messages": copy.deepcopy(list(kwargs["messages"]))})
        if not self.turns:
            raise AssertionError("the fake client ran out of scripted turns")
        return FakeStream(self.turns.pop(0))


class FakeClient:
    def __init__(self, turns: Sequence[Turn]) -> None:
        self.completions = FakeCompletions(list(turns))
        self.chat = SimpleNamespace(completions=self.completions)

    @property
    def calls(self) -> list[dict[str, Any]]:
        return self.completions.calls


class HybridClient:
    """Streams scripted agent turns, answers guard checks with scripted scores, transcribes
    to a fixed text, and refuses server-side speech (as an account without TTS terms does)."""

    def __init__(self, turns: list[Turn], guard_scores: list[str] | None = None) -> None:
        self.turns = turns
        self.guard_scores = guard_scores or []
        self.streams = 0
        self.transcript = "what is the weather"
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.audio = SimpleNamespace(
            speech=SimpleNamespace(create=self._speech),
            transcriptions=SimpleNamespace(create=self._transcribe),
        )

    def _create(self, **kwargs: Any) -> Any:
        if kwargs.get("stream"):
            self.streams += 1
            return FakeStream(self.turns.pop(0))
        score = self.guard_scores.pop(0) if self.guard_scores else "0.01"
        message = SimpleNamespace(content=score)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    def _transcribe(self, **kwargs: Any) -> Any:
        return SimpleNamespace(text=self.transcript)

    def _speech(self, **kwargs: Any) -> Any:
        request = httpx.Request("POST", "https://api.groq.com")
        raise groq.BadRequestError(
            "model requires terms acceptance",
            response=httpx.Response(400, request=request),
            body=None,
        )
