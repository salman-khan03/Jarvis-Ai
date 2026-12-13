"""The conversation loop: send the conversation to Groq, run requested tools, repeat."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import groq

from jarvis.config import Settings
from jarvis.tools import ToolOutcome, ToolRegistry

SYSTEM_PROMPT = """\
You are Jarvis, a personal AI assistant working with the user in their terminal.

Be direct and concise. Write plain text that reads well in a terminal; avoid tables and \
heavy Markdown.

You have tools for the current date and time, exact arithmetic, and a long-term memory of \
notes about the user that persists between conversations. Check memory with `recall` when \
earlier facts or preferences could matter, and save lasting facts with `remember` when the \
user shares them or asks you to. Only say you did something when a tool result confirms it."""

# Groq rejects a tool call the model formatted badly with a `tool_use_failed` error. There is
# no tool call id to answer, so the turn is re-issued, at most this many times.
MAX_TOOL_CALL_RETRIES = 2

Message = dict[str, Any]


class JarvisError(RuntimeError):
    """A turn that could not be completed; the conversation is left as it was before it."""


@dataclass(frozen=True)
class Reply:
    text: str
    stop_reason: str | None
    refused: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tool_calls: int = 0


TextCallback = Callable[[str], None]
ToolCallback = Callable[[str, object, ToolOutcome], None]


@dataclass
class _ToolCall:
    id: str = ""
    name: str = ""
    arguments: str = ""


@dataclass
class _Turn:
    text: str
    finish_reason: str | None
    tool_calls: list[_ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


def is_tool_use_failed(exc: groq.APIError) -> bool:
    """True for Groq's error for a malformed tool call (a 400, or an error event mid-stream)."""
    body = exc.body
    if not isinstance(body, dict):
        return False
    error = body.get("error", body)
    return isinstance(error, dict) and error.get("code") == "tool_use_failed"


class Jarvis:
    def __init__(
        self,
        client: Any,
        settings: Settings,
        tools: ToolRegistry,
        *,
        on_text: TextCallback | None = None,
        on_tool: ToolCallback | None = None,
        max_tool_rounds: int = 20,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        # `client` is a `groq.Groq`; typed loosely so tests can pass a fake.
        self.client = client
        self.settings = settings
        self.tools = tools
        self.on_text = on_text or (lambda _text: None)
        self.on_tool = on_tool or (lambda _name, _input, _outcome: None)
        self.max_tool_rounds = max_tool_rounds
        self.system_prompt = system_prompt
        self.history: list[Message] = []

    def reset(self) -> None:
        self.history.clear()

    def ask(self, prompt: str) -> Reply:
        """Send one user message and run the tool loop until the model has answered."""
        checkpoint = len(self.history)
        self.history.append({"role": "user", "content": prompt})
        try:
            reply = self._run_turns()
        except BaseException:
            # Leave the conversation exactly as it was before this message, so a failed turn
            # never leaves a tool call without its result in the history.
            del self.history[checkpoint:]
            raise
        if reply.refused:
            del self.history[checkpoint:]
        return reply

    def _run_turns(self) -> Reply:
        texts: list[str] = []
        tool_rounds = 0
        retries = 0
        prompt_tokens = completion_tokens = tool_calls = 0

        def finish(stop_reason: str | None, refused: bool = False) -> Reply:
            return Reply(
                "\n\n".join(texts),
                stop_reason,
                refused,
                prompt_tokens,
                completion_tokens,
                tool_calls,
            )

        while True:
            try:
                turn = self._stream_turn(needs_separator=bool(texts))
                retries = 0
            except groq.APIError as exc:
                if not is_tool_use_failed(exc):
                    raise
                retries += 1
                if retries > MAX_TOOL_CALL_RETRIES:
                    raise JarvisError(
                        "the model kept sending tool calls Groq could not parse"
                    ) from None
                continue

            if turn.text:
                texts.append(turn.text)
            prompt_tokens += turn.prompt_tokens
            completion_tokens += turn.completion_tokens

            if turn.finish_reason == "content_filter":
                return finish(turn.finish_reason, refused=True)

            if not turn.tool_calls:
                self.history.append({"role": "assistant", "content": turn.text})
                return finish(turn.finish_reason)

            if turn.finish_reason == "length":
                # A truncated tool call can still parse as a valid partial object.
                raise JarvisError(
                    "the model's tool call was cut off at the token limit; "
                    "raise JARVIS_MAX_TOKENS and try again"
                )
            tool_rounds += 1
            if tool_rounds > self.max_tool_rounds:
                raise JarvisError(f"stopped after {self.max_tool_rounds} rounds of tool calls")

            self.history.append(
                {
                    "role": "assistant",
                    "content": turn.text,
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {"name": call.name, "arguments": call.arguments},
                        }
                        for call in turn.tool_calls
                    ],
                }
            )
            for call in turn.tool_calls:
                tool_calls += 1
                outcome = self._run_tool(call)
                content = f"Error: {outcome.content}" if outcome.is_error else outcome.content
                self.history.append({"role": "tool", "tool_call_id": call.id, "content": content})

    def _run_tool(self, call: _ToolCall) -> ToolOutcome:
        raw: object = call.arguments
        try:
            raw = json.loads(call.arguments or "{}")
        except json.JSONDecodeError as exc:
            outcome = ToolOutcome(f"arguments for {call.name} are not valid JSON: {exc}", True)
        else:
            outcome = self.tools.run(call.name, raw)
        self.on_tool(call.name, raw, outcome)
        return outcome

    def _stream_turn(self, *, needs_separator: bool) -> _Turn:
        request: dict[str, Any] = {
            "model": self.settings.model,
            "messages": [{"role": "system", "content": self.system_prompt}, *self.history],
            "tools": self.tools.params(),
            "max_completion_tokens": self.settings.max_tokens,
            "stream": True,
        }
        if self.settings.effort is not None:
            request["reasoning_effort"] = self.settings.effort

        texts: list[str] = []
        calls: dict[int, _ToolCall] = {}
        finish_reason: str | None = None
        tokens = [0, 0]
        with self.client.chat.completions.create(**request) as stream:
            for chunk in stream:
                # Groq reports token usage on the last chunk (as `usage`, and as `x_groq.usage`).
                used = getattr(chunk, "usage", None) or getattr(
                    getattr(chunk, "x_groq", None), "usage", None
                )
                if used is not None:
                    tokens = [used.prompt_tokens or 0, used.completion_tokens or 0]
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                delta = choice.delta
                if delta.content:
                    if not texts and needs_separator:
                        self.on_text("\n\n")
                    texts.append(delta.content)
                    self.on_text(delta.content)
                # Tool calls stream as fragments keyed by index; the id and name arrive once,
                # the JSON arguments may be split across chunks.
                for fragment in delta.tool_calls or []:
                    call = calls.setdefault(fragment.index, _ToolCall())
                    if fragment.id:
                        call.id = fragment.id
                    if fragment.function is not None:
                        if fragment.function.name:
                            call.name = fragment.function.name
                        if fragment.function.arguments:
                            call.arguments += fragment.function.arguments
                if choice.finish_reason:
                    finish_reason = choice.finish_reason
        return _Turn(
            "".join(texts), finish_reason, [calls[i] for i in sorted(calls)], tokens[0], tokens[1]
        )
