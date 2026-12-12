"""The conversation loop: send the conversation to Claude, run requested tools, repeat."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

from anthropic.types.beta import (
    BetaContentBlockParam,
    BetaMessage,
    BetaMessageParam,
    BetaToolResultBlockParam,
)

from jarvis.config import Settings
from jarvis.tools import ToolOutcome, ToolRegistry

SYSTEM_PROMPT = """\
You are Jarvis, a personal AI assistant working with the user in their terminal.

Be direct and concise. Write plain text that reads well in a terminal; avoid tables and \
heavy Markdown.

You have tools for the current date and time, exact arithmetic, and a long-term memory of \
notes about the user that persists between conversations. Check memory with `recall` when \
earlier facts or preferences could matter, and save lasting facts with `remember` when the \
user shares them or asks you to. When a `search_documents` tool is available, use it for \
questions the user's own documents may answer, base the answer on the passages it returns, \
and name the source document. Only say you did something when a tool result confirms it."""

# Server-side refusal fallback: if the model declines for policy reasons, the API re-runs the
# request on the model's default fallback inside the same call. On a model without fallbacks,
# "default" runs the request on the requested model alone.
FALLBACK_BETA = "server-side-fallback-2026-07-01"
# The MCP connector: Anthropic's servers connect to the user's remote MCP servers and run
# their tools inside the same request; the results come back as mcp_tool_result blocks.
MCP_BETA = "mcp-client-2025-11-20"

MAX_JSON_RETRIES = 2


class JarvisError(RuntimeError):
    """A turn that could not be completed; the conversation is left as it was before it."""


@dataclass(frozen=True)
class Reply:
    text: str
    stop_reason: str | None
    refused: bool = False


TextCallback = Callable[[str], None]
ToolCallback = Callable[[str, object, ToolOutcome], None]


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
    ) -> None:
        # `client` is an `anthropic.Anthropic`; typed loosely so tests can pass a fake.
        self.client = client
        self.settings = settings
        self.tools = tools
        self.on_text = on_text or (lambda _text: None)
        self.on_tool = on_tool or (lambda _name, _input, _outcome: None)
        self.max_tool_rounds = max_tool_rounds
        self.history: list[BetaMessageParam] = []

    def reset(self) -> None:
        self.history.clear()

    def ask(self, prompt: str) -> Reply:
        """Send one user message and run the tool loop until Claude has answered."""
        checkpoint = len(self.history)
        self.history.append({"role": "user", "content": prompt})
        try:
            reply = self._run_turns()
        except BaseException:
            # Leave the conversation exactly as it was before this message, so the next
            # request is a clean continuation (an append-only history is what the API expects).
            del self.history[checkpoint:]
            raise
        if reply.refused:
            del self.history[checkpoint:]
        return reply

    def _run_turns(self) -> Reply:
        texts: list[str] = []
        tool_rounds = 0
        json_retries = 0
        while True:
            try:
                message = self._stream_turn(needs_separator=bool(texts))
                json_retries = 0
                self._report_mcp_calls(message)
            except ValueError:
                # Tool input JSON the SDK could not parse at all (raised from the stream
                # iterator). There is no tool_use id to answer, so re-issue the turn.
                json_retries += 1
                if json_retries > MAX_JSON_RETRIES:
                    raise JarvisError("Claude sent tool input that could not be parsed") from None
                continue

            text = "".join(b.text for b in message.content if b.type == "text")
            if text:
                texts.append(text)

            if message.stop_reason == "refusal":
                return Reply("\n\n".join(texts), message.stop_reason, refused=True)

            content = cast("list[BetaContentBlockParam]", message.content)
            if message.stop_reason == "pause_turn":
                self.history.append({"role": "assistant", "content": content})
                continue

            tool_uses = [b for b in message.content if b.type == "tool_use"]
            if not tool_uses:
                self.history.append({"role": "assistant", "content": content})
                return Reply("\n\n".join(texts), message.stop_reason)

            if message.stop_reason == "max_tokens":
                # A truncated tool input can still parse as a valid partial object.
                raise JarvisError(
                    "Claude's tool call was cut off at the token limit; "
                    "raise JARVIS_MAX_TOKENS and try again"
                )
            tool_rounds += 1
            if tool_rounds > self.max_tool_rounds:
                raise JarvisError(f"stopped after {self.max_tool_rounds} rounds of tool calls")

            results: list[BetaToolResultBlockParam] = []
            for block in tool_uses:
                outcome = self.tools.run(block.name, block.input)
                self.on_tool(block.name, block.input, outcome)
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": outcome.content,
                        "is_error": outcome.is_error,
                    }
                )
            # Send back the full assistant content (thinking and fallback blocks included,
            # unchanged), then every tool result in a single user message.
            self.history.append({"role": "assistant", "content": content})
            self.history.append({"role": "user", "content": results})

    def _report_mcp_calls(self, message: BetaMessage) -> None:
        """Tell on_tool about the MCP tools Anthropic ran for this message."""
        results = {b.tool_use_id: b for b in message.content if b.type == "mcp_tool_result"}
        for block in message.content:
            if block.type != "mcp_tool_use":
                continue
            result = results.get(block.id)
            if result is None:
                outcome = ToolOutcome("no result", is_error=True)
            else:
                content = result.content
                text = content if isinstance(content, str) else "".join(c.text for c in content)
                outcome = ToolOutcome(text, is_error=bool(result.is_error))
            self.on_tool(f"{block.server_name}/{block.name}", block.input, outcome)

    def _stream_turn(self, *, needs_separator: bool) -> BetaMessage:
        started = False
        servers = self.settings.mcp_servers
        tools: list[Any] = [*self.tools.params()]
        tools += [{"type": "mcp_toolset", "mcp_server_name": s.name} for s in servers]
        mcp: dict[str, Any] = {"mcp_servers": [s.to_param() for s in servers]} if servers else {}
        with self.client.beta.messages.stream(
            model=self.settings.model,
            max_tokens=self.settings.max_tokens,
            system=SYSTEM_PROMPT,
            messages=self.history,
            tools=tools,
            output_config={"effort": self.settings.effort},
            cache_control={"type": "ephemeral"},
            betas=[FALLBACK_BETA, MCP_BETA] if servers else [FALLBACK_BETA],
            fallbacks="default",
            **mcp,
        ) as stream:
            for event in stream:
                if event.type == "text":
                    if not started and needs_separator:
                        self.on_text("\n\n")
                    started = True
                    self.on_text(event.text)
            return cast(BetaMessage, stream.get_final_message())
