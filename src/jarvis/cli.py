"""Command-line interface: `jarvis chat`, `jarvis ask "..."`, `jarvis notes`."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from typing import Any, TextIO

import anthropic

from jarvis import __version__
from jarvis.assistant import Jarvis, JarvisError, Reply
from jarvis.config import ConfigError, Settings
from jarvis.memory_store import MemoryStoreError, NoteStore, open_store
from jarvis.tools import ToolOutcome, ToolRegistry, default_tools

CHAT_HELP = """\
Commands:
  /help    show this help
  /notes   list what Jarvis remembers
  /reset   start a new conversation (memory notes are kept)
  /exit    quit (Ctrl-D also works)"""

REFUSAL_NOTICE = "[Jarvis declined this request. Try rephrasing it.]"
NO_CREDENTIALS = (
    "No Claude credentials found. Run `ant auth login`, or set ANTHROPIC_API_KEY, "
    "then start Jarvis again."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jarvis", description="Jarvis: a personal AI assistant powered by Claude."
    )
    parser.add_argument("--version", action="version", version=f"jarvis {__version__}")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("chat", help="start an interactive conversation (default)")
    ask = sub.add_parser("ask", help="ask one question and print the answer")
    ask.add_argument("prompt", nargs="+", help="the question")
    sub.add_parser("notes", help="list the notes Jarvis remembers")
    return parser


def describe_api_error(exc: anthropic.AnthropicError) -> str:
    if isinstance(exc, anthropic.AuthenticationError):
        return (
            "Claude rejected the credentials. Run `ant auth login`, "
            "or set ANTHROPIC_API_KEY, then try again."
        )
    if isinstance(exc, anthropic.PermissionDeniedError):
        return "These credentials are not allowed to use this model or feature."
    if isinstance(exc, anthropic.NotFoundError):
        return "Model not found. Check JARVIS_MODEL."
    if isinstance(exc, anthropic.RateLimitError):
        return "Rate limited by the Claude API. Wait a moment and try again."
    if isinstance(exc, anthropic.APIStatusError):
        if exc.status_code >= 500:
            return f"The Claude API had a server error ({exc.status_code}). Try again shortly."
        return f"Claude API error ({exc.status_code}): {exc.message}"
    if isinstance(exc, anthropic.APIConnectionError):
        return "Could not reach the Claude API. Check your network connection."
    return f"Claude API error: {exc}"


def explain_failure(exc: BaseException) -> str | None:
    """A user-facing message for a failed turn, or None if `exc` is a bug to re-raise."""
    if isinstance(exc, anthropic.AnthropicError):
        return describe_api_error(exc)
    if isinstance(exc, (JarvisError, MemoryStoreError)):
        return f"Error: {exc}"
    # The SDK raises a plain TypeError, before any request, when it finds no credentials.
    if isinstance(exc, TypeError) and "authentication method" in str(exc):
        return NO_CREDENTIALS
    return None


def format_notes(store: NoteStore) -> str:
    notes = store.search(limit=1000)
    if not notes:
        return "Jarvis has no notes yet."
    return "\n".join(f"[{n.id}] ({n.created_at}) {n.text}" for n in notes)


def make_jarvis(
    store: NoteStore, settings: Settings, client: Any, out: TextIO, err: TextIO
) -> Jarvis:
    def on_text(text: str) -> None:
        out.write(text)
        out.flush()

    def on_tool(name: str, _input: object, outcome: ToolOutcome) -> None:
        status = "failed" if outcome.is_error else "ok"
        err.write(f"\n  [tool: {name} - {status}]\n")
        err.flush()

    return Jarvis(
        client, settings, ToolRegistry(default_tools(store)), on_text=on_text, on_tool=on_tool
    )


def _ask_once(jarvis: Jarvis, prompt: str, out: TextIO, err: TextIO) -> Reply | None:
    """Run one exchange; print any error and return None if it failed."""
    try:
        reply = jarvis.ask(prompt)
    except Exception as exc:
        message = explain_failure(exc)
        if message is None:
            raise
        err.write(f"\n{message}\n")
        return None
    if reply.refused:
        err.write(f"\n{REFUSAL_NOTICE}\n")
    out.write("\n")
    out.flush()
    return reply


def run_chat(
    jarvis: Jarvis,
    store: NoteStore,
    out: TextIO,
    err: TextIO,
    read_line: Callable[[str], str] = input,
) -> int:
    out.write(f"Jarvis {__version__} online. Type /help for commands.\n")
    while True:
        try:
            line = read_line("\nyou > ").strip()
        except (EOFError, KeyboardInterrupt):
            out.write("\nGoodbye.\n")
            return 0
        if not line:
            continue
        if line in ("/exit", "/quit"):
            out.write("Goodbye.\n")
            return 0
        if line == "/help":
            out.write(CHAT_HELP + "\n")
        elif line == "/reset":
            jarvis.reset()
            out.write("Started a new conversation.\n")
        elif line == "/notes":
            out.write(format_notes(store) + "\n")
        elif line.startswith("/"):
            out.write(f"Unknown command {line}. Type /help for commands.\n")
        else:
            out.write("\njarvis > ")
            out.flush()
            try:
                _ask_once(jarvis, line, out, err)
            except KeyboardInterrupt:
                err.write("\n[interrupted]\n")


def main(
    argv: Sequence[str] | None = None,
    *,
    client: Any = None,
    out: TextIO | None = None,
    err: TextIO | None = None,
    read_line: Callable[[str], str] = input,
) -> int:
    out = out or sys.stdout
    err = err or sys.stderr
    args = build_parser().parse_args(argv)

    try:
        settings = Settings.from_env()
        store = open_store(settings)
    except ConfigError as exc:
        err.write(f"Configuration error: {exc}\n")
        return 2

    if args.command == "notes":
        try:
            out.write(format_notes(store) + "\n")
        except MemoryStoreError as exc:
            err.write(f"Error: {exc}\n")
            return 1
        return 0

    jarvis = make_jarvis(store, settings, client or anthropic.Anthropic(), out, err)
    if args.command == "ask":
        reply = _ask_once(jarvis, " ".join(args.prompt), out, err)
        return 0 if reply is not None and not reply.refused else 1
    return run_chat(jarvis, store, out, err, read_line)
