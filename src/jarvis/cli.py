"""Command-line interface: `jarvis chat`, `jarvis ask "..."`, `jarvis notes`."""

from __future__ import annotations

import argparse
import io
import sys
from collections.abc import Callable, Sequence
from typing import Any, TextIO

import groq
from dotenv import find_dotenv, load_dotenv

from jarvis import __version__
from jarvis.assistant import Jarvis, JarvisError, Reply
from jarvis.config import ConfigError, Settings
from jarvis.memory_store import MemoryStore, MemoryStoreError
from jarvis.providers import describe_api_error as describe_api_error
from jarvis.tools import ToolOutcome, ToolRegistry, default_tools

CHAT_HELP = """\
Commands:
  /help    show this help
  /notes   list what Jarvis remembers
  /reset   start a new conversation (memory notes are kept)
  /exit    quit (Ctrl-D also works)"""

REFUSAL_NOTICE = "[Jarvis declined this request. Try rephrasing it.]"
NO_CREDENTIALS = (
    "No Groq API key found. Set GROQ_API_KEY in your environment or in a .env file, "
    "then start Jarvis again."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="jarvis", description="Jarvis: a personal AI assistant powered by Groq."
    )
    parser.add_argument("--version", action="version", version=f"jarvis {__version__}")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("chat", help="start an interactive conversation (default)")
    ask = sub.add_parser("ask", help="ask one question and print the answer")
    ask.add_argument("prompt", nargs="+", help="the question")
    sub.add_parser("notes", help="list the notes Jarvis remembers")
    return parser


def format_notes(store: MemoryStore) -> str:
    notes = store.search(limit=1000)
    if not notes:
        return "Jarvis has no notes yet."
    return "\n".join(f"[{n.id}] ({n.created_at}) {n.text}" for n in notes)


def make_jarvis(settings: Settings, client: Any, out: TextIO, err: TextIO) -> Jarvis:
    def on_text(text: str) -> None:
        out.write(text)
        out.flush()

    def on_tool(name: str, _input: object, outcome: ToolOutcome) -> None:
        status = "failed" if outcome.is_error else "ok"
        err.write(f"\n  [tool: {name} - {status}]\n")
        err.flush()

    store = MemoryStore(settings.memory_path)
    return Jarvis(
        client, settings, ToolRegistry(default_tools(store)), on_text=on_text, on_tool=on_tool
    )


def _ask_once(jarvis: Jarvis, prompt: str, out: TextIO, err: TextIO) -> Reply | None:
    """Run one exchange; print any error and return None if it failed."""
    try:
        reply = jarvis.ask(prompt)
    except groq.GroqError as exc:
        err.write(f"\n{describe_api_error(exc)}\n")
        return None
    except (JarvisError, MemoryStoreError) as exc:
        err.write(f"\nError: {exc}\n")
        return None
    if reply.refused:
        err.write(f"\n{REFUSAL_NOTICE}\n")
    out.write("\n")
    out.flush()
    return reply


def run_chat(
    jarvis: Jarvis,
    store: MemoryStore,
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
    except ConfigError as exc:
        err.write(f"Configuration error: {exc}\n")
        return 2
    store = MemoryStore(settings.memory_path)

    if args.command == "notes":
        try:
            out.write(format_notes(store) + "\n")
        except MemoryStoreError as exc:
            err.write(f"Error: {exc}\n")
            return 1
        return 0

    if client is None:
        try:
            client = groq.Groq()
        except groq.GroqError:
            # The SDK refuses to build a client, before any request, when it has no key.
            err.write(f"{NO_CREDENTIALS}\n")
            return 1
    jarvis = make_jarvis(settings, client, out, err)
    if args.command == "ask":
        reply = _ask_once(jarvis, " ".join(args.prompt), out, err)
        return 0 if reply is not None and not reply.refused else 1
    return run_chat(jarvis, store, out, err, read_line)


def entry(argv: Sequence[str] | None = None) -> int:
    """Console entry point: load a .env file (searched upward from the current directory),
    then run. Variables already set in the environment win over the file."""
    load_dotenv(find_dotenv(usecwd=True))
    use_utf8(sys.stdout)
    use_utf8(sys.stderr)
    return main(argv)


def use_utf8(stream: TextIO) -> None:
    """Write UTF-8 even where the console default is a legacy code page (cp1252 on Windows),
    which cannot encode characters models emit, such as U+202F narrow no-break space."""
    if isinstance(stream, io.TextIOWrapper):
        stream.reconfigure(encoding="utf-8", errors="replace")
