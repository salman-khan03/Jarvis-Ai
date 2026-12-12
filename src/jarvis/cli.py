"""Command-line interface: `jarvis chat`, `jarvis ask "..."`, `jarvis notes`, `jarvis docs`."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TextIO

import anthropic

from jarvis import __version__
from jarvis.assistant import Jarvis, JarvisError, Reply
from jarvis.config import ConfigError, Settings
from jarvis.documents import DocumentStore, DocumentStoreError, open_documents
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
    docs = sub.add_parser("docs", help="manage the documents Jarvis can search")
    docs_sub = docs.add_subparsers(dest="docs_command", required=True)
    add = docs_sub.add_parser("add", help="add text or Markdown files (re-adding replaces them)")
    add.add_argument("files", nargs="+", type=Path, help="files to add")
    remove = docs_sub.add_parser("remove", help="remove a document by its name")
    remove.add_argument("name", help="the document's name (its file name when added)")
    search = docs_sub.add_parser("search", help="show the passages a search finds")
    search.add_argument("query", nargs="+", help="what to look for")
    sub.add_parser(
        "mcp", help="serve Jarvis's tools to an MCP client (Claude Desktop, Claude Code) over stdio"
    )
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
    if isinstance(exc, (JarvisError, MemoryStoreError, DocumentStoreError)):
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


def run_docs(args: argparse.Namespace, documents: DocumentStore, out: TextIO, err: TextIO) -> int:
    """`jarvis docs add|remove|search`."""
    out.write(f"Documents: {documents.backend}\n")
    if args.docs_command == "add":
        failed = 0
        for path in args.files:
            try:
                text = path.read_text(encoding="utf-8")
                count = documents.add(path.name, text)
            except (OSError, UnicodeDecodeError, ValueError) as exc:
                err.write(f"Could not add {path}: {exc}\n")
                failed += 1
                continue
            out.write(f"Added {path.name} ({count} chunk{'s' if count != 1 else ''}).\n")
        return 1 if failed else 0
    if args.docs_command == "remove":
        removed = documents.delete(args.name)
        if not removed:
            err.write(f"No document named {args.name}.\n")
            return 1
        out.write(f"Removed {args.name}.\n")
        return 0
    hits = documents.search(" ".join(args.query))
    if not hits:
        out.write("No matching passages.\n")
    for i, hit in enumerate(hits, 1):
        out.write(f"\n[{i}] {hit.source} (score {hit.score:.2f})\n{hit.text}\n")
    return 0


def run_mcp_server(store: NoteStore, documents: DocumentStore) -> int:
    """`jarvis mcp`: stdout carries the MCP protocol, so nothing else may print to it."""
    try:
        from jarvis import mcp_server
    except ImportError:
        raise ConfigError("the MCP server needs the MCP SDK; run `uv sync --extra mcp`") from None
    mcp_server.serve(ToolRegistry(default_tools(store, documents=documents)))
    return 0


def make_jarvis(
    store: NoteStore,
    settings: Settings,
    client: Any,
    out: TextIO,
    err: TextIO,
    documents: DocumentStore | None = None,
) -> Jarvis:
    def on_text(text: str) -> None:
        out.write(text)
        out.flush()

    def on_tool(name: str, _input: object, outcome: ToolOutcome) -> None:
        status = "failed" if outcome.is_error else "ok"
        err.write(f"\n  [tool: {name} - {status}]\n")
        err.flush()

    tools = ToolRegistry(default_tools(store, documents=documents))
    return Jarvis(client, settings, tools, on_text=on_text, on_tool=on_tool)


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

    try:
        documents = open_documents(settings)
        if args.command == "docs":
            return run_docs(args, documents, out, err)
        if args.command == "mcp":
            return run_mcp_server(store, documents)
    except ConfigError as exc:
        err.write(f"Configuration error: {exc}\n")
        return 2
    except DocumentStoreError as exc:
        err.write(f"Error: {exc}\n")
        return 1

    jarvis = make_jarvis(store, settings, client or anthropic.Anthropic(), out, err, documents)
    if args.command == "ask":
        reply = _ask_once(jarvis, " ".join(args.prompt), out, err)
        return 0 if reply is not None and not reply.refused else 1
    return run_chat(jarvis, store, out, err, read_line)
