"""The Streamlit web app: chat with Jarvis in a browser.

Run locally with `uv run --extra web streamlit run webapp/streamlit_app.py`.

The app runs in one of two modes:

- Private (the default): password-protected. It refuses to start without
  `JARVIS_APP_PASSWORD`, because a deployed app has a public URL and every message is billed
  to your Claude account. Notes go to your note store (Postgres or the JSON file).
- Public demo (`JARVIS_PUBLIC_DEMO=1`): anyone can use it, within limits that bound the cost:
  a message cap per visitor and per day, a low-cost model, short answers, and notes and
  documents that stay private to each visitor's browser tab and never touch your stores.
"""

from __future__ import annotations

import dataclasses
import hmac
import os
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Any

import anthropic
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from jarvis import __version__
from jarvis.assistant import Jarvis
from jarvis.cli import REFUSAL_NOTICE, explain_failure
from jarvis.config import ConfigError, Settings
from jarvis.documents import (
    DocumentStore,
    DocumentStoreError,
    LocalDocumentStore,
    open_documents,
)
from jarvis.memory_store import InMemoryStore, MemoryStoreError, NoteStore, open_store
from jarvis.tools import ToolOutcome, ToolRegistry, default_tools

PASSWORD_VAR = "JARVIS_APP_PASSWORD"
DEMO_VAR = "JARVIS_PUBLIC_DEMO"
PER_VISITOR_VAR = "JARVIS_DEMO_MESSAGES_PER_VISITOR"
PER_DAY_VAR = "JARVIS_DEMO_MESSAGES_PER_DAY"
NOTES_SHOWN = 50
MAX_PROMPT_CHARS = 2000
MAX_UPLOAD_BYTES = 1_000_000
DEMO_MAX_DOCUMENTS = 5
UPLOAD_TYPES = ["txt", "md"]
PROMPT_KEY = "prompt"

# Public demo defaults. JARVIS_MODEL and JARVIS_MAX_TOKENS still win when they are set.
DEMO_MODEL = "claude-haiku-5-5"
DEMO_MAX_TOKENS = 4096
REPO_URL = "https://github.com/salman-khan03/Jarvis-Ai"
_TRUE = ("1", "true", "yes", "on")
_FALSE = ("", "0", "false", "no", "off")


@dataclass(frozen=True)
class DemoLimits:
    """How much the public demo may be used: per visitor (browser tab) and per day."""

    per_visitor: int = 20
    per_day: int = 300

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> DemoLimits | None:
        """The demo limits, or None when the public demo is off."""
        env = os.environ if env is None else env
        flag = env.get(DEMO_VAR, "").strip().lower()
        if flag in _FALSE:
            return None
        if flag not in _TRUE:
            raise ConfigError(f"{DEMO_VAR} must be true or false; got {flag!r}")
        return cls(
            per_visitor=_positive_int(env, PER_VISITOR_VAR, cls.per_visitor),
            per_day=_positive_int(env, PER_DAY_VAR, cls.per_day),
        )


def _positive_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{name} must be an integer; got {raw!r}") from None
    if value <= 0:
        raise ConfigError(f"{name} must be positive; got {value}")
    return value


class DailyBudget:
    """A message allowance shared by every visitor, reset at midnight UTC. Thread-safe."""

    def __init__(self, limit: int, today: Callable[[], date] | None = None) -> None:
        self.limit = limit
        self._today = today or (lambda: datetime.now(UTC).date())
        self._day: date | None = None
        self._used = 0
        self._lock = threading.Lock()

    def take(self) -> bool:
        """Use one message of today's allowance; False when none is left."""
        with self._lock:
            day = self._today()
            if day != self._day:
                self._day, self._used = day, 0
            if self._used >= self.limit:
                return False
            self._used += 1
            return True


@st.cache_resource
def daily_budget(limit: int) -> DailyBudget:
    """One budget per server process, shared by all sessions."""
    return DailyBudget(limit)


def demo_settings(settings: Settings, env: Mapping[str, str] | None = None) -> Settings:
    """Settings for the public demo: the low-cost model and short answers, unless overridden.

    Visitors never get your MCP servers: their tools run with your tokens.
    """
    env = os.environ if env is None else env
    changes: dict[str, Any] = {"mcp_servers": ()}
    if not env.get("JARVIS_MODEL", "").strip():
        changes["model"] = DEMO_MODEL
    if not env.get("JARVIS_MAX_TOKENS", "").strip():
        changes["max_tokens"] = DEMO_MAX_TOKENS
    return dataclasses.replace(settings, **changes)


def make_client() -> Any:
    """The Claude client. Tests replace this function with one returning a fake."""
    return anthropic.Anthropic()


def export_secrets() -> None:
    """Copy root-level Streamlit secrets into the environment.

    Jarvis and the Anthropic SDK read their settings from environment variables. Streamlit
    usually exports root-level secrets itself; doing it here makes that explicit. Real
    environment variables win over secrets.
    """
    try:
        secrets = dict(st.secrets)
    except (FileNotFoundError, StreamlitSecretNotFoundError):
        return  # no secrets file: rely on the real environment
    for key, value in secrets.items():
        if isinstance(value, str):
            os.environ.setdefault(key, value)


def markdown_safe(text: str) -> str:
    """Stop Streamlit from rendering `$...$` as LaTeX: Jarvis often talks about prices."""
    return text.replace("$", r"\$")


def _signed_in(password: str) -> bool:
    if st.session_state.get("signed_in"):
        return True
    st.title("Jarvis")
    with st.form("sign_in"):
        entered = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in")
    if submitted:
        if hmac.compare_digest(entered.encode(), password.encode()):
            st.session_state.signed_in = True
            st.rerun()
        time.sleep(1)  # slow down password guessing
        st.error("Wrong password.")
    return False


def add_upload(documents: DocumentStore, name: str, data: bytes) -> str:
    """Add an uploaded file to the document store; raise ValueError to refuse it."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"{name} is larger than {MAX_UPLOAD_BYTES // 1_000_000} MB.")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"{name} is not UTF-8 text.") from None
    count = documents.add(name, text)
    return f"Added {name} ({count} chunk{'s' if count != 1 else ''})."


def _documents_panel(documents: DocumentStore, demo: DemoLimits | None) -> None:
    state = st.session_state
    with st.expander("Documents Jarvis can search"):
        st.caption(f"Stored in: {documents.backend}")
        upload = st.file_uploader("Add a text or Markdown file", type=UPLOAD_TYPES)
        # Streamlit keeps the file on every rerun, so add each upload once.
        if upload is None or upload.file_id in state.uploaded:
            return
        if demo is not None and len(state.uploaded) >= DEMO_MAX_DOCUMENTS:
            st.warning(f"The demo allows up to {DEMO_MAX_DOCUMENTS} documents per visitor.")
            return
        try:
            message = add_upload(documents, upload.name, upload.getvalue())
        except (ValueError, DocumentStoreError) as exc:
            st.error(str(exc))
            return
        state.uploaded.add(upload.file_id)
        st.success(message + " Ask Jarvis about it.")


def _sidebar(
    jarvis: Jarvis,
    store: NoteStore,
    documents: DocumentStore,
    settings: Settings,
    demo: DemoLimits | None,
) -> None:
    with st.sidebar:
        st.markdown(f"**Jarvis {__version__}**")
        st.caption(f"Model: `{settings.model}` · effort: {settings.effort}")
        if settings.mcp_servers:
            names = ", ".join(s.name for s in settings.mcp_servers)
            st.caption(f"MCP servers: {names}")
        if demo is not None:
            left = max(demo.per_visitor - st.session_state.demo_used, 0)
            st.info(
                f"Public demo: {left} of {demo.per_visitor} messages left. Notes you save "
                "are private to this tab and disappear when you close it."
            )
        elif settings.database_url is None:
            st.warning(
                "Notes are saved on this server's disk and are lost when it restarts. "
                "Set JARVIS_DATABASE_URL to keep them in Postgres."
            )
        else:
            st.caption("Notes: Postgres")
        if st.button("New conversation", use_container_width=True):
            jarvis.reset()
            st.session_state.messages = []
            st.rerun()
        with st.expander("Notes Jarvis remembers"):
            try:
                notes = store.search(limit=NOTES_SHOWN)
            except MemoryStoreError as exc:
                st.error(str(exc))
            else:
                if not notes:
                    st.caption("No notes yet.")
                for note in notes:
                    detail = f"`{note.id}` · {note.created_at}"
                    st.markdown(f"- {markdown_safe(note.text)}  \n  {detail}")
        _documents_panel(documents, demo)


def _show(message: dict[str, str]) -> None:
    with st.chat_message(message["role"]):
        if message.get("kind") == "error":
            st.error(message["content"])
        elif message.get("kind") == "refused":
            st.warning(message["content"])
        else:
            st.markdown(markdown_safe(message["content"]))


def _respond(jarvis: Jarvis, prompt: str) -> None:
    messages: list[dict[str, str]] = st.session_state.messages
    messages.append({"role": "user", "content": prompt})
    _show(messages[-1])

    with st.chat_message("assistant"):
        tool_line = st.empty()
        answer = st.empty()
        streamed: list[str] = []
        tools_used: list[str] = []

        def on_text(text: str) -> None:
            streamed.append(text)
            answer.markdown(markdown_safe("".join(streamed)) + " ▌")

        def on_tool(name: str, _input: object, outcome: ToolOutcome) -> None:
            tools_used.append(f"{name} ({'failed' if outcome.is_error else 'ok'})")
            tool_line.caption("Tools: " + ", ".join(tools_used))

        jarvis.on_text = on_text
        jarvis.on_tool = on_tool
        try:
            reply = jarvis.ask(prompt)
        except Exception as exc:
            message = explain_failure(exc)
            if message is None:
                raise
            answer.empty()
            st.error(message)
            messages.append({"role": "assistant", "content": message, "kind": "error"})
            return

        if reply.text:
            answer.markdown(markdown_safe(reply.text))
            messages.append({"role": "assistant", "content": reply.text})
        else:
            answer.empty()
        if reply.refused:
            st.warning(REFUSAL_NOTICE)
            messages.append({"role": "assistant", "content": REFUSAL_NOTICE, "kind": "refused"})


def _intro() -> None:
    st.markdown(
        "A personal assistant built on the Claude API, with tools for the date and time, "
        "exact arithmetic, a memory of notes and search over documents you add in the "
        "sidebar. Try one of these:\n\n"
        "- *What's 17.5% of 2,340?*\n"
        "- *What time is it in Tokyo right now?*\n"
        "- *Remember that my favourite language is Python*, then *What do you know about me?*"
    )
    st.caption(f"Source code and design notes: [{REPO_URL}]({REPO_URL})")


def _demo_refusal(demo: DemoLimits) -> str | None:
    """Use one message of the visitor's and the day's allowance, or say why there is none."""
    state = st.session_state
    if state.demo_used >= demo.per_visitor:
        return (
            f"This demo allows up to {demo.per_visitor} messages per visitor. Thanks for trying it!"
        )
    if not daily_budget(demo.per_day).take():
        return "The demo has reached today's message limit. Please try again tomorrow."
    state.demo_used += 1
    return None


def run_app() -> None:
    st.set_page_config(page_title="Jarvis", layout="centered")
    export_secrets()

    try:
        demo = DemoLimits.from_env()
    except ConfigError as exc:
        st.error(f"Configuration error: {exc}")
        st.stop()

    if demo is None:
        password = os.environ.get(PASSWORD_VAR, "")
        if not password:
            st.error(
                f"Set {PASSWORD_VAR} in the app's secrets before using Jarvis, or set "
                f"{DEMO_VAR} to run a public demo with usage limits. The app has a public "
                "URL, and every message is billed to your Claude account."
            )
            st.stop()
        if not _signed_in(password):
            st.stop()

    state = st.session_state
    try:
        settings = Settings.from_env()
        if demo is not None:
            settings = demo_settings(settings)
            # Visitors get their own notes: never your note store, never each other's.
            if "demo_store" not in state:
                state.demo_store = InMemoryStore()
                state.demo_used = 0
            store: NoteStore = state.demo_store
        else:
            store = open_store(settings)
    except ConfigError as exc:
        st.error(f"Configuration error: {exc}")
        st.stop()

    if "jarvis" not in state:
        try:
            # Opening Pinecone makes network calls, so do it once per session.
            documents: DocumentStore = (
                LocalDocumentStore() if demo is not None else open_documents(settings)
            )
        except (ConfigError, DocumentStoreError) as exc:
            st.error(f"Could not open the document store: {exc}")
            st.stop()
        tools = ToolRegistry(default_tools(store, documents=documents))
        state.jarvis = Jarvis(make_client(), settings, tools)
        state.documents = documents
        state.uploaded = set()
        state.messages = []
    jarvis: Jarvis = state.jarvis

    # Read the submitted message before drawing anything, so the sidebar's count and the
    # chat box's state already include it.
    prompt: str | None = state.get(PROMPT_KEY)
    refusal = _demo_refusal(demo) if prompt and demo is not None else None

    _sidebar(jarvis, store, state.documents, settings, demo)
    st.title("Jarvis")
    if demo is not None and not state.messages and not prompt:
        _intro()
    for message in state.messages:
        _show(message)
    used_up = demo is not None and state.demo_used >= demo.per_visitor
    st.chat_input(
        "Ask Jarvis anything", key=PROMPT_KEY, max_chars=MAX_PROMPT_CHARS, disabled=used_up
    )
    if prompt and refusal is not None:
        st.info(refusal)
    elif prompt:
        _respond(jarvis, prompt)
