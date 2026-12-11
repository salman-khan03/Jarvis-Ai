"""The Streamlit web app: chat with Jarvis in a browser.

Run locally with `uv run --extra web streamlit run webapp/streamlit_app.py`. The app is
password-protected and refuses to start without `JARVIS_APP_PASSWORD`, because a deployed
app has a public URL and every message is billed to your Claude account.
"""

from __future__ import annotations

import hmac
import os
import time
from typing import Any

import anthropic
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from jarvis import __version__
from jarvis.assistant import Jarvis
from jarvis.cli import REFUSAL_NOTICE, explain_failure
from jarvis.config import ConfigError, Settings
from jarvis.memory_store import MemoryStoreError, NoteStore, open_store
from jarvis.tools import ToolOutcome, ToolRegistry, default_tools

PASSWORD_VAR = "JARVIS_APP_PASSWORD"
NOTES_SHOWN = 50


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


def _sidebar(jarvis: Jarvis, store: NoteStore, settings: Settings) -> None:
    with st.sidebar:
        st.markdown(f"**Jarvis {__version__}**")
        st.caption(f"Model: `{settings.model}` · effort: {settings.effort}")
        if settings.database_url is None:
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


def run_app() -> None:
    st.set_page_config(page_title="Jarvis", layout="centered")
    export_secrets()

    password = os.environ.get(PASSWORD_VAR, "")
    if not password:
        st.error(
            f"Set {PASSWORD_VAR} in the app's secrets before using Jarvis. The app has a "
            "public URL, and every message is billed to your Claude account."
        )
        st.stop()
    if not _signed_in(password):
        st.stop()

    try:
        settings = Settings.from_env()
        store = open_store(settings)
    except ConfigError as exc:
        st.error(f"Configuration error: {exc}")
        st.stop()

    state = st.session_state
    if "jarvis" not in state:
        state.jarvis = Jarvis(make_client(), settings, ToolRegistry(default_tools(store)))
        state.messages = []
    jarvis: Jarvis = state.jarvis

    _sidebar(jarvis, store, settings)
    st.title("Jarvis")
    for message in state.messages:
        _show(message)
    prompt = st.chat_input("Ask Jarvis anything")
    if prompt:
        _respond(jarvis, prompt)
