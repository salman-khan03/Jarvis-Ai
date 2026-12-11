"""The Streamlit app, driven headlessly with Streamlit's AppTest and a fake Claude client."""

from __future__ import annotations

import os
import re
import tomllib
from collections.abc import Iterator
from pathlib import Path

import anthropic
import httpx2
import pytest
from streamlit.testing.v1 import AppTest

import jarvis.web
from jarvis.cli import REFUSAL_NOTICE
from jarvis.memory_store import MemoryStore
from tests.fakes import FakeClient, Turn, make_message, text_turn, tool_turn

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "webapp" / "streamlit_app.py"
PASSWORD = "correct horse battery staple"


@pytest.fixture(autouse=True)
def clean_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The app copies secrets into os.environ, so restore it whole after each test."""
    saved = dict(os.environ)
    for var in ("JARVIS_MODEL", "JARVIS_EFFORT", "JARVIS_MAX_TOKENS", "JARVIS_DATABASE_URL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("JARVIS_HOME", str(tmp_path))
    monkeypatch.setenv(jarvis.web.PASSWORD_VAR, PASSWORD)
    yield
    os.environ.clear()
    os.environ.update(saved)


def start(monkeypatch: pytest.MonkeyPatch, *turns: Turn) -> tuple[AppTest, FakeClient]:
    client = FakeClient(turns)
    monkeypatch.setattr(jarvis.web, "make_client", lambda: client)
    app = AppTest.from_file(str(APP), default_timeout=30)
    app.run()
    return app, client


def sign_in(app: AppTest, password: str = PASSWORD) -> AppTest:
    app.text_input[0].input(password)
    app.button[0].click()
    return app.run()


def chat(app: AppTest, prompt: str) -> AppTest:
    app.chat_input[0].set_value(prompt)
    return app.run()


def test_refuses_to_start_without_a_password(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(jarvis.web.PASSWORD_VAR)
    app, _ = start(monkeypatch)
    assert "JARVIS_APP_PASSWORD" in app.error[0].value
    assert not app.chat_input


def test_wrong_password_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("jarvis.web.time.sleep", lambda _s: None)
    app, _ = start(monkeypatch)
    sign_in(app, "guess")
    assert app.error[0].value == "Wrong password."
    assert not app.chat_input


def test_chat_reply_after_sign_in(monkeypatch: pytest.MonkeyPatch) -> None:
    app, client = start(monkeypatch, text_turn("Lunch costs $12 and dinner $30."))
    sign_in(app)
    chat(app, "What did I spend?")
    assert not app.exception
    shown = [m.value for m in app.markdown]
    assert "What did I spend?" in shown
    assert r"Lunch costs \$12 and dinner \$30." in shown  # $ escaped, not LaTeX
    assert client.calls[0]["messages"][0]["content"] == "What did I spend?"


def test_tool_use_saves_a_note_and_shows_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app, _ = start(
        monkeypatch,
        tool_turn(("t1", "remember", {"text": "Gate code is 4521"})),
        text_turn("Saved."),
    )
    sign_in(app)
    chat(app, "Remember the gate code 4521")
    assert not app.exception
    assert "Tools: remember (ok)" in [c.value for c in app.caption]
    assert [n.text for n in MemoryStore(tmp_path / "memory.json").all()] == ["Gate code is 4521"]
    app.run()  # the sidebar reads the store at the start of each run
    assert any("Gate code is 4521" in m.value for m in app.sidebar.markdown)


def test_api_error_is_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    error = anthropic.APIConnectionError(
        request=httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    )
    app, _ = start(monkeypatch, Turn(make_message([], "end_turn"), [], error=error))
    sign_in(app)
    chat(app, "hello")
    assert not app.exception
    assert app.error and "connect" in app.error[0].value.lower()
    app.run()  # the error stays in the history
    assert app.error


def test_refusal_shows_a_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    app, _ = start(monkeypatch, Turn(make_message([], "refusal"), []))
    sign_in(app)
    chat(app, "something it will not do")
    assert REFUSAL_NOTICE in [w.value for w in app.warning]


def test_new_conversation_clears_history(monkeypatch: pytest.MonkeyPatch) -> None:
    app, _ = start(monkeypatch, text_turn("Hi there."))
    sign_in(app)
    chat(app, "hello")
    assert "Hi there." in [m.value for m in app.markdown]
    app.sidebar.button[0].click()
    app.run()
    assert "Hi there." not in [m.value for m in app.markdown]
    assert app.session_state.jarvis.history == []


def test_sidebar_warns_when_notes_are_not_in_postgres(monkeypatch: pytest.MonkeyPatch) -> None:
    app, _ = start(monkeypatch)
    sign_in(app)
    assert "JARVIS_DATABASE_URL" in app.sidebar.warning[0].value
    assert "No notes yet." in [c.value for c in app.sidebar.caption]


def test_bad_configuration_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JARVIS_DATABASE_URL", "mysql://u:s3cret@host/db")
    app, _ = start(monkeypatch)
    sign_in(app)
    assert "Configuration error" in app.error[0].value
    assert "s3cret" not in app.error[0].value


def test_requirements_cover_the_package_and_web_extra() -> None:
    """Community Cloud installs webapp/requirements.txt, not the pyproject extras."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    wanted = project["dependencies"] + project["optional-dependencies"]["web"]
    lines = (ROOT / "webapp" / "requirements.txt").read_text().splitlines()
    names = {
        re.split(r"[\[<>=~! ]", line, maxsplit=1)[0].lower()
        for line in lines
        if line and not line.startswith("#")
    }
    for requirement in wanted:
        assert re.split(r"[\[<>=~! ]", requirement, maxsplit=1)[0].lower() in names, requirement
