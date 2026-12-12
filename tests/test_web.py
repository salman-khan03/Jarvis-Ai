"""The Streamlit app, driven headlessly with Streamlit's AppTest and a fake Claude client."""

from __future__ import annotations

import contextlib
import os
import re
import tomllib
from collections.abc import Callable, Iterator
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import anthropic
import httpx2
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import jarvis.web
from jarvis.cli import REFUSAL_NOTICE
from jarvis.config import ConfigError, Settings
from jarvis.documents import DocumentStoreError, LocalDocumentStore, PineconeDocumentStore
from jarvis.memory_store import MemoryStore
from tests.fakes import FakeClient, Turn, make_message, text_turn, tool_turn

ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "webapp" / "streamlit_app.py"
PASSWORD = "correct horse battery staple"


@pytest.fixture(autouse=True)
def clean_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The app copies secrets into os.environ, so restore it whole after each test."""
    saved = dict(os.environ)
    for var in (
        "JARVIS_MODEL",
        "JARVIS_EFFORT",
        "JARVIS_MAX_TOKENS",
        "JARVIS_DATABASE_URL",
        "PINECONE_API_KEY",
        "JARVIS_PINECONE_INDEX",
        "JARVIS_MCP_SERVERS",
        jarvis.web.DEMO_VAR,
        jarvis.web.PER_VISITOR_VAR,
        jarvis.web.PER_DAY_VAR,
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("JARVIS_HOME", str(tmp_path))
    monkeypatch.setenv(jarvis.web.PASSWORD_VAR, PASSWORD)
    st.cache_resource.clear()  # the demo's daily budget is per process
    yield
    st.cache_resource.clear()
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


# --- Public demo --------------------------------------------------------------------------


@pytest.fixture
def demo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(jarvis.web.DEMO_VAR, "true")
    monkeypatch.delenv(jarvis.web.PASSWORD_VAR)  # the demo needs no password


@pytest.mark.usefixtures("demo")
def test_demo_needs_no_password_and_uses_the_low_cost_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, client = start(monkeypatch, text_turn("Hello!"))
    assert not app.text_input  # no sign-in form
    assert any("Try one of these" in m.value for m in app.markdown)
    chat(app, "hi")
    assert not app.exception
    assert "Hello!" in [m.value for m in app.markdown]
    assert client.calls[0]["model"] == jarvis.web.DEMO_MODEL
    assert client.calls[0]["max_tokens"] == jarvis.web.DEMO_MAX_TOKENS
    assert "19 of 20 messages left" in app.sidebar.info[0].value


@pytest.mark.usefixtures("demo")
def test_demo_respects_an_explicit_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JARVIS_MODEL", "claude-sonnet-5-5")
    app, client = start(monkeypatch, text_turn("Hi."))
    chat(app, "hi")
    assert client.calls[0]["model"] == "claude-sonnet-5-5"


@pytest.mark.usefixtures("demo")
def test_demo_notes_stay_in_the_tab_and_off_the_real_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A database the demo must never contact: connecting to it would fail the turn.
    monkeypatch.setenv("JARVIS_DATABASE_URL", "postgresql://u:p@127.0.0.1:1/notes")
    app, _ = start(
        monkeypatch,
        tool_turn(("t1", "remember", {"text": "Visitor likes Rust"})),
        text_turn("Saved."),
    )
    chat(app, "Remember that I like Rust")
    assert "Tools: remember (ok)" in [c.value for c in app.caption]
    app.run()
    assert any("Visitor likes Rust" in m.value for m in app.sidebar.markdown)
    assert not (tmp_path / "memory.json").exists()

    other_visitor, _ = start(monkeypatch)
    assert "No notes yet." in [c.value for c in other_visitor.sidebar.caption]


@pytest.mark.usefixtures("demo")
def test_demo_caps_messages_per_visitor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(jarvis.web.PER_VISITOR_VAR, "1")
    app, client = start(monkeypatch, text_turn("One."))
    chat(app, "first")
    assert app.chat_input[0].disabled
    assert len(client.calls) == 1
    assert "0 of 1 messages left" in app.sidebar.info[0].value


def test_demo_guard_refuses_past_the_visitor_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A disabled box can't be typed in, but a hand-made request could still send a message."""
    limits = jarvis.web.DemoLimits(per_visitor=1, per_day=2)
    visitor = SimpleNamespace(demo_used=0)
    monkeypatch.setattr(st, "session_state", visitor)
    assert jarvis.web._demo_refusal(limits) is None
    assert visitor.demo_used == 1
    refusal = jarvis.web._demo_refusal(limits)
    assert refusal is not None and "up to 1 messages per visitor" in refusal
    # The refused message didn't use the shared daily allowance.
    assert jarvis.web.daily_budget(2).take() is True
    assert jarvis.web.daily_budget(2).take() is False


@pytest.mark.usefixtures("demo")
def test_demo_caps_messages_per_day_across_visitors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(jarvis.web.PER_DAY_VAR, "1")
    first, first_client = start(monkeypatch, text_turn("One."))
    chat(first, "hello")
    assert len(first_client.calls) == 1

    second, second_client = start(monkeypatch)
    chat(second, "hello")
    assert second_client.calls == []
    assert "today's message limit" in second.main.info[0].value


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({jarvis.web.DEMO_VAR: "maybe"}, "must be true or false"),
        ({jarvis.web.DEMO_VAR: "1", jarvis.web.PER_DAY_VAR: "lots"}, "must be an integer"),
        ({jarvis.web.DEMO_VAR: "1", jarvis.web.PER_VISITOR_VAR: "0"}, "must be positive"),
    ],
)
def test_demo_limits_are_validated(env: dict[str, str], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        jarvis.web.DemoLimits.from_env(env)


def test_demo_limits_parse() -> None:
    assert jarvis.web.DemoLimits.from_env({}) is None
    assert jarvis.web.DemoLimits.from_env({jarvis.web.DEMO_VAR: "off"}) is None
    limits = jarvis.web.DemoLimits.from_env(
        {jarvis.web.DEMO_VAR: "Yes", jarvis.web.PER_VISITOR_VAR: "5", jarvis.web.PER_DAY_VAR: "50"}
    )
    assert limits == jarvis.web.DemoLimits(per_visitor=5, per_day=50)


def test_bad_demo_setting_is_reported_in_the_app(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(jarvis.web.DEMO_VAR, "maybe")
    app, _ = start(monkeypatch)
    assert "Configuration error" in app.error[0].value


def test_daily_budget_resets_each_day() -> None:
    today = [date(2026, 12, 11)]
    budget = jarvis.web.DailyBudget(2, today=lambda: today[0])
    assert [budget.take(), budget.take(), budget.take()] == [True, True, False]
    today[0] = date(2026, 12, 12)
    assert budget.take() is True


def test_demo_settings_keep_explicit_values() -> None:
    base = Settings()
    assert jarvis.web.demo_settings(base, {}).model == jarvis.web.DEMO_MODEL
    kept = jarvis.web.demo_settings(base, {"JARVIS_MODEL": "x", "JARVIS_MAX_TOKENS": "99"})
    assert (kept.model, kept.max_tokens) == (base.model, base.max_tokens)


# --- Documents ------------------------------------------------------------------------------


def test_signed_in_app_offers_document_search(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    app, client = start(monkeypatch, text_turn("Hi."))
    sign_in(app)
    expected = f"Stored in: local file {tmp_path / 'documents.json'}"
    assert expected in [c.value for c in app.sidebar.caption]
    chat(app, "hi")
    assert "search_documents" in [t["name"] for t in client.calls[0]["tools"]]


@pytest.mark.usefixtures("demo")
def test_demo_documents_stay_in_the_tab(monkeypatch: pytest.MonkeyPatch) -> None:
    # A Pinecone key the demo must ignore: visitors never write to the owner's index.
    monkeypatch.setenv("PINECONE_API_KEY", "pk-owner")
    monkeypatch.setattr(
        PineconeDocumentStore, "connect", lambda *a, **k: pytest.fail("demo opened Pinecone")
    )
    app, _ = start(monkeypatch)
    assert not app.error
    assert "Stored in: this browser tab only" in [c.value for c in app.sidebar.caption]


def test_document_store_failure_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_args: object, **_kwargs: object) -> None:
        raise DocumentStoreError("Pinecone error: [401] Invalid or missing API key")

    monkeypatch.setenv("PINECONE_API_KEY", "pk-wrong")
    monkeypatch.setattr(PineconeDocumentStore, "connect", broken)
    app, _ = start(monkeypatch)
    sign_in(app)
    assert "Could not open the document store: Pinecone error" in app.error[0].value


def test_add_upload_checks_size_and_encoding() -> None:
    docs = LocalDocumentStore()
    assert jarvis.web.add_upload(docs, "cv.md", b"Python and SQL") == ("Added cv.md (1 chunk).")
    assert docs.search("python")[0].source == "cv.md"
    with pytest.raises(ValueError, match="not UTF-8"):
        jarvis.web.add_upload(docs, "photo.md", b"\xff\xd8\xff")
    with pytest.raises(ValueError, match="larger than 1 MB"):
        jarvis.web.add_upload(docs, "big.md", b"a" * (jarvis.web.MAX_UPLOAD_BYTES + 1))


class FakeStreamlit:
    """Records what the documents panel shows; AppTest cannot drive a file uploader."""

    def __init__(self, upload: object) -> None:
        self.upload = upload
        self.shown: list[tuple[str, str]] = []

    def expander(self, _label: str) -> contextlib.nullcontext[None]:
        return contextlib.nullcontext()

    def file_uploader(self, _label: str, **_kwargs: object) -> object:
        return self.upload

    def __getattr__(self, kind: str) -> Callable[[str], None]:
        return lambda text: self.shown.append((kind, text))


def _panel(
    monkeypatch: pytest.MonkeyPatch,
    docs: LocalDocumentStore,
    upload: object,
    uploaded: set[str],
    demo: jarvis.web.DemoLimits | None = None,
) -> list[tuple[str, str]]:
    fake = FakeStreamlit(upload)
    for name in ("expander", "file_uploader", "caption", "success", "error", "warning"):
        monkeypatch.setattr(st, name, getattr(fake, name))
    monkeypatch.setattr(st, "session_state", SimpleNamespace(uploaded=uploaded))
    jarvis.web._documents_panel(docs, demo)
    return fake.shown


def _upload(file_id: str, name: str, data: bytes) -> SimpleNamespace:
    return SimpleNamespace(file_id=file_id, name=name, getvalue=lambda: data)


def test_documents_panel_adds_each_upload_once(monkeypatch: pytest.MonkeyPatch) -> None:
    docs, uploaded = LocalDocumentStore(), set[str]()
    upload = _upload("f1", "trip.md", b"Flight to Lisbon at 07:40")
    shown = _panel(monkeypatch, docs, upload, uploaded)
    assert ("success", "Added trip.md (1 chunk). Ask Jarvis about it.") in shown
    assert uploaded == {"f1"}
    # Streamlit reruns the script with the same file still in the uploader.
    assert _panel(monkeypatch, docs, upload, uploaded) == [
        ("caption", "Stored in: this browser tab only")
    ]


def test_documents_panel_reports_bad_files(monkeypatch: pytest.MonkeyPatch) -> None:
    uploaded = set[str]()
    shown = _panel(monkeypatch, LocalDocumentStore(), _upload("f1", "x.md", b"\xff"), uploaded)
    assert ("error", "x.md is not UTF-8 text.") in shown
    assert uploaded == set()


def test_documents_panel_caps_demo_uploads(monkeypatch: pytest.MonkeyPatch) -> None:
    docs = LocalDocumentStore()
    uploaded = {f"f{i}" for i in range(jarvis.web.DEMO_MAX_DOCUMENTS)}
    limits = jarvis.web.DemoLimits()
    shown = _panel(monkeypatch, docs, _upload("new", "a.md", b"text"), uploaded, limits)
    assert shown[-1][0] == "warning"
    assert docs.search("text") == []
    # Outside the demo there is no cap.
    shown = _panel(monkeypatch, docs, _upload("new", "a.md", b"text"), uploaded)
    assert shown[-1][0] == "success"


# --- MCP --------------------------------------------------------------------------------------

SERVERS = '[{"name": "github", "url": "https://mcp.example.com/mcp", "authorization_token": "t"}]'


def test_signed_in_app_lists_mcp_servers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JARVIS_MCP_SERVERS", SERVERS)
    app, client = start(monkeypatch, text_turn("Hi."))
    sign_in(app)
    assert "MCP servers: github" in [c.value for c in app.sidebar.caption]
    chat(app, "hi")
    assert client.calls[0]["mcp_servers"][0]["name"] == "github"


@pytest.mark.usefixtures("demo")
def test_demo_never_uses_the_owners_mcp_servers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JARVIS_MCP_SERVERS", SERVERS)
    app, client = start(monkeypatch, text_turn("Hi."))
    chat(app, "hi")
    assert "mcp_servers" not in client.calls[0]
    assert not any("MCP servers" in c.value for c in app.sidebar.caption)
