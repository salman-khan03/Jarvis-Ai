"""Shared pieces of the JARVIS website: services, session, and every page's content.

Pages live in app/screens/ and call into this module; app/streamlit_app.py is the entry point.
This file only renders. Accounts, the agent, RAG, the guard, rate limits and metrics live in
the `jarvis` package (see jarvis.webapp and jarvis.services), shared with the mobile API.
"""

from __future__ import annotations

import hashlib
import os
import time
import uuid
from typing import Any

import groq
import hud
import pandas as pd
import streamlit as st

import jarvis.services as shared
from jarvis.accounts import AccountError, User
from jarvis.assistant import JarvisError
from jarvis.config import ConfigError, load_env_files
from jarvis.evals import DEFAULT_CASES, run_eval, to_rows
from jarvis.pg_memory import PgMemoryStore
from jarvis.providers import API_ERRORS, ModelChoice, UnknownModel, describe_api_error
from jarvis.rag import SUPPORTED_TYPES, IngestError, KnowledgeBase
from jarvis.services import Services
from jarvis.tools import ToolOutcome
from jarvis.voice import DEFAULT_VOICE, VoiceUnavailable, synthesize, transcribe
from jarvis.webapp import (
    MAX_MESSAGE_CHARS,
    RateLimited,
    build_agent,
    run_turn,
    usage_summary,
    user_tools,
)

IDLE_TIMEOUT_SECONDS = 30 * 60
VOICES = ("troy", "daniel", "austin", "autumn", "diana", "hannah")


def load_environment() -> None:
    """.env.local / .env for local runs; Streamlit secrets when deployed. Real env vars win."""
    load_env_files()
    try:
        for key, value in st.secrets.items():
            if isinstance(value, str):
                os.environ.setdefault(key, value)
    except Exception:  # no secrets file is normal locally; Streamlit raises several types here
        pass


@st.cache_resource(show_spinner="Bringing systems online…")
def services() -> Services:
    load_environment()
    # Looked up at call time (not imported by name) so tests can substitute fakes.
    return shared.load_services()


def require_services() -> Services:
    """The shared services, or a configuration error page (and stop) if they cannot start."""
    try:
        return services()
    except ConfigError as exc:
        hud.core()
        hud.title("JARVIS", "configuration required")
        st.error(f"Configuration error: {exc}")
        st.info("Set GROQ_API_KEY and DATABASE_URL in .env (local) or in the app's secrets.")
        st.stop()


def require_user() -> User:
    user = current_user()
    if user is None:
        st.stop()
    return user


# --- session ---------------------------------------------------------------------------------


def current_user() -> User | None:
    user: User | None = st.session_state.get("user")
    if user is None:
        return None
    if time.time() - st.session_state.get("last_active", 0) > IDLE_TIMEOUT_SECONDS:
        sign_out("Signed out after 30 minutes of inactivity.")
        return None
    st.session_state.last_active = time.time()
    return user


def sign_in_as(user: User) -> None:
    st.session_state.clear()
    st.session_state.user = user
    st.session_state.last_active = time.time()
    st.session_state.messages = []


def sign_out(notice: str | None = None) -> None:
    st.session_state.clear()
    if notice:
        st.session_state.notice = notice


def auth_page() -> None:
    svc = require_services()
    hud.core(150)
    hud.title("JARVIS", "personal intelligence system")
    if notice := st.session_state.pop("notice", None):
        st.info(notice)
    _, middle, _ = st.columns([1, 1.4, 1])
    with middle:
        sign_in_tab, sign_up_tab = st.tabs(["Sign in", "Create account"])
        with sign_in_tab, st.form("sign_in"):
            username = st.text_input("Username", autocomplete="username")
            password = st.text_input("Password", type="password", autocomplete="current-password")
            if st.form_submit_button("Authenticate", use_container_width=True):
                try:
                    sign_in_as(svc.accounts.sign_in(username, password))
                    st.rerun()
                except AccountError as exc:
                    st.error(str(exc))
        with sign_up_tab, st.form("sign_up"):
            username = st.text_input("Choose a username", autocomplete="username")
            password = st.text_input(
                "Password (10+ characters)", type="password", autocomplete="new-password"
            )
            confirm = st.text_input(
                "Confirm password", type="password", autocomplete="new-password"
            )
            if st.form_submit_button("Create account", use_container_width=True):
                if password != confirm:
                    st.error("Passwords do not match.")
                else:
                    try:
                        sign_in_as(svc.accounts.sign_up(username, password))
                        st.rerun()
                    except AccountError as exc:
                        st.error(str(exc))


# --- chat ------------------------------------------------------------------------------------


def chat_page(user: User) -> None:
    svc = require_services()
    voice_on = st.session_state.get("voice_on", True)
    hud.core(96)
    hud.title("JARVIS", f"at your service, {user.username}")
    hud.status_bar(
        [
            ("Systems online", "ok"),
            (svc.settings.model.split("/")[-1], "ok"),
            ("Injection guard", "ok" if svc.web.guard_enabled else "off"),
            ("Voice", "ok" if voice_on else "off"),
        ]
    )

    chat_col, side_col = st.columns([2.3, 1], gap="medium")
    with side_col:
        activity_box = st.empty()
        last = next((m for m in reversed(st.session_state.messages) if m.get("activity")), None)
        activity_box.markdown(
            hud.activity_html(last["activity"] if last else []), unsafe_allow_html=True
        )
        audio = st.audio_input("Voice command", key=f"mic_{st.session_state.get('mic', 0)}")

    with chat_col:
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                if message.get("blocked"):
                    hud.alert("Security protocol", message["content"])
                else:
                    st.markdown(message["content"])
                if message.get("meta"):
                    st.caption(message["meta"])

        prompt = st.chat_input("Ask JARVIS anything…", max_chars=MAX_MESSAGE_CHARS)
        if audio is not None:
            data = audio.getvalue()
            digest = hashlib.sha256(data).hexdigest()
            if digest != st.session_state.get("last_audio"):
                st.session_state.last_audio = digest
                st.session_state.mic = st.session_state.get("mic", 0) + 1
                try:
                    prompt = transcribe(svc.client, data, "voice.wav") or prompt
                except (groq.GroqError, ValueError) as exc:
                    st.error(f"Could not transcribe: {exc}")
        if prompt:
            answer(user, prompt.strip(), activity_box, voice_on)


def answer(user: User, prompt: str, activity_box: Any, voice_on: bool) -> None:
    svc = require_services()
    if not prompt:
        return
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    steps: list[hud.Step] = [hud.Step("guard", "Screening message for prompt injection")]
    activity_box.markdown(hud.activity_html(steps), unsafe_allow_html=True)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        buffer: list[str] = []

        def on_text(text: str) -> None:
            buffer.append(text)
            placeholder.markdown("".join(buffer) + " ▌")

        def on_tool(name: str, raw: object, outcome: ToolOutcome) -> None:
            detail = outcome.content.splitlines()[0][:140] if outcome.content else ""
            steps.append(hud.Step(name, detail, ok=not outcome.is_error))
            activity_box.markdown(hud.activity_html(steps), unsafe_allow_html=True)

        jarvis = agent_for(user)
        model = current_model()
        svc.point_agent(jarvis, model)
        jarvis.on_text, jarvis.on_tool = on_text, on_tool
        try:
            outcome = run_turn(
                jarvis,
                svc.db,
                user.id,
                prompt,
                config=svc.web,
                guard=svc.guard,
                conversation_id=conversation_id(),
                cost=model.cost,
            )
        except RateLimited as exc:
            placeholder.empty()
            st.warning(str(exc))
            st.session_state.messages.pop()
            return
        except API_ERRORS as exc:
            placeholder.empty()
            st.error(describe_api_error(exc))
            st.session_state.messages.pop()
            return
        except JarvisError as exc:
            placeholder.empty()
            st.error(f"I couldn't complete that: {exc}")
            st.session_state.messages.pop()
            return

        if outcome.blocked:
            placeholder.empty()
            text = (
                "That message looks like a prompt-injection attempt "
                f"(risk score {outcome.guard_score:.2f}), so I did not act on it."
            )
            steps.append(hud.Step("guard", "Blocked: likely prompt injection", alert=True))
            activity_box.markdown(hud.activity_html(steps), unsafe_allow_html=True)
            hud.alert("Security protocol", text)
            st.session_state.messages.append(
                {"role": "assistant", "content": text, "blocked": True, "activity": steps}
            )
            return

        reply = outcome.reply
        assert reply is not None
        if outcome.guard_error:
            steps[0] = hud.Step("guard", "Guard unavailable; message not screened", alert=True)
        else:
            steps[0] = hud.Step("guard", f"Message cleared (risk {outcome.guard_score or 0:.2f})")
        activity_box.markdown(hud.activity_html(steps), unsafe_allow_html=True)
        text = reply.text or "_(no answer)_"
        if reply.refused:
            text = "I can't help with that one. Try rephrasing it."
        placeholder.markdown(text)
        meta = (
            f"⏱ {outcome.latency_ms / 1000:.1f}s · {reply.prompt_tokens + reply.completion_tokens}"
            f" tokens · {reply.tool_calls} tool call(s) · {model.model}"
        )
        st.caption(meta)
        if voice_on and reply.text and not reply.refused:
            speak(reply.text, steps, activity_box)
    st.session_state.messages.append(
        {"role": "assistant", "content": text, "meta": meta, "activity": steps}
    )


def speak(text: str, steps: list[hud.Step], activity_box: Any) -> None:
    svc = require_services()
    if not st.session_state.get("server_voice_unavailable"):
        try:
            audio = synthesize(svc.client, text, st.session_state.get("voice", DEFAULT_VOICE))
            st.audio(audio, format="audio/wav", autoplay=True)
            return
        except VoiceUnavailable as exc:
            # Remember for this session, so we do not retry on every message.
            st.session_state.server_voice_unavailable = True
            steps.append(
                hud.Step("voice", f"Server voice unavailable, using browser voice ({exc})"[:140])
            )
            activity_box.markdown(hud.activity_html(steps), unsafe_allow_html=True)
        except groq.GroqError:
            pass
    hud.browser_speak(text)


def conversation_id() -> str:
    """Groups this session's turns so metrics can report tokens and cost per conversation."""
    if "conversation_id" not in st.session_state:
        st.session_state.conversation_id = f"web_{uuid.uuid4().hex[:16]}"
    return str(st.session_state.conversation_id)


def current_model() -> ModelChoice:
    svc = require_services()
    try:
        return svc.models().resolve(st.session_state.get("model_key"))
    except UnknownModel:  # the catalog changed since it was picked
        st.session_state.pop("model_key", None)
        return svc.models().default


def agent_for(user: User) -> Any:
    svc = require_services()
    if "agent" not in st.session_state:
        tools = user_tools(svc.db, user.id, svc.embed, svc.guard)
        st.session_state.agent = build_agent(svc.client, svc.settings, tools)
    return st.session_state.agent


# --- knowledge, memory, insights -------------------------------------------------------------


def knowledge_page(user: User) -> None:
    svc = require_services()
    st.markdown("### ▤ Knowledge base")
    st.caption(
        "Upload PDFs, text or Markdown. JARVIS searches them when you ask questions and cites "
        "the file and page. Only you can see your documents."
    )
    kb = KnowledgeBase(svc.db, user.id, svc.embed)
    with st.form("upload", clear_on_submit=True):
        files = st.file_uploader(
            "Documents",
            type=[t.lstrip(".") for t in SUPPORTED_TYPES],
            accept_multiple_files=True,
        )
        if st.form_submit_button("Ingest documents") and files:
            for file in files:
                with st.status(f"Ingesting {file.name}…") as status:
                    try:
                        result = kb.ingest(file.name, file.getvalue())
                        status.update(
                            label=f"{result.filename}: {result.pages} page(s), "
                            f"{result.chunks} passage(s) indexed",
                            state="complete",
                        )
                    except IngestError as exc:
                        status.update(label=str(exc), state="error")
    docs = kb.documents()
    if not docs:
        st.info("No documents yet.")
    for doc in docs:
        name_col, info_col, delete_col = st.columns([3, 2, 1])
        name_col.markdown(f"**{doc.filename}**")
        info_col.caption(f"{doc.pages} page(s) · {doc.chunks} passages · {doc.created_at:%d %b %Y}")
        if delete_col.button("Delete", key=f"del_doc_{doc.id}"):
            kb.delete(doc.id)
            st.rerun()


def memory_page(user: User) -> None:
    svc = require_services()
    st.markdown("### ⟲ Long-term memory")
    st.caption(
        "Facts JARVIS remembers about you, recalled by meaning. Ask it to remember or forget."
    )
    store = PgMemoryStore(svc.db, user.id, svc.embed)
    with st.form("add_note", clear_on_submit=True):
        text = st.text_input("Teach JARVIS something about you")
        if st.form_submit_button("Remember") and text.strip():
            store.add(text[:1000])
            st.rerun()
    notes = store.all()
    if not notes:
        st.info("Nothing remembered yet.")
    for note in notes:
        text_col, delete_col = st.columns([5, 1])
        text_col.markdown(note.text)
        text_col.caption(note.created_at)
        if delete_col.button("Forget", key=f"forget_{note.id}"):
            store.delete(note.id)
            st.rerun()


def insights_page(user: User) -> None:
    svc = require_services()
    st.markdown("### ◈ Insights")
    rows = svc.db.interactions(user.id)
    answered = [r for r in rows if not r.blocked]
    usage = usage_summary(rows)
    cols = st.columns(5)
    cols[0].metric("Messages", usage.messages)
    cols[1].metric(
        "Avg latency",
        f"{usage.avg_latency_ms / 1000:.2f}s" if usage.avg_latency_ms is not None else "-",
    )
    cols[2].metric("Tokens", f"{usage.tokens:,}")
    cols[3].metric("Tool calls", usage.tool_calls)
    cols[4].metric("Blocked", usage.blocked)
    more = st.columns(4)
    more[0].metric("Conversations", usage.conversations)
    more[1].metric(
        "Tokens / conversation",
        f"{usage.avg_tokens_per_conversation:,}" if usage.avg_tokens_per_conversation else "-",
    )
    more[2].metric(
        "Est. cost",
        f"${usage.est_cost_usd:.4f}" if usage.est_cost_usd is not None else "-",
    )
    more[3].metric(
        "Est. cost / conversation",
        f"${usage.avg_cost_per_conversation_usd:.5f}"
        if usage.avg_cost_per_conversation_usd is not None
        else "-",
    )
    st.caption(
        "Cost is estimated at published per-token list prices (OpenRouter's catalog); Groq's "
        "free tier actually costs $0. Turns on models without a published price are not counted."
    )
    if answered:
        frame = pd.DataFrame(
            {
                "time": [r.created_at for r in answered],
                "latency (s)": [r.latency_ms / 1000 for r in answered],
                "prompt tokens": [r.prompt_tokens for r in answered],
                "completion tokens": [r.completion_tokens for r in answered],
            }
        ).sort_values("time")
        left, right = st.columns(2)
        left.caption("Latency per answer")
        left.line_chart(frame, x="time", y="latency (s)", color="#00e5ff")
        right.caption("Tokens per answer")
        right.bar_chart(frame, x="time", y=["prompt tokens", "completion tokens"])

    st.markdown("### ◇ Evaluation")
    st.caption(
        f"Runs {len(DEFAULT_CASES)} fixed questions through the full agent in fresh "
        "conversations, then an LLM judge scores each answer 1-5 against the expected answer."
    )
    if st.button("Run evaluation"):

        def make() -> Any:
            return build_agent(
                svc.client, svc.settings, user_tools(svc.db, user.id, svc.embed, svc.guard)
            )

        with st.spinner("Evaluating…"):
            results = run_eval(make, svc.client)
        for row in to_rows(results, svc.settings.model):
            svc.db.record_eval(user.id, row)
        avg = sum(r.score for r in results) / len(results)
        st.success(f"Average score {avg:.2f} / 5")
    history = svc.db.eval_results(user.id)
    if history:
        frame = pd.DataFrame([vars(r) for r in history])
        runs = (
            frame.groupby("run_id")
            .agg(
                when=("created_at", "max"),
                score=("score", "mean"),
                latency_ms=("latency_ms", "mean"),
            )
            .sort_values("when", ascending=False)
        )
        st.caption("Runs (average score)")
        st.dataframe(runs, use_container_width=True)
        latest = frame[frame["run_id"] == runs.index[0]]
        st.caption("Latest run")
        st.dataframe(
            latest[["question", "expected", "answer", "score", "reasoning", "latency_ms"]],
            use_container_width=True,
            hide_index=True,
        )


def sidebar(user: User) -> None:
    svc = require_services()
    with st.sidebar:
        hud.core(70)
        st.markdown(f"**{user.username}**")
        catalog = svc.models()
        choices = {c.key: c for c in catalog.choices()}
        keys = list(choices)
        picked = st.session_state.get("model_key", catalog.default.key)
        st.session_state.model_key = st.selectbox(
            "Model",
            keys,
            index=keys.index(picked) if picked in keys else 0,
            format_func=lambda key: choices[key].label,
            help="Groq models are free and fast. OpenRouter adds many more; free ones are "
            "rate-limited, and paid ones appear only when the site owner enables them.",
        )
        st.session_state.voice_on = st.toggle(
            "Speak replies", value=st.session_state.get("voice_on", True)
        )
        st.session_state.voice = st.selectbox(
            "Voice", VOICES, index=VOICES.index(st.session_state.get("voice", DEFAULT_VOICE))
        )
        if st.button("New conversation", use_container_width=True):
            st.session_state.pop("agent", None)
            st.session_state.pop("conversation_id", None)
            st.session_state.messages = []
            st.rerun()
        if st.button("Sign out", use_container_width=True):
            sign_out("Signed out.")
            st.rerun()
