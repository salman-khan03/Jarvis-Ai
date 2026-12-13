"""JARVIS website (Streamlit). Run with:  uv run streamlit run app/streamlit_app.py

Entry point only: page setup, sign-in gate, sidebar and navigation. Page content is in
app/views.py; the agent and everything behind it is the shared `jarvis` package.
"""

from __future__ import annotations

from pathlib import Path

import hud
import streamlit as st
import views

st.set_page_config(
    page_title="JARVIS", page_icon="🔷", layout="wide", initial_sidebar_state="collapsed"
)
hud.inject_css()
views.require_services()

user = views.current_user()
if user is None:
    views.auth_page()
    st.stop()

views.sidebar(user)
# Absolute paths, so the root streamlit_app.py can run this file too.
SCREENS = Path(__file__).resolve().parent / "screens"
st.navigation(
    [
        st.Page(SCREENS / "chat.py", title="Chat", icon=":material/forum:", default=True),
        st.Page(SCREENS / "knowledge.py", title="Knowledge", icon=":material/library_books:"),
        st.Page(SCREENS / "memory.py", title="Memory", icon=":material/psychology:"),
        st.Page(SCREENS / "insights.py", title="Insights", icon=":material/monitoring:"),
    ],
    position="top",
).run()
