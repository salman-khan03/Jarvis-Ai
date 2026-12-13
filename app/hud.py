"""The holographic HUD look: CSS, the animated core, status bar and activity panel.

Security rule for this file: only static markup written here is rendered with
`unsafe_allow_html`. Any dynamic value placed inside HTML goes through `html.escape` first,
and model or user text is never rendered as raw HTML anywhere in the app.
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass, field
from datetime import datetime

import streamlit as st
import streamlit.components.v1 as components

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Rajdhani:wght@400;500;600;700&display=swap');

:root {
  --hud-cyan: #00e5ff;
  --hud-cyan-soft: rgba(0, 229, 255, 0.18);
  --hud-amber: #ffb347;
  --hud-red: #ff4d6d;
  --hud-green: #3dffa8;
  --hud-bg: #030812;
  --hud-panel: rgba(8, 24, 40, 0.72);
  --hud-text: #d6f6ff;
}

html, body, [data-testid="stAppViewContainer"] {
  background:
    radial-gradient(ellipse at 50% -10%, rgba(0, 140, 200, 0.28), transparent 60%),
    repeating-linear-gradient(0deg, rgba(0, 229, 255, 0.035) 0 1px, transparent 1px 42px),
    repeating-linear-gradient(90deg, rgba(0, 229, 255, 0.035) 0 1px, transparent 1px 42px),
    var(--hud-bg) !important;
  color: var(--hud-text);
  font-family: 'Rajdhani', sans-serif;
  font-size: 17px;
}
[data-testid="stAppViewContainer"]::after {
  /* faint scanlines */
  content: ""; position: fixed; inset: 0; pointer-events: none; z-index: 0;
  background: repeating-linear-gradient(180deg, rgba(255,255,255,0.025) 0 1px, transparent 1px 3px);
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, rgba(3, 14, 28, 0.97), rgba(2, 8, 18, 0.97));
  border-right: 1px solid var(--hud-cyan-soft);
}
h1, h2, h3, h4, .hud-title {
  font-family: 'Orbitron', sans-serif !important;
  letter-spacing: 0.12em;
  color: var(--hud-cyan) !important;
  text-shadow: 0 0 12px rgba(0, 229, 255, 0.55);
}
p, li, label, span, div { font-family: 'Rajdhani', sans-serif; }
code, pre { font-family: 'Consolas', 'Menlo', monospace !important; }

/* Chat messages as glass panels */
[data-testid="stChatMessage"] {
  background: var(--hud-panel);
  border: 1px solid var(--hud-cyan-soft);
  border-left: 3px solid var(--hud-cyan);
  border-radius: 4px 14px 14px 4px;
  box-shadow: 0 0 18px rgba(0, 229, 255, 0.08), inset 0 0 22px rgba(0, 229, 255, 0.04);
  backdrop-filter: blur(6px);
  animation: hud-in 0.35s ease-out;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  border-left-color: var(--hud-amber);
}
@keyframes hud-in { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; } }

[data-testid="stChatInput"] textarea, .stTextInput input, .stTextArea textarea {
  background: rgba(4, 18, 32, 0.9) !important;
  color: var(--hud-text) !important;
  border: 1px solid var(--hud-cyan-soft) !important;
  font-family: 'Rajdhani', sans-serif !important;
  font-size: 1.05rem !important;
}
[data-testid="stChatInput"] { border: 1px solid var(--hud-cyan-soft); border-radius: 12px; }

.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
  background: linear-gradient(180deg, rgba(0, 229, 255, 0.16), rgba(0, 229, 255, 0.05));
  color: var(--hud-cyan);
  border: 1px solid rgba(0, 229, 255, 0.55);
  font-family: 'Orbitron', sans-serif;
  letter-spacing: 0.08em;
  font-size: 0.78rem;
  text-transform: uppercase;
  transition: all 0.15s ease;
}
.stButton > button:hover, .stFormSubmitButton > button:hover {
  background: rgba(0, 229, 255, 0.25);
  box-shadow: 0 0 16px rgba(0, 229, 255, 0.45);
  color: #ffffff;
  border-color: var(--hud-cyan);
}
[data-testid="stMetric"] {
  background: var(--hud-panel);
  border: 1px solid var(--hud-cyan-soft);
  border-radius: 10px;
  padding: 0.7rem 0.9rem;
}
[data-testid="stMetricValue"] { font-family: 'Orbitron', sans-serif; color: var(--hud-cyan); }
[data-testid="stExpander"], [data-testid="stForm"] {
  background: var(--hud-panel);
  border: 1px solid var(--hud-cyan-soft) !important;
  border-radius: 10px;
}

/* The animated core */
.hud-core-wrap { display: flex; justify-content: center; margin: 0.4rem 0 0.2rem; }
.hud-core { position: relative; width: var(--core-size, 120px); height: var(--core-size, 120px); }
.hud-core .ring {
  position: absolute; inset: 0; border-radius: 50%;
  border: 2px solid rgba(0, 229, 255, 0.75);
  box-shadow: 0 0 14px rgba(0, 229, 255, 0.5), inset 0 0 14px rgba(0, 229, 255, 0.35);
}
.hud-core .r1 { border-style: dashed; animation: spin 14s linear infinite; }
.hud-core .r2 { inset: 14%; border-width: 3px; border-color: rgba(0, 229, 255, 0.35);
  border-top-color: var(--hud-cyan); border-bottom-color: var(--hud-cyan);
  animation: spin 5s linear infinite reverse; }
.hud-core .r3 { inset: 28%; border-style: dotted; animation: spin 9s linear infinite; }
.hud-core .center {
  position: absolute; inset: 39%; border-radius: 50%;
  background: radial-gradient(circle, #e8fdff 0%, var(--hud-cyan) 45%, rgba(0, 229, 255, 0) 75%);
  animation: pulse 2.4s ease-in-out infinite;
}
.hud-core .tick {
  position: absolute; left: 50%; top: -6%; width: 2px; height: 12%;
  background: var(--hud-cyan); transform-origin: 50% 466%;
  opacity: 0.6;
}
@keyframes spin { to { transform: rotate(360deg); } }
@keyframes pulse {
  0%, 100% { transform: scale(0.9); opacity: 0.85; filter: drop-shadow(0 0 6px var(--hud-cyan)); }
  50% { transform: scale(1.1); opacity: 1; filter: drop-shadow(0 0 18px var(--hud-cyan)); }
}

.hud-title { text-align: center; font-size: 2.1rem; font-weight: 900; margin: 0.2rem 0 0; }
.hud-sub {
  text-align: center; color: rgba(214, 246, 255, 0.6); letter-spacing: 0.35em;
  font-family: 'Orbitron', sans-serif; font-size: 0.68rem; margin-bottom: 0.6rem;
}

/* Status bar */
.hud-status {
  display: flex; flex-wrap: wrap; gap: 0.45rem; justify-content: center;
  margin: 0.3rem 0 0.8rem;
}
.hud-chip {
  font-family: 'Orbitron', sans-serif; font-size: 0.62rem; letter-spacing: 0.12em;
  padding: 0.28rem 0.6rem; border-radius: 999px; text-transform: uppercase;
  border: 1px solid var(--hud-cyan-soft); color: var(--hud-cyan);
  background: rgba(0, 229, 255, 0.06);
}
.hud-chip.ok::before, .hud-chip.warn::before, .hud-chip.off::before {
  content: ""; display: inline-block; width: 7px; height: 7px; border-radius: 50%;
  margin-right: 0.4rem; vertical-align: middle;
}
.hud-chip.ok::before { background: var(--hud-green); box-shadow: 0 0 8px var(--hud-green); }
.hud-chip.warn { color: var(--hud-amber); border-color: rgba(255, 179, 71, 0.4); }
.hud-chip.warn::before { background: var(--hud-amber); box-shadow: 0 0 8px var(--hud-amber); }
.hud-chip.off { color: rgba(214, 246, 255, 0.45); }
.hud-chip.off::before { background: rgba(214, 246, 255, 0.35); }

/* Agent activity panel */
.hud-panel {
  background: var(--hud-panel); border: 1px solid var(--hud-cyan-soft);
  border-radius: 12px; padding: 0.8rem 0.9rem; position: relative; overflow: hidden;
}
.hud-panel::before {
  content: ""; position: absolute; top: 0; left: -40%; width: 40%; height: 2px;
  background: linear-gradient(90deg, transparent, var(--hud-cyan), transparent);
  animation: sweep 3s linear infinite;
}
@keyframes sweep { to { left: 100%; } }
.hud-panel h4 { font-size: 0.78rem !important; margin: 0 0 0.6rem !important; }
.hud-step {
  display: grid; grid-template-columns: 1.4rem 1fr auto; gap: 0.45rem; align-items: start;
  padding: 0.38rem 0; border-bottom: 1px dashed rgba(0, 229, 255, 0.14); font-size: 0.95rem;
}
.hud-step:last-child { border-bottom: none; }
.hud-step .icon { color: var(--hud-cyan); }
.hud-step.fail .icon, .hud-step.fail .name { color: var(--hud-red); }
.hud-step.alert .icon, .hud-step.alert .name { color: var(--hud-amber); }
.hud-step .name {
  font-family: 'Orbitron', sans-serif; font-size: 0.68rem; letter-spacing: 0.08em;
  color: var(--hud-cyan);
}
.hud-step .detail { color: rgba(214, 246, 255, 0.72); font-size: 0.88rem; word-break: break-word; }
.hud-step .time {
  color: rgba(214, 246, 255, 0.4); font-size: 0.75rem; font-family: 'Consolas', monospace;
}
.hud-empty { color: rgba(214, 246, 255, 0.45); font-size: 0.9rem; }
.hud-alert {
  border: 1px solid rgba(255, 77, 109, 0.6); background: rgba(255, 77, 109, 0.08);
  color: #ffd6de; border-radius: 10px; padding: 0.7rem 0.9rem; margin: 0.4rem 0;
  font-family: 'Rajdhani', sans-serif;
}
.hud-alert b {
  font-family: 'Orbitron', sans-serif; font-size: 0.7rem; letter-spacing: 0.12em;
  color: var(--hud-red);
}

/* Phones: tighter spacing, smaller type, full-width panels */
@media (max-width: 768px) {
  html, body, [data-testid="stAppViewContainer"] { font-size: 16px; }
  .block-container { padding: 3.2rem 0.7rem 6rem !important; }
  .hud-title { font-size: 1.45rem; }
  .hud-sub { letter-spacing: 0.2em; }
  .hud-core { --core-size: 84px; }
  [data-testid="stChatMessage"] { padding: 0.55rem 0.6rem; }
}
footer, #MainMenu { visibility: hidden; }
</style>
"""

TOOL_ICONS = {
    "search_documents": "▤",
    "web_search": "◎",
    "get_weather": "☁",
    "get_current_time": "◷",
    "calculate": "∑",
    "remember": "✚",
    "recall": "⟲",
    "forget": "✕",
    "guard": "⛨",
    "voice": "♪",
}


@dataclass
class Step:
    name: str
    detail: str
    ok: bool = True
    alert: bool = False
    at: str = field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def core(size: int = 120) -> None:
    ticks = "".join(
        f'<div class="tick" style="transform: rotate({deg}deg)"></div>' for deg in range(0, 360, 30)
    )
    st.markdown(
        f'<div class="hud-core-wrap"><div class="hud-core" style="--core-size:{int(size)}px">'
        f'<div class="ring r1"></div><div class="ring r2"></div><div class="ring r3"></div>'
        f'{ticks}<div class="center"></div></div></div>',
        unsafe_allow_html=True,
    )


def title(text: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hud-title">{html.escape(text)}</div>'
        f'<div class="hud-sub">{html.escape(subtitle)}</div>',
        unsafe_allow_html=True,
    )


def status_bar(chips: list[tuple[str, str]]) -> None:
    """chips: (label, state) with state one of ok / warn / off."""
    body = "".join(
        f'<span class="hud-chip {html.escape(state)}">{html.escape(label)}</span>'
        for label, state in chips
    )
    st.markdown(f'<div class="hud-status">{body}</div>', unsafe_allow_html=True)


def activity_html(steps: list[Step], heading: str = "Agent activity") -> str:
    if not steps:
        rows = '<div class="hud-empty">Standing by. Tool calls appear here as I work.</div>'
    else:
        rows = "".join(
            f'<div class="hud-step {"alert" if s.alert else "" if s.ok else "fail"}">'
            f'<span class="icon">{TOOL_ICONS.get(s.name, "◆")}</span>'
            f'<span><div class="name">{html.escape(s.name.replace("_", " "))}</div>'
            f'<div class="detail">{html.escape(s.detail)}</div></span>'
            f'<span class="time">{html.escape(s.at)}</span></div>'
            for s in steps
        )
    return f'<div class="hud-panel"><h4>{html.escape(heading)}</h4>{rows}</div>'


def alert(heading: str, body: str) -> None:
    st.markdown(
        f'<div class="hud-alert"><b>{html.escape(heading)}</b><br>{html.escape(body)}</div>',
        unsafe_allow_html=True,
    )


def browser_speak(text: str) -> None:
    """Speak with the browser's built-in voice (free fallback when server TTS is unavailable).
    The text is JSON-encoded with '<', '>' and '&' escaped, so it cannot break out of the
    script tag."""
    payload = (
        json.dumps(text).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    )
    components.html(
        "<script>(function(){try{const s=window.parent.speechSynthesis||window.speechSynthesis;"
        f"s.cancel();const u=new SpeechSynthesisUtterance({payload});u.rate=1.02;u.pitch=0.9;"
        "const vs=s.getVoices();"
        "const v=vs.find(v=>/en-GB/i.test(v.lang))||vs.find(v=>/en/i.test(v.lang));"
        "if(v)u.voice=v;s.speak(u);}catch(e){}})();</script>",
        height=0,
    )
