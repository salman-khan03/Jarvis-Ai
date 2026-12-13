"""Voice: speech-to-text with Whisper and text-to-speech with Orpheus, both on Groq."""

from __future__ import annotations

import re
from typing import Any

import groq

STT_MODEL = "whisper-large-v3-turbo"
TTS_MODEL = "canopylabs/orpheus-v1-english"
DEFAULT_VOICE = "troy"
MAX_AUDIO_BYTES = 20 * 1024 * 1024
MAX_SPEECH_CHARS = 600


class VoiceUnavailable(RuntimeError):
    """Server-side speech is not available; the app falls back to the browser's voice."""


def transcribe(client: Any, audio: bytes, filename: str = "speech.wav") -> str:
    if not audio:
        return ""
    if len(audio) > MAX_AUDIO_BYTES:
        raise ValueError("recording is too long")
    result = client.audio.transcriptions.create(model=STT_MODEL, file=(filename, audio))
    return str(result.text).strip()


def speakable(text: str, limit: int = MAX_SPEECH_CHARS) -> str:
    """Plain sentences for speech: no Markdown symbols, links reduced to their text, and cut
    at a sentence boundary near `limit` characters."""
    text = re.sub(r"```.*?```", " (code omitted) ", text, flags=re.DOTALL)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[*_`#>|~]+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    cut = max(text.rfind(". ", 0, limit), text.rfind("? ", 0, limit), text.rfind("! ", 0, limit))
    return text[: cut + 1] if cut > limit // 3 else text[:limit].rstrip() + "..."


def synthesize(client: Any, text: str, voice: str = DEFAULT_VOICE) -> bytes:
    """WAV audio of `text`. Raises VoiceUnavailable when the account cannot use the model
    (for example, Orpheus needs its terms accepted in the Groq console first)."""
    spoken = speakable(text)
    if not spoken:
        raise VoiceUnavailable("nothing to say")
    try:
        response = client.audio.speech.create(
            model=TTS_MODEL, voice=voice, input=spoken, response_format="wav"
        )
    except groq.APIStatusError as exc:
        raise VoiceUnavailable(str(exc.message)) from None
    return bytes(response.read())
