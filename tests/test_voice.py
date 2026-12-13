from types import SimpleNamespace
from typing import Any

import groq
import httpx
import pytest

from jarvis.voice import (
    MAX_AUDIO_BYTES,
    STT_MODEL,
    TTS_MODEL,
    VoiceUnavailable,
    speakable,
    synthesize,
    transcribe,
)


class AudioClient:
    def __init__(self, speech: bytes | Exception = b"RIFFwav") -> None:
        self.speech_result = speech
        self.calls: list[dict[str, Any]] = []
        self.audio = SimpleNamespace(
            transcriptions=SimpleNamespace(create=self._transcribe),
            speech=SimpleNamespace(create=self._speak),
        )

    def _transcribe(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(text="  Jarvis, what's the weather?  ")

    def _speak(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self.speech_result, Exception):
            raise self.speech_result
        return SimpleNamespace(read=lambda: self.speech_result)


def test_transcribe() -> None:
    client = AudioClient()
    assert transcribe(client, b"audio-bytes", "clip.wav") == "Jarvis, what's the weather?"
    assert client.calls[0] == {"model": STT_MODEL, "file": ("clip.wav", b"audio-bytes")}
    assert transcribe(client, b"") == ""
    with pytest.raises(ValueError, match="too long"):
        transcribe(client, b"x" * (MAX_AUDIO_BYTES + 1))


def test_speakable_strips_markdown_and_trims_at_a_sentence() -> None:
    assert speakable("**Bold** and `code` and [a link](https://x.y)") == "Bold and code and a link"
    assert speakable("Before ```print(1)``` after") == "Before (code omitted) after"
    long = "First sentence here. " * 10 + "Tail"
    assert speakable(long, limit=60) == "First sentence here. First sentence here."
    assert speakable("x" * 100, limit=20) == "x" * 20 + "..."


def test_synthesize() -> None:
    client = AudioClient()
    assert synthesize(client, "## All systems online.", voice="daniel") == b"RIFFwav"
    assert client.calls[0] == {
        "model": TTS_MODEL,
        "voice": "daniel",
        "input": "All systems online.",
        "response_format": "wav",
    }


def test_synthesize_unavailable() -> None:
    request = httpx.Request("POST", "https://api.groq.com")
    terms = groq.BadRequestError(
        "requires terms acceptance", response=httpx.Response(400, request=request), body=None
    )
    with pytest.raises(VoiceUnavailable, match="terms"):
        synthesize(AudioClient(terms), "Hello")
    with pytest.raises(VoiceUnavailable, match="nothing"):
        synthesize(AudioClient(), "  **  ")
