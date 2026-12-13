"""Prompt-injection screening with Llama Prompt Guard 2 on Groq.

The guard model returns the probability that a text is a prompt-injection or jailbreak attempt.
It is applied to everything untrusted that reaches the agent: the user's own messages, and
document passages and web results before they are handed to the model as tool output.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import groq

GUARD_MODEL = "meta-llama/llama-prompt-guard-2-86m"
DEFAULT_THRESHOLD = 0.5
# The guard model reads at most 512 tokens; longer text is scored in windows (max score wins).
WINDOW_CHARS = 1500
MAX_WINDOWS = 4
REMOVED = "[passage removed: it looked like a prompt-injection attempt]"


@dataclass(frozen=True)
class GuardResult:
    score: float
    flagged: bool
    error: str | None = None


class PromptGuard:
    def __init__(
        self, client: Any, model: str = GUARD_MODEL, threshold: float = DEFAULT_THRESHOLD
    ) -> None:
        self.client = client
        self.model = model
        self.threshold = threshold

    def check(self, text: str) -> GuardResult:
        """Score `text`. If the guard itself fails, the result is not flagged and carries the
        error, so a guard outage degrades to "unscreened" instead of blocking every message."""
        windows = [text[i : i + WINDOW_CHARS] for i in range(0, len(text), WINDOW_CHARS)]
        windows = [w for w in windows if w.strip()][:MAX_WINDOWS]
        score = 0.0
        try:
            for window in windows:
                response = self.client.chat.completions.create(
                    model=self.model, messages=[{"role": "user", "content": window}]
                )
                score = max(score, float(response.choices[0].message.content.strip()))
        except (groq.GroqError, ValueError, AttributeError, IndexError) as exc:
            return GuardResult(0.0, False, f"{type(exc).__name__}: {exc}")
        return GuardResult(score, score >= self.threshold)

    def filter(self, texts: list[str]) -> tuple[list[str], int]:
        """Replace flagged texts with a notice. Returns the texts and how many were removed."""
        kept: list[str] = []
        removed = 0
        for text in texts:
            if self.check(text).flagged:
                kept.append(REMOVED)
                removed += 1
            else:
                kept.append(text)
        return kept, removed
