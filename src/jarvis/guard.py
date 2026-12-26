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
# The guard model reads at most 512 tokens, so longer text is scored in windows. They overlap so
# that an attack of up to WINDOW_OVERLAP characters is always seen whole by one of them.
WINDOW_CHARS = 1500
WINDOW_OVERLAP = 300
REMOVED = "[passage removed: it looked like a prompt-injection attempt]"


@dataclass(frozen=True)
class GuardResult:
    score: float
    flagged: bool
    error: str | None = None


def windows(text: str) -> list[str]:
    """Overlapping pieces that together cover all of `text`, leaving out blank ones."""
    step = WINDOW_CHARS - WINDOW_OVERLAP
    starts = range(0, max(len(text) - WINDOW_OVERLAP, 1), step)
    return [w for i in starts if (w := text[i : i + WINDOW_CHARS]).strip()]


class PromptGuard:
    def __init__(
        self, client: Any, model: str = GUARD_MODEL, threshold: float = DEFAULT_THRESHOLD
    ) -> None:
        self.client = client
        self.model = model
        self.threshold = threshold

    def check(self, text: str) -> GuardResult:
        """Score all of `text`: the highest window score, stopping at the first flagged one.
        There is one API call per window, so callers must bound the length of what they pass.
        If the guard itself fails, the result is not flagged and carries the error, so a guard
        outage degrades to "unscreened" instead of blocking every message."""
        score = 0.0
        try:
            for window in windows(text):
                response = self.client.chat.completions.create(
                    model=self.model, messages=[{"role": "user", "content": window}]
                )
                score = max(score, float(response.choices[0].message.content.strip()))
                if score >= self.threshold:
                    break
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
