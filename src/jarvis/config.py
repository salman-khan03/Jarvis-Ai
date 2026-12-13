"""Runtime settings, read from environment variables."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Effort = Literal["low", "medium", "high"]
EFFORT_LEVELS: tuple[Effort, ...] = ("low", "medium", "high")

DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_MAX_TOKENS = 8192


ENV_FILES = (".env.local", ".env")


def load_env_files() -> None:
    """Load `.env.local`, then `.env`, each from the working directory or its nearest parent
    that has one. Real environment variables win over both, and `.env.local` over `.env`
    (load_dotenv never overwrites a variable that is already set)."""
    from dotenv import find_dotenv, load_dotenv

    for name in ENV_FILES:
        path = find_dotenv(name, usecwd=True)
        if path:
            load_dotenv(path)


class ConfigError(ValueError):
    """Raised when an environment variable holds an invalid value."""


@dataclass(frozen=True)
class Settings:
    model: str = DEFAULT_MODEL
    # Reasoning effort for models that support it (gpt-oss). None sends nothing, so the
    # model's own default applies and models without reasoning still work.
    effort: Effort | None = None
    max_tokens: int = DEFAULT_MAX_TOKENS
    home: Path = Path.home() / ".jarvis"

    @property
    def memory_path(self) -> Path:
        return self.home / "memory.json"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env

        effort = env.get("JARVIS_EFFORT", "").strip().lower()
        if effort and effort not in EFFORT_LEVELS:
            raise ConfigError(
                f"JARVIS_EFFORT must be one of {', '.join(EFFORT_LEVELS)}; got {effort!r}"
            )

        raw_max = env.get("JARVIS_MAX_TOKENS", str(DEFAULT_MAX_TOKENS)).strip()
        try:
            max_tokens = int(raw_max)
        except ValueError:
            raise ConfigError(f"JARVIS_MAX_TOKENS must be an integer; got {raw_max!r}") from None
        if max_tokens <= 0:
            raise ConfigError(f"JARVIS_MAX_TOKENS must be positive; got {max_tokens}")

        home = Path(env["JARVIS_HOME"]).expanduser() if env.get("JARVIS_HOME") else cls.home

        return cls(
            model=env.get("JARVIS_MODEL", "").strip() or DEFAULT_MODEL,
            effort=effort or None,  # narrowed to Effort by the check above
            max_tokens=max_tokens,
            home=home,
        )
