"""Runtime settings, read from environment variables."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

Effort = Literal["low", "medium", "high", "xhigh", "max"]
EFFORT_LEVELS: tuple[Effort, ...] = ("low", "medium", "high", "xhigh", "max")

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT: Effort = "medium"
DEFAULT_MAX_TOKENS = 64_000


class ConfigError(ValueError):
    """Raised when an environment variable holds an invalid value."""


@dataclass(frozen=True)
class Settings:
    model: str = DEFAULT_MODEL
    effort: Effort = DEFAULT_EFFORT
    max_tokens: int = DEFAULT_MAX_TOKENS
    home: Path = Path.home() / ".jarvis"
    # Postgres URL for notes (e.g. a Neon database). Contains a password, so never shown.
    database_url: str | None = field(default=None, repr=False)

    @property
    def memory_path(self) -> Path:
        return self.home / "memory.json"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env

        effort = env.get("JARVIS_EFFORT", DEFAULT_EFFORT).strip().lower()
        if effort not in EFFORT_LEVELS:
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

        database_url = env.get("JARVIS_DATABASE_URL", "").strip() or None
        if database_url is not None and not database_url.startswith(
            ("postgres://", "postgresql://")
        ):
            # Don't echo the value: it may contain a password.
            raise ConfigError("JARVIS_DATABASE_URL must start with postgresql:// or postgres://")

        return cls(
            model=env.get("JARVIS_MODEL", "").strip() or DEFAULT_MODEL,
            effort=effort,
            max_tokens=max_tokens,
            home=home,
            database_url=database_url,
        )
