"""Runtime settings, read from environment variables."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

Effort = Literal["low", "medium", "high", "xhigh", "max"]
EFFORT_LEVELS: tuple[Effort, ...] = ("low", "medium", "high", "xhigh", "max")

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT: Effort = "medium"
DEFAULT_MAX_TOKENS = 64_000
DEFAULT_PINECONE_INDEX = "jarvis-docs"
DEFAULT_PINECONE_NAMESPACE = "default"
_INDEX_NAME = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,43}[a-z0-9])?")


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
    # Pinecone for document search. The key is a secret, so never shown.
    pinecone_api_key: str | None = field(default=None, repr=False)
    pinecone_index: str = DEFAULT_PINECONE_INDEX
    pinecone_namespace: str = DEFAULT_PINECONE_NAMESPACE

    @property
    def memory_path(self) -> Path:
        return self.home / "memory.json"

    @property
    def documents_path(self) -> Path:
        return self.home / "documents.json"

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

        pinecone_index = env.get("JARVIS_PINECONE_INDEX", "").strip() or DEFAULT_PINECONE_INDEX
        if not _INDEX_NAME.fullmatch(pinecone_index):
            raise ConfigError(
                "JARVIS_PINECONE_INDEX must be 1-45 lowercase letters, digits or hyphens, "
                f"starting and ending with a letter or digit; got {pinecone_index!r}"
            )
        namespace = env.get("JARVIS_PINECONE_NAMESPACE", "").strip() or DEFAULT_PINECONE_NAMESPACE

        return cls(
            model=env.get("JARVIS_MODEL", "").strip() or DEFAULT_MODEL,
            effort=effort,
            max_tokens=max_tokens,
            home=home,
            database_url=database_url,
            pinecone_api_key=env.get("PINECONE_API_KEY", "").strip() or None,
            pinecone_index=pinecone_index,
            pinecone_namespace=namespace,
        )
