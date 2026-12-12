"""Runtime settings, read from environment variables."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

Effort = Literal["low", "medium", "high", "xhigh", "max"]
EFFORT_LEVELS: tuple[Effort, ...] = ("low", "medium", "high", "xhigh", "max")

DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_EFFORT: Effort = "medium"
DEFAULT_MAX_TOKENS = 64_000
DEFAULT_PINECONE_INDEX = "jarvis-docs"
DEFAULT_PINECONE_NAMESPACE = "default"
_INDEX_NAME = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,43}[a-z0-9])?")
_SERVER_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
MCP_SERVERS_VAR = "JARVIS_MCP_SERVERS"


class ConfigError(ValueError):
    """Raised when an environment variable holds an invalid value."""


@dataclass(frozen=True)
class McpServer:
    """A remote MCP server Claude connects to through the API's MCP connector."""

    name: str
    url: str
    # A bearer token for the server. A secret, so never shown.
    authorization_token: str | None = field(default=None, repr=False)
    # Only these tools of the server are offered to Claude; None offers all of them.
    allowed_tools: tuple[str, ...] | None = None

    def to_param(self) -> dict[str, Any]:
        """The server's entry in the Messages API `mcp_servers` list."""
        param: dict[str, Any] = {"type": "url", "name": self.name, "url": self.url}
        if self.authorization_token:
            param["authorization_token"] = self.authorization_token
        if self.allowed_tools is not None:
            param["tool_configuration"] = {"allowed_tools": list(self.allowed_tools)}
        return param


def parse_mcp_servers(raw: str) -> tuple[McpServer, ...]:
    """Parse JARVIS_MCP_SERVERS: a JSON list of {"name", "url", "authorization_token"?,
    "allowed_tools"?} objects. Error messages never echo a token."""
    if not raw.strip():
        return ()
    try:
        items = json.loads(raw)
    except ValueError:
        raise ConfigError(f"{MCP_SERVERS_VAR} must be a JSON list of servers") from None
    if not isinstance(items, list):
        raise ConfigError(f"{MCP_SERVERS_VAR} must be a JSON list of servers")
    servers: list[McpServer] = []
    for position, item in enumerate(items, 1):
        where = f"{MCP_SERVERS_VAR} entry {position}"
        if not isinstance(item, dict):
            raise ConfigError(f"{where} must be an object")
        unknown = set(item) - {"name", "url", "authorization_token", "allowed_tools"}
        if unknown:
            raise ConfigError(f"{where} has unknown keys: {', '.join(sorted(unknown))}")
        name, url = item.get("name"), item.get("url")
        if not isinstance(name, str) or not _SERVER_NAME.fullmatch(name):
            raise ConfigError(f"{where} needs a name of 1-64 letters, digits, '_' or '-'")
        if any(s.name == name for s in servers):
            raise ConfigError(f"{where}: the name {name!r} is used twice")
        if not isinstance(url, str) or not url.startswith("https://"):
            # Anthropic's servers make the connection, so the URL must be public HTTPS.
            raise ConfigError(f"{where} ({name}) needs an https:// url")
        token = item.get("authorization_token")
        if token is not None and not isinstance(token, str):
            raise ConfigError(f"{where} ({name}): authorization_token must be a string")
        allowed = item.get("allowed_tools")
        if allowed is not None and not (
            isinstance(allowed, list) and all(isinstance(t, str) and t for t in allowed)
        ):
            raise ConfigError(f"{where} ({name}): allowed_tools must be a list of tool names")
        servers.append(
            McpServer(
                name=name,
                url=url,
                authorization_token=token or None,
                allowed_tools=tuple(allowed) if allowed is not None else None,
            )
        )
    return tuple(servers)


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
    # Remote MCP servers whose tools Claude may call. Their tokens are secrets.
    mcp_servers: tuple[McpServer, ...] = field(default=(), repr=False)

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
            mcp_servers=parse_mcp_servers(env.get(MCP_SERVERS_VAR, "")),
        )
