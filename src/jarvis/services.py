"""One place that wires the app together, shared by the Streamlit website and the FastAPI
backend for the mobile app. Both front ends call `load_services()`, so a change to the model,
tools, guard, limits or storage applies to the website and the app at the same time."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import urlsplit

from jarvis.accounts import AccountService
from jarvis.assistant import Jarvis
from jarvis.config import ConfigError, Settings
from jarvis.db import Database
from jarvis.embeddings import Embedder, FastEmbedder
from jarvis.guard import PromptGuard
from jarvis.providers import (
    PROVIDERS,
    ModelCatalog,
    ModelChoice,
    groq_chat_models,
    openrouter_chat_models,
    openrouter_client,
    parse_flag,
)
from jarvis.webapp import WebConfig

REQUIRED = ("GROQ_API_KEY", "DATABASE_URL")


def check_database_url(url: str) -> None:
    """Reject a malformed DATABASE_URL with a clear message, before anything connects.

    A pasted placeholder (`ep-...neon.tech`) or a copied `psql '...'` command otherwise fails
    deep inside the driver with an opaque error. The message never echoes the URL: it holds
    the database password.
    """
    try:
        parts = urlsplit(url.strip())
        host = parts.hostname or ""
    except ValueError:
        parts, host = None, ""
    if parts is None or parts.scheme not in ("postgres", "postgresql"):
        raise ConfigError(
            "DATABASE_URL must be a URL starting with postgresql:// "
            "(copy the connection string from the Neon dashboard)."
        )
    if not host or not all(host.split(".")):
        raise ConfigError(
            "DATABASE_URL has an invalid host name. Paste the full connection string from "
            "the Neon dashboard, not a shortened example."
        )


@dataclass(frozen=True)
class Services:
    settings: Settings
    web: WebConfig
    db: Database
    client: Any
    embed: Embedder
    guard: PromptGuard
    accounts: AccountService
    # Optional second chat provider; `client` (Groq) also serves the guard, voice and judge.
    openrouter: Any = None
    catalog: ModelCatalog | None = None

    def models(self) -> ModelCatalog:
        if self.catalog is None:
            model = self.settings.model
            return ModelCatalog(ModelChoice("groq", model, f"{model} · Groq"), {})
        return self.catalog

    def client_for(self, provider: str) -> Any:
        if provider == "openrouter":
            if self.openrouter is None:
                raise ConfigError("OpenRouter models need OPENROUTER_API_KEY to be set.")
            return self.openrouter
        return self.client

    def point_agent(self, agent: Jarvis, choice: ModelChoice) -> None:
        """Switch a live agent to another model. History is in the provider-neutral OpenAI
        chat format, so the conversation carries over."""
        agent.client = self.client_for(choice.provider)
        agent.settings = replace(self.settings, model=choice.model)


def load_services(
    env: Mapping[str, str] | None = None,
    *,
    make_client: Callable[[], Any] | None = None,
    embed: Embedder | None = None,
    migrate: bool = True,
) -> Services:
    """Validate configuration and build every shared service. Raises ConfigError naming any
    missing or invalid setting, before anything connects."""
    env = os.environ if env is None else env
    missing = [name for name in REQUIRED if not env.get(name, "").strip()]
    if missing:
        raise ConfigError(f"missing required setting(s): {', '.join(missing)}")
    check_database_url(env["DATABASE_URL"])
    settings = Settings.from_env(env)
    web = WebConfig.from_env(env)
    if make_client is None:
        import groq

        def make_client() -> Any:
            return groq.Groq(api_key=env["GROQ_API_KEY"])

    client = make_client()

    provider = env.get("JARVIS_PROVIDER", "groq").strip().lower() or "groq"
    if provider not in PROVIDERS:
        raise ConfigError(
            f"JARVIS_PROVIDER must be one of {', '.join(PROVIDERS)}; got {provider!r}"
        )
    router_key = env.get("OPENROUTER_API_KEY", "").strip()
    if provider == "openrouter" and not router_key:
        raise ConfigError("JARVIS_PROVIDER=openrouter needs OPENROUTER_API_KEY to be set.")
    router = openrouter_client(router_key) if router_key else None
    sources: dict[str, Callable[[], list[ModelChoice]]] = {"groq": lambda: groq_chat_models(client)}
    if router is not None:
        sources["openrouter"] = openrouter_chat_models
    name = "OpenRouter" if provider == "openrouter" else "Groq"
    catalog = ModelCatalog(
        ModelChoice(provider, settings.model, f"{settings.model} · {name}"),
        sources,
        allow_paid=parse_flag(env, "JARVIS_ALLOW_PAID_MODELS"),
        # OpenRouter's model list is public, so cost estimates work without its key.
        price_reference=openrouter_chat_models,
    )
    db = Database(env["DATABASE_URL"], schema=env.get("JARVIS_DB_SCHEMA", "jarvis") or "jarvis")
    if migrate:
        db.migrate()
    return Services(
        settings=settings,
        web=web,
        db=db,
        client=client,
        embed=embed or FastEmbedder(),
        guard=PromptGuard(client),
        accounts=AccountService(db),
        openrouter=router,
        catalog=catalog,
    )
