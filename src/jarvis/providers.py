"""Chat model providers and the model catalog users pick from.

Groq is the default: its free tier is fast and generous, which suits a public demo. OpenRouter
adds hundreds more models behind one OpenAI-compatible API. Both speak the same chat-completions
streaming format, so the agent loop in `assistant.py` works unchanged with either client.

Groq stays responsible for what only it provides here: the prompt-injection guard model,
speech-to-text and text-to-speech.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import groq
import openai

from jarvis.agent_tools import GetJson, http_get_json
from jarvis.config import ConfigError

log = logging.getLogger("jarvis.providers")

PROVIDERS = ("groq", "openrouter")
PROVIDER_NAMES = {"groq": "Groq", "openrouter": "OpenRouter"}
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODELS_URL = f"{OPENROUTER_BASE_URL}/models"
# Groq also serves speech, guard and other non-chat models; keep them out of the chat picker.
GROQ_NON_CHAT = re.compile(r"whisper|orpheus|guard|tts|playai|distil|allam", re.IGNORECASE)

# Every chat error either SDK can raise. Catch this tuple wherever a chat call can fail.
API_ERRORS: tuple[type[Exception], ...] = (groq.GroqError, openai.OpenAIError)


class UnknownModel(ValueError):
    """The requested model is not in the catalog users may choose from."""


@dataclass(frozen=True)
class ModelChoice:
    provider: str
    model: str
    label: str
    free: bool = True
    context_length: int | None = None
    # Published USD price per token; None when unknown, so costs are never guessed.
    prompt_price: float | None = None
    completion_price: float | None = None

    @property
    def key(self) -> str:
        return f"{self.provider}:{self.model}"

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float | None:
        """Estimated USD cost of one call, or None if this model has no published price."""
        if self.prompt_price is None or self.completion_price is None:
            return None
        return prompt_tokens * self.prompt_price + completion_tokens * self.completion_price


def _price(value: object) -> float | None:
    try:
        price = float(str(value))
    except ValueError:
        return None
    return price if price >= 0 else None  # OpenRouter uses -1 for "varies" (routers)


def openrouter_client(api_key: str) -> openai.OpenAI:
    return openai.OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=api_key,
        default_headers={"X-Title": "JARVIS"},
    )


def _is(exc: Exception, name: str) -> bool:
    return any(isinstance(exc, getattr(module, name)) for module in (groq, openai))


def describe_api_error(exc: Exception) -> str:
    """A short, user-safe explanation of a chat API failure from either provider."""
    name = "OpenRouter" if isinstance(exc, openai.OpenAIError) else "Groq"
    key = "OPENROUTER_API_KEY" if name == "OpenRouter" else "GROQ_API_KEY"
    if _is(exc, "AuthenticationError"):
        return f"{name} rejected the API key. Check {key}, then try again."
    if _is(exc, "PermissionDeniedError"):
        return "This API key is not allowed to use this model or feature."
    if _is(exc, "NotFoundError"):
        return "Model not found. Pick another model or check JARVIS_MODEL."
    if _is(exc, "RateLimitError"):
        return f"Rate limited by {name}. Wait a moment and try again, or pick another model."
    if _is(exc, "APIStatusError"):
        status: int = exc.status_code  # type: ignore[attr-defined]
        if status == 402:
            return f"The {name} account has no credits for this model. Pick a free model."
        if status >= 500:
            return f"{name} had a server error ({status}). Try again shortly."
        return f"{name} API error ({status}): {exc.message}"  # type: ignore[attr-defined]
    if _is(exc, "APIConnectionError"):
        return f"Could not reach the {name} API. Check your network connection."
    return f"{name} API error: {exc}"


def groq_chat_models(client: Any) -> list[ModelChoice]:
    ids = sorted(m.id for m in client.models.list().data if not GROQ_NON_CHAT.search(m.id))
    return [ModelChoice("groq", model, f"{model} · Groq") for model in ids]


def openrouter_chat_models(get_json: GetJson = http_get_json) -> list[ModelChoice]:
    """Every OpenRouter model that supports tool calling (the agent needs tools)."""
    choices = []
    for m in get_json(OPENROUTER_MODELS_URL, {})["data"]:
        if "tools" not in (m.get("supported_parameters") or []):
            continue
        pricing = m.get("pricing") or {}
        prompt, completion = _price(pricing.get("prompt")), _price(pricing.get("completion"))
        choices.append(
            ModelChoice(
                "openrouter",
                m["id"],
                f"{m.get('name') or m['id']} · OpenRouter",
                free=prompt == 0 and completion == 0,
                context_length=m.get("context_length"),
                prompt_price=prompt,
                completion_price=completion,
            )
        )
    return choices


class ModelCatalog:
    """The models users may pick, refreshed hourly. The configured default is always offered.

    Paid OpenRouter models are hidden unless `allow_paid` is set: on a public site every user
    would otherwise be able to spend the owner's credits on the most expensive model."""

    def __init__(
        self,
        default: ModelChoice,
        sources: Mapping[str, Callable[[], list[ModelChoice]]],
        *,
        allow_paid: bool = False,
        price_reference: Callable[[], list[ModelChoice]] | None = None,
        ttl: float = 3600,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.default = default
        self.sources = dict(sources)
        self.allow_paid = allow_paid
        # Where unpriced models (Groq publishes no price API) borrow a list price for the same
        # model id, e.g. openai/gpt-oss-120b. Used only for cost estimates.
        self.price_reference = price_reference
        self.ttl, self.clock = ttl, clock
        self._cache: list[ModelChoice] | None = None
        self._loaded_at = 0.0
        self._lock = threading.Lock()

    def choices(self) -> list[ModelChoice]:
        with self._lock:
            if self._cache is None or self.clock() - self._loaded_at > self.ttl:
                self._cache = self._load()
                self._loaded_at = self.clock()
            return list(self._cache)

    def _load(self) -> list[ModelChoice]:
        found: list[ModelChoice] = []
        listed: dict[str, list[ModelChoice]] = {}
        for provider, source in self.sources.items():
            try:
                listed[provider] = source()
            except Exception as exc:  # one provider being down must not hide the others
                log.warning("could not list %s models: %s", provider, exc)
                continue
            found.extend(listed[provider])
        prices = self._prices(listed.get("openrouter"))
        found = [self._priced(c, prices) for c in found]
        default = self._priced(self.default, prices)
        offered = [c for c in found if c.free or self.allow_paid]
        rank = {p: i for i, p in enumerate(PROVIDERS)}
        offered.sort(key=lambda c: (rank.get(c.provider, 99), not c.free, c.label.lower()))
        rest = [c for c in offered if c.key != self.default.key]
        return [default, *rest]

    def _prices(self, listed: list[ModelChoice] | None) -> dict[str, ModelChoice]:
        if listed is None and self.price_reference is not None:
            try:
                listed = self.price_reference()
            except Exception as exc:
                log.warning("could not load reference prices: %s", exc)
        return {c.model: c for c in listed or [] if c.prompt_price is not None}

    @staticmethod
    def _priced(choice: ModelChoice, prices: dict[str, ModelChoice]) -> ModelChoice:
        ref = prices.get(choice.model)
        if choice.prompt_price is not None or ref is None:
            return choice
        return replace(choice, prompt_price=ref.prompt_price, completion_price=ref.completion_price)

    def resolve(self, key: str | None) -> ModelChoice:
        key = key or self.default.key
        for choice in self.choices():
            if choice.key == key:
                return choice
        raise UnknownModel(f"Model {key!r} is not available. Pick one from the list.")


def parse_flag(env: Mapping[str, str], name: str, default: str = "off") -> bool:
    value = env.get(name, default).strip().lower()
    if value not in ("on", "off"):
        raise ConfigError(f"{name} must be 'on' or 'off'; got {value!r}")
    return value == "on"
