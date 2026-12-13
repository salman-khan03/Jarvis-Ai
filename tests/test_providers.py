from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import groq
import httpx
import httpx2
import openai
import pytest

from jarvis.agent_tools import http_get_json
from jarvis.assistant import Jarvis
from jarvis.config import ConfigError, Settings
from jarvis.providers import (
    OPENROUTER_MODELS_URL,
    ModelCatalog,
    ModelChoice,
    UnknownModel,
    describe_api_error,
    groq_chat_models,
    openrouter_chat_models,
    openrouter_client,
    parse_flag,
)
from jarvis.services import load_services
from jarvis.tools import ToolRegistry
from tests.conftest import fake_embed

DEFAULT = ModelChoice("groq", "openai/gpt-oss-120b", "gpt-oss-120b · Groq")


def _openai_error(cls: type[openai.APIStatusError], status: int) -> openai.APIStatusError:
    # The OpenAI SDK (used for OpenRouter) is built on httpx2, not httpx.
    request = httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    return cls("boom", response=httpx2.Response(status, request=request), body=None)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (_openai_error(openai.AuthenticationError, 401), "OPENROUTER_API_KEY"),
        (_openai_error(openai.APIStatusError, 402), "no credits for this model"),
        (_openai_error(openai.RateLimitError, 429), "Rate limited by OpenRouter"),
        (_openai_error(openai.InternalServerError, 502), "OpenRouter had a server error (502)"),
        (_openai_error(openai.NotFoundError, 404), "Pick another model"),
        (
            openai.APIConnectionError(request=httpx2.Request("GET", "https://x")),
            "reach the OpenRouter API",
        ),
        (openai.OpenAIError("odd"), "OpenRouter API error: odd"),
        (groq.GroqError("odd"), "Groq API error: odd"),
    ],
)
def test_describe_api_error_names_the_provider(error: Exception, expected: str) -> None:
    assert expected in describe_api_error(error)


def test_groq_models_exclude_speech_and_guard_models() -> None:
    listing = SimpleNamespace(
        data=[
            SimpleNamespace(id=i)
            for i in (
                "whisper-large-v3-turbo",
                "openai/gpt-oss-120b",
                "meta-llama/llama-prompt-guard-2-86m",
                "canopylabs/orpheus-v1-english",
                "qwen/qwen3.8-27b",
            )
        ]
    )
    client = SimpleNamespace(models=SimpleNamespace(list=lambda: listing))
    assert [c.model for c in groq_chat_models(client)] == [
        "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
    ]


def test_openrouter_models_keep_tool_capable_ones_and_detect_free() -> None:
    def get_json(url: str, params: dict[str, Any]) -> Any:
        assert url == OPENROUTER_MODELS_URL
        return {
            "data": [
                {
                    "id": "google/gemma:free",
                    "name": "Gemma (free)",
                    "supported_parameters": ["tools", "temperature"],
                    "pricing": {"prompt": "0", "completion": "0"},
                    "context_length": 131072,
                },
                {
                    "id": "anthropic/big",
                    "supported_parameters": ["tools"],
                    "pricing": {"prompt": "0.000015", "completion": "0.000075"},
                },
                {"id": "no/tools", "supported_parameters": ["temperature"], "pricing": {}},
                {"id": "missing/params", "pricing": {}},
            ]
        }

    choices = openrouter_chat_models(get_json)
    assert [(c.key, c.free) for c in choices] == [
        ("openrouter:google/gemma:free", True),
        ("openrouter:anthropic/big", False),
    ]
    assert choices[0].label == "Gemma (free) · OpenRouter"
    assert choices[0].context_length == 131072
    assert choices[1].label == "anthropic/big · OpenRouter"


def _catalog(*, allow_paid: bool = False, **kw: Any) -> tuple[ModelCatalog, list[int]]:
    loads = [0]

    def router() -> list[ModelChoice]:
        loads[0] += 1
        return [
            ModelChoice("openrouter", "z/paid", "Zed · OpenRouter", free=False),
            ModelChoice("openrouter", "a/free:free", "Alpha · OpenRouter"),
        ]

    def groq_models() -> list[ModelChoice]:
        return [DEFAULT, ModelChoice("groq", "qwen/q", "qwen · Groq")]

    sources = {"openrouter": router, "groq": groq_models}
    return ModelCatalog(DEFAULT, sources, allow_paid=allow_paid, **kw), loads


def test_catalog_lists_default_first_then_groq_then_free_openrouter() -> None:
    catalog, _ = _catalog()
    assert [c.key for c in catalog.choices()] == [
        DEFAULT.key,
        "groq:qwen/q",
        "openrouter:a/free:free",
    ]


def test_catalog_hides_paid_models_unless_allowed() -> None:
    catalog, _ = _catalog()
    with pytest.raises(UnknownModel):
        catalog.resolve("openrouter:z/paid")
    paid, _ = _catalog(allow_paid=True)
    assert paid.resolve("openrouter:z/paid").model == "z/paid"
    assert [c.key for c in paid.choices()][-1] == "openrouter:z/paid"  # paid after free


def test_catalog_resolves_default_and_rejects_unknown() -> None:
    catalog, _ = _catalog()
    assert catalog.resolve(None) is DEFAULT
    assert catalog.resolve("") is DEFAULT
    assert catalog.resolve("openrouter:a/free:free").model == "a/free:free"
    with pytest.raises(UnknownModel):
        catalog.resolve("openrouter:not/listed")


def test_catalog_caches_until_ttl() -> None:
    now = [0.0]
    catalog, loads = _catalog(ttl=60, clock=lambda: now[0])
    catalog.choices()
    catalog.choices()
    assert loads == [1]
    now[0] = 61
    catalog.choices()
    assert loads == [2]


def test_catalog_survives_a_provider_outage() -> None:
    def broken() -> list[ModelChoice]:
        raise httpx.ConnectError("down")

    catalog = ModelCatalog(DEFAULT, {"openrouter": broken})
    assert catalog.choices() == [DEFAULT]


def test_parse_flag() -> None:
    assert parse_flag({"X": "on"}, "X") is True
    assert parse_flag({}, "X") is False
    with pytest.raises(ConfigError, match="'on' or 'off'"):
        parse_flag({"X": "yes"}, "X")


def test_openrouter_client_points_at_openrouter() -> None:
    client = openrouter_client("sk-or-test")
    assert str(client.base_url).startswith("https://openrouter.ai/api/v1")


def test_http_get_json_is_the_default_fetcher() -> None:
    # Guards against the catalog silently using a different, untested fetcher.
    assert openrouter_chat_models.__defaults__ == (http_get_json,)


# --- load_services wiring (no network: migrate=False, fake client) --------------------------

BASE_ENV = {"GROQ_API_KEY": "gsk_test", "DATABASE_URL": "postgresql://u:p@localhost/db"}


def _load(**env: str) -> Any:
    return load_services(
        {**BASE_ENV, **env}, make_client=lambda: SimpleNamespace(), embed=fake_embed, migrate=False
    )


def test_services_require_groq_and_database() -> None:
    with pytest.raises(ConfigError, match="GROQ_API_KEY, DATABASE_URL"):
        load_services({}, make_client=SimpleNamespace, migrate=False)


@pytest.mark.parametrize(
    ("url", "problem"),
    [
        ("postgresql://u:secret@ep-lucky-...neon.tech/db", "invalid host name"),
        ("postgresql://u:secret@/db", "invalid host name"),
        ("psql 'postgresql://u:secret@host/db'", "must be a URL"),
        ("mysql://u:secret@host/db", "must be a URL"),
    ],
)
def test_services_reject_a_malformed_database_url(url: str, problem: str) -> None:
    with pytest.raises(ConfigError, match=problem) as caught:
        _load(DATABASE_URL=url)
    assert "secret" not in str(caught.value)  # never echo the password


def test_services_default_to_groq_without_openrouter() -> None:
    svc = _load()
    assert svc.openrouter is None
    assert svc.models().default.key == "groq:openai/gpt-oss-120b"
    with pytest.raises(ConfigError, match="OPENROUTER_API_KEY"):
        svc.client_for("openrouter")


def test_services_add_openrouter_when_key_is_set() -> None:
    svc = _load(OPENROUTER_API_KEY="sk-or-test")
    assert svc.client_for("openrouter") is svc.openrouter
    assert set(svc.models().sources) == {"groq", "openrouter"}
    assert svc.models().allow_paid is False


def test_services_can_default_to_openrouter() -> None:
    svc = _load(
        OPENROUTER_API_KEY="sk-or-test",
        JARVIS_PROVIDER="openrouter",
        JARVIS_MODEL="openrouter/free",
        JARVIS_ALLOW_PAID_MODELS="on",
    )
    assert svc.models().default.key == "openrouter:openrouter/free"
    assert svc.models().allow_paid is True


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"JARVIS_PROVIDER": "mistral"}, "JARVIS_PROVIDER must be one of"),
        ({"JARVIS_PROVIDER": "openrouter"}, "needs OPENROUTER_API_KEY"),
    ],
)
def test_services_reject_bad_provider_config(env: dict[str, str], message: str) -> None:
    with pytest.raises(ConfigError, match=message):
        _load(**env)


def test_point_agent_switches_client_and_model_but_keeps_history() -> None:
    svc = _load(OPENROUTER_API_KEY="sk-or-test")
    agent = Jarvis(svc.client, Settings(), ToolRegistry([]))
    agent.history.append({"role": "user", "content": "hi"})
    svc.point_agent(agent, ModelChoice("openrouter", "a/free:free", "Alpha"))
    assert agent.client is svc.openrouter
    assert agent.settings.model == "a/free:free"
    assert agent.settings.max_tokens == svc.settings.max_tokens
    assert agent.history == [{"role": "user", "content": "hi"}]


def test_services_without_catalog_offer_only_the_configured_model() -> None:
    svc = _load()
    bare = type(svc)(**{**svc.__dict__, "catalog": None})
    assert [c.key for c in bare.models().choices()] == ["groq:openai/gpt-oss-120b"]


# --- prices and cost estimates -------------------------------------------------------------


def test_cost_uses_published_prices_and_unknown_stays_unknown() -> None:
    priced = ModelChoice("openrouter", "x", "X", prompt_price=1e-6, completion_price=4e-6)
    assert priced.cost(1000, 500) == pytest.approx(0.003)
    assert ModelChoice("groq", "y", "Y").cost(1000, 500) is None


def test_openrouter_prices_are_parsed_and_router_prices_are_unknown() -> None:
    def get_json(url: str, params: dict[str, Any]) -> Any:
        return {
            "data": [
                {
                    "id": "a/paid",
                    "supported_parameters": ["tools"],
                    "pricing": {"prompt": "0.000002", "completion": "0.000008"},
                },
                {
                    "id": "openrouter/auto",
                    "supported_parameters": ["tools"],
                    "pricing": {"prompt": "-1", "completion": "-1"},
                },
                {"id": "b/odd", "supported_parameters": ["tools"], "pricing": {"prompt": "n/a"}},
            ]
        }

    paid, router, odd = openrouter_chat_models(get_json)
    assert (paid.prompt_price, paid.completion_price, paid.free) == (2e-6, 8e-6, False)
    assert (router.prompt_price, router.free) == (None, False)
    assert (odd.prompt_price, odd.completion_price) == (None, None)


def test_groq_models_borrow_reference_prices_for_the_same_model() -> None:
    reference = [
        ModelChoice(
            "openrouter", DEFAULT.model, "ref", free=False, prompt_price=1e-7, completion_price=5e-7
        )
    ]
    catalog = ModelCatalog(DEFAULT, {"groq": lambda: [DEFAULT]}, price_reference=lambda: reference)
    default = catalog.resolve(None)
    assert default.key == DEFAULT.key  # still the Groq model, only priced for estimates
    assert default.cost(1_000_000, 0) == pytest.approx(0.1)


def test_openrouter_listing_doubles_as_price_reference() -> None:
    calls = []

    def reference() -> list[ModelChoice]:
        calls.append(1)
        return []

    listed = ModelChoice(
        "openrouter", DEFAULT.model, "ref", prompt_price=1e-7, completion_price=1e-7
    )
    catalog = ModelCatalog(DEFAULT, {"openrouter": lambda: [listed]}, price_reference=reference)
    assert catalog.resolve(None).prompt_price == 1e-7
    assert calls == []  # no second fetch when the OpenRouter listing is already loaded


def test_price_reference_outage_leaves_costs_unknown() -> None:
    def broken() -> list[ModelChoice]:
        raise httpx.ConnectError("down")

    catalog = ModelCatalog(DEFAULT, {}, price_reference=broken)
    assert catalog.resolve(None).cost(10, 10) is None
