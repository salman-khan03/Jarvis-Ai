"""Tools for the web-app agent: document search (RAG), web search and weather.

All three bring outside text into the conversation, so their results pass through the prompt
guard first when one is given: a passage that tries to give the model instructions is
replaced with a notice before the model ever sees it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import httpx
from pydantic import Field

from jarvis.guard import PromptGuard
from jarvis.rag import PassageSearch
from jarvis.tools import Tool, ToolError, _Input

SearchFn = Callable[[str, int], list[dict[str, str]]]
GetJson = Callable[[str, dict[str, Any]], Any]

WEATHER_CODES = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "freezing fog",
    51: "light drizzle",
    53: "drizzle",
    55: "heavy drizzle",
    61: "light rain",
    63: "rain",
    65: "heavy rain",
    71: "light snow",
    73: "snow",
    75: "heavy snow",
    80: "rain showers",
    81: "heavy rain showers",
    82: "violent rain showers",
    95: "thunderstorm",
    96: "thunderstorm with hail",
    99: "severe thunderstorm with hail",
}


class SearchDocumentsInput(_Input):
    query: str = Field(min_length=1, description="What to look for in the user's documents.")
    limit: int = Field(default=4, ge=1, le=8, description="Maximum number of passages.")


class WebSearchInput(_Input):
    query: str = Field(min_length=1, description="The web search query.")
    max_results: int = Field(default=5, ge=1, le=8, description="Maximum number of results.")


class WeatherInput(_Input):
    city: str = Field(min_length=1, description="City name, e.g. 'London' or 'Austin, Texas'.")


def _screen(guard: PromptGuard | None, texts: list[str]) -> list[str]:
    return guard.filter(texts)[0] if guard else texts


def knowledge_tools(kb: PassageSearch, guard: PromptGuard | None = None) -> list[Tool]:
    def search_documents(args: SearchDocumentsInput) -> str:
        hits = kb.search(args.query, args.limit)
        if not hits:
            return "No matching passages in the user's documents."
        passages = _screen(guard, [h.content for h in hits])
        return "\n\n".join(
            f"[{i}] {h.filename}, page {h.page} (relevance {h.similarity:.2f}):\n{text}"
            for i, (h, text) in enumerate(zip(hits, passages, strict=True), 1)
        )

    return [
        Tool(
            "search_documents",
            "Search the documents the user uploaded to their knowledge base. Use it whenever "
            "the question could be answered from their files. Cite passages in the answer as "
            "(filename, page N).",
            SearchDocumentsInput,
            search_documents,
        )
    ]


def ddgs_search(query: str, max_results: int) -> list[dict[str, str]]:
    from ddgs import DDGS

    return list(DDGS().text(query, max_results=max_results))


def http_get_json(url: str, params: dict[str, Any]) -> Any:
    response = httpx.get(url, params=params, timeout=10)
    response.raise_for_status()
    return response.json()


def web_tools(
    guard: PromptGuard | None = None,
    search: SearchFn = ddgs_search,
    get_json: GetJson = http_get_json,
) -> list[Tool]:
    def web_search(args: WebSearchInput) -> str:
        try:
            results = search(args.query, args.max_results)
        except Exception as exc:  # the search backend is third-party; report any failure
            raise ToolError(f"web search failed: {type(exc).__name__}") from None
        if not results:
            return "No web results."
        bodies = _screen(guard, [r.get("body", "") for r in results])
        return "\n\n".join(
            f"[{i}] {r.get('title', '')}\n{r.get('href', '')}\n{body}"
            for i, (r, body) in enumerate(zip(results, bodies, strict=True), 1)
        )

    def get_weather(args: WeatherInput) -> str:
        try:
            places = get_json(
                "https://geocoding-api.open-meteo.com/v1/search",
                {"name": args.city, "count": 1, "language": "en", "format": "json"},
            ).get("results")
            if not places:
                raise ToolError(f"no place called {args.city}")
            place = places[0]
            data = get_json(
                "https://api.open-meteo.com/v1/forecast",
                {
                    "latitude": place["latitude"],
                    "longitude": place["longitude"],
                    "current": "temperature_2m,apparent_temperature,relative_humidity_2m,"
                    "wind_speed_10m,weather_code",
                    "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                    "timezone": "auto",
                    "forecast_days": 1,
                },
            )
            now, today = data["current"], data["daily"]
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            raise ToolError("the weather service did not answer; try again shortly") from None
        name = ", ".join(p for p in (place.get("name"), place.get("country")) if p)
        sky = WEATHER_CODES.get(now["weather_code"], "unknown conditions")
        return (
            f"{name}: {sky}, {now['temperature_2m']}°C (feels like "
            f"{now['apparent_temperature']}°C), humidity {now['relative_humidity_2m']}%, "
            f"wind {now['wind_speed_10m']} km/h. Today: low {today['temperature_2m_min'][0]}°C, "
            f"high {today['temperature_2m_max'][0]}°C, chance of rain "
            f"{today['precipitation_probability_max'][0]}%."
        )

    return [
        Tool(
            "web_search",
            "Search the web for current information: news, recent events, facts that may have "
            "changed. Cite the result URLs you rely on.",
            WebSearchInput,
            web_search,
        ),
        Tool(
            "get_weather",
            "Get the current weather and today's forecast for a city.",
            WeatherInput,
            get_weather,
        ),
    ]
