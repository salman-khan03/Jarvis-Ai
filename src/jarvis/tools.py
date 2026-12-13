"""Tools Jarvis can call, and the registry that validates and runs them."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from groq.types.chat import ChatCompletionToolParam
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from jarvis.calculator import CalculationError, evaluate
from jarvis.memory_store import NoteStore


class ToolError(Exception):
    """A failure to report back to the model as an error tool result."""


@dataclass(frozen=True)
class ToolOutcome:
    content: str
    is_error: bool = False


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_model: type[BaseModel]
    handler: Callable[[Any], str]

    def to_param(self) -> ChatCompletionToolParam:
        schema = _strip_titles(self.input_model.model_json_schema())
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }


def _strip_titles(schema: dict[str, Any]) -> dict[str, Any]:
    """Drop pydantic's auto-generated `title` keys; they add tokens and no meaning."""
    cleaned: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "title" and isinstance(value, str):
            continue
        if isinstance(value, dict):
            cleaned[key] = _strip_titles(value)
        elif isinstance(value, list):
            cleaned[key] = [_strip_titles(v) if isinstance(v, dict) else v for v in value]
        else:
            cleaned[key] = value
    return cleaned


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool]) -> None:
        self._tools = {tool.name: tool for tool in tools}

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def params(self) -> list[ChatCompletionToolParam]:
        return [tool.to_param() for tool in self._tools.values()]

    def run(self, name: str, raw_input: object) -> ToolOutcome:
        tool = self._tools.get(name)
        if tool is None:
            return ToolOutcome(f"unknown tool: {name}", is_error=True)
        try:
            args = tool.input_model.model_validate(raw_input)
        except ValidationError as exc:
            errors = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or 'input'}: {e['msg']}" for e in exc.errors()
            )
            return ToolOutcome(f"invalid input for {name}: {errors}", is_error=True)
        try:
            return ToolOutcome(tool.handler(args))
        except ToolError as exc:
            return ToolOutcome(str(exc), is_error=True)


# --- Tool inputs -------------------------------------------------------------------------


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TimeInput(_Input):
    timezone: str | None = Field(
        default=None,
        description="IANA time zone such as 'Europe/London'. Omit for the user's local time.",
    )


class CalculateInput(_Input):
    expression: str = Field(
        description="Arithmetic expression, e.g. '(3 + 4) ** 2 / sqrt(16)'. Supports + - * / "
        "// % ** and abs, round, sqrt, exp, log, log10, log2, sin, cos, tan, floor, ceil, "
        "pi, e, tau."
    )


class RememberInput(_Input):
    text: str = Field(min_length=1, description="The fact or note to remember, in full.")


class RecallInput(_Input):
    query: str = Field(
        default="",
        description="Words the note must contain. Empty returns the most recent notes.",
    )
    limit: int = Field(default=10, ge=1, le=50, description="Maximum number of notes.")


class ForgetInput(_Input):
    note_id: str = Field(min_length=1, description="The id of the note to delete.")


# --- Tool implementations ----------------------------------------------------------------


def default_tools(
    store: NoteStore,
    now: Callable[[ZoneInfo | None], datetime] | None = None,
) -> list[Tool]:
    """The built-in tool set. `now` is injectable so tests can freeze time."""
    clock = now or (lambda tz: datetime.now(tz) if tz else datetime.now().astimezone())

    def get_current_time(args: TimeInput) -> str:
        tz: ZoneInfo | None = None
        if args.timezone:
            try:
                tz = ZoneInfo(args.timezone)
            except (ZoneInfoNotFoundError, ValueError):
                raise ToolError(f"unknown time zone: {args.timezone}") from None
        current = clock(tz)
        return f"{current.isoformat(timespec='seconds')} ({current:%A, %d %B %Y, %H:%M %Z})"

    def calculate(args: CalculateInput) -> str:
        try:
            return str(evaluate(args.expression))
        except CalculationError as exc:
            raise ToolError(str(exc)) from None

    def remember(args: RememberInput) -> str:
        note = store.add(args.text)
        return f"Saved note {note.id}."

    def recall(args: RecallInput) -> str:
        notes = store.search(args.query, limit=args.limit)
        if not notes:
            return "No matching notes."
        return "\n".join(f"[{n.id}] ({n.created_at}) {n.text}" for n in notes)

    def forget(args: ForgetInput) -> str:
        if not store.delete(args.note_id):
            raise ToolError(f"no note with id {args.note_id}")
        return f"Deleted note {args.note_id}."

    return [
        Tool(
            "get_current_time",
            "Get the current date and time, optionally in a specific time zone. Use this "
            "whenever the answer depends on today's date or the current time.",
            TimeInput,
            get_current_time,
        ),
        Tool(
            "calculate",
            "Evaluate an arithmetic expression exactly. Use this instead of doing "
            "non-trivial arithmetic in your head.",
            CalculateInput,
            calculate,
        ),
        Tool(
            "remember",
            "Save a note to the user's long-term memory so it is available in future "
            "conversations. Use it when the user asks you to remember something or shares a "
            "lasting preference or fact about themselves.",
            RememberInput,
            remember,
        ),
        Tool(
            "recall",
            "Search the user's long-term memory notes. Use it when earlier facts or "
            "preferences the user may have shared could help answer.",
            RecallInput,
            recall,
        ),
        Tool(
            "forget",
            "Delete a note from long-term memory by its id (find ids with recall).",
            ForgetInput,
            forget,
        ),
    ]
