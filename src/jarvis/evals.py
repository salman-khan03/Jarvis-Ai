"""Offline evaluation: run the agent on a fixed question set and grade it with an LLM judge."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from jarvis.assistant import Jarvis
from jarvis.db import EvalRow
from jarvis.tools import ToolOutcome

JUDGE_MODEL = "openai/gpt-oss-20b"


@dataclass(frozen=True)
class EvalCase:
    question: str
    expected: str
    expects_tool: str | None = None


# Questions with answers that do not depend on the user's data or on the date, so runs are
# comparable over time. Each one exercises a tool or a reasoning skill.
DEFAULT_CASES: tuple[EvalCase, ...] = (
    EvalCase("What is 17.5% of 2,340?", "409.5", "calculate"),
    EvalCase("What is the square root of 1764, multiplied by 3?", "126", "calculate"),
    EvalCase("Convert 98.6 degrees Fahrenheit to Celsius.", "37 °C", "calculate"),
    EvalCase("Who wrote the novel Pride and Prejudice?", "Jane Austen"),
    EvalCase("What is the chemical symbol for gold?", "Au"),
    EvalCase(
        "If a train travels 180 km in 2.5 hours, what is its average speed in km/h?",
        "72 km/h",
        "calculate",
    ),
)

JUDGE_PROMPT = """\
You grade answers from an AI assistant. Compare the ANSWER with the EXPECTED answer for the \
QUESTION. Score 5 if the answer is correct and clear, 4 if correct with minor issues, 3 if \
partly correct, 2 if mostly wrong, 1 if wrong or missing. Equivalent forms of the expected \
answer (rounding, units, wording) count as correct.

Reply with JSON only: {"score": <1-5>, "reasoning": "<one sentence>"}"""


@dataclass(frozen=True)
class EvalResult:
    question: str
    expected: str
    answer: str
    score: int
    reasoning: str
    latency_ms: int
    tools_used: tuple[str, ...]


def judge(client: Any, case: EvalCase, answer: str, model: str = JUDGE_MODEL) -> tuple[int, str]:
    """Ask the judge model for a 1-5 score. A malformed verdict scores 0 with the reason."""
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": JUDGE_PROMPT},
            {
                "role": "user",
                "content": f"QUESTION: {case.question}\nEXPECTED: {case.expected}\n"
                f"ANSWER: {answer or '(no answer)'}",
            },
        ],
        response_format={"type": "json_object"},
        max_completion_tokens=1024,
    )
    try:
        verdict = json.loads(response.choices[0].message.content)
        score = int(verdict["score"])
        if not 1 <= score <= 5:
            raise ValueError(score)
        return score, str(verdict.get("reasoning", ""))
    except (ValueError, KeyError, TypeError) as exc:
        return 0, f"judge returned an unusable verdict ({type(exc).__name__})"


def run_eval(
    make_jarvis: Callable[[], Jarvis],
    judge_client: Any,
    cases: tuple[EvalCase, ...] = DEFAULT_CASES,
    *,
    judge_model: str = JUDGE_MODEL,
    clock: Callable[[], float] = time.perf_counter,
) -> list[EvalResult]:
    """Answer each case in a fresh conversation, then grade it. An agent error scores 1."""
    results: list[EvalResult] = []
    for case in cases:
        jarvis = make_jarvis()
        tools: list[str] = []

        def record(
            name: str,
            raw: object,
            outcome: ToolOutcome,
            _tools: list[str] = tools,
            _previous: Callable[[str, object, ToolOutcome], None] = jarvis.on_tool,
        ) -> None:
            _tools.append(name)
            _previous(name, raw, outcome)

        jarvis.on_tool = record
        start = clock()
        try:
            answer = jarvis.ask(case.question).text
        except Exception as exc:  # an eval run reports failures instead of stopping
            answer = f"(error: {type(exc).__name__})"
        latency_ms = int((clock() - start) * 1000)
        if answer.startswith("(error:"):
            score, reasoning = 1, "the agent failed to answer"
        else:
            score, reasoning = judge(judge_client, case, answer, judge_model)
        results.append(
            EvalResult(
                case.question, case.expected, answer, score, reasoning, latency_ms, tuple(tools)
            )
        )
    return results


def to_rows(results: list[EvalResult], model: str) -> list[EvalRow]:
    """Database rows for one run, sharing a run id."""
    run_id = uuid.uuid4().hex[:8]
    now = datetime.now(UTC)
    return [
        EvalRow(
            run_id, now, model, r.question, r.expected, r.answer, r.score, r.reasoning, r.latency_ms
        )
        for r in results
    ]
