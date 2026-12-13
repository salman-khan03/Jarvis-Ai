from collections.abc import Callable, Iterator
from pathlib import Path

from jarvis.assistant import Jarvis
from jarvis.config import Settings
from jarvis.evals import DEFAULT_CASES, JUDGE_MODEL, EvalCase, judge, run_eval, to_rows
from jarvis.memory_store import MemoryStore
from jarvis.tools import ToolRegistry, default_tools
from tests.conftest import ScriptedClient
from tests.fakes import FakeClient, text_turn, tool_turn


def make_factory(tmp_path: Path, client: FakeClient) -> Callable[[], Jarvis]:
    def make() -> Jarvis:
        registry = ToolRegistry(default_tools(MemoryStore(tmp_path / "m.json")))
        return Jarvis(client, Settings(home=tmp_path), registry)

    return make


def ticking_clock() -> Iterator[float]:
    t = 0.0
    while True:
        yield t
        t += 0.25


def test_run_eval_answers_grades_and_records_tools(tmp_path: Path) -> None:
    client = FakeClient(
        [
            tool_turn(("c1", "calculate", {"expression": "2340 * 0.175"})),
            text_turn("It is 409.5."),
            text_turn("Jane Austen."),
        ]
    )
    judge_client = ScriptedClient(
        ['{"score": 5, "reasoning": "Correct."}', '{"score": 4, "reasoning": "Right, terse."}']
    )
    cases = (EvalCase("17.5% of 2340?", "409.5", "calculate"), EvalCase("Author?", "Jane Austen"))
    tick = ticking_clock()

    results = run_eval(
        make_factory(tmp_path, client), judge_client, cases, clock=lambda: next(tick)
    )

    assert [r.score for r in results] == [5, 4]
    assert results[0].tools_used == ("calculate",)
    assert results[1].tools_used == ()
    assert results[0].answer == "It is 409.5."
    assert results[0].latency_ms == 250
    assert judge_client.calls[0]["model"] == JUDGE_MODEL
    assert judge_client.calls[0]["response_format"] == {"type": "json_object"}
    assert "EXPECTED: 409.5" in judge_client.calls[0]["messages"][1]["content"]


def test_agent_errors_score_one_without_calling_the_judge(tmp_path: Path) -> None:
    client = FakeClient([])  # the fake raises when it has no scripted turn
    judge_client = ScriptedClient([])
    (result,) = run_eval(make_factory(tmp_path, client), judge_client, (DEFAULT_CASES[0],))
    assert result.score == 1
    assert result.answer.startswith("(error:")
    assert judge_client.calls == []


def test_unusable_verdicts_score_zero() -> None:
    case = EvalCase("q", "a")
    for verdict in ("not json", '{"score": 9}', '{"reasoning": "no score"}', '{"score": "x"}'):
        score, reason = judge(ScriptedClient([verdict]), case, "answer")
        assert score == 0
        assert "unusable verdict" in reason


def test_to_rows_share_a_run_id(tmp_path: Path) -> None:
    client = FakeClient([text_turn("Au."), text_turn("Au.")])
    judge_client = ScriptedClient(['{"score": 5, "reasoning": "ok"}'] * 2)
    cases = (EvalCase("Gold?", "Au"), EvalCase("Gold symbol?", "Au"))
    rows = to_rows(run_eval(make_factory(tmp_path, client), judge_client, cases), "model-x")
    assert len({r.run_id for r in rows}) == 1
    assert all(r.model == "model-x" and r.score == 5 for r in rows)


def test_default_cases_are_well_formed() -> None:
    assert len(DEFAULT_CASES) >= 5
    assert all(c.question.strip() and c.expected.strip() for c in DEFAULT_CASES)
