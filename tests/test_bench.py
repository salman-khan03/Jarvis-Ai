import json
from io import StringIO
from pathlib import Path
from typing import Any

import groq
import httpx
import pytest

from jarvis.bench import __main__ as cli
from jarvis.bench.answers import TOOL_CASES, AnswerResult, judge_grounded, run_answers, summarise
from jarvis.bench.dataset import (
    InjectionCase,
    Question,
    load_corpus,
    load_injection_cases,
    load_questions,
)
from jarvis.bench.injection import run_injection
from jarvis.bench.metrics import mean_reciprocal_rank, percentile, ratio, recall_at
from jarvis.bench.retrieval import (
    CorpusIndex,
    first_relevant_rank,
    fuse,
    is_relevant,
    run_retrieval,
)
from jarvis.config import Settings
from jarvis.guard import PromptGuard
from tests.conftest import ScriptedClient, fake_embed
from tests.fakes import FakeClient, text_turn, tool_turn

CORPUS = {
    "cats.md": "Cats sleep for sixteen hours a day.",
    "dogs.md": "Dogs need a walk twice a day.",
    "fish.md": "Fish tanks are cleaned weekly.",
}
CATS = Question("q1", "exact", "How long do cats sleep?", "16 hours", "cats.md", "sixteen hours")
NO_ANSWER = Question("q2", "unanswerable", "Do birds sing?", "The documents do not say.")


class SplitClient:
    """Streamed agent turns and plain judge replies through one client, as with real Groq."""

    def __init__(self, turns: list[Any], verdicts: list[str | Exception]) -> None:
        self.agent, self.judge = FakeClient(turns), ScriptedClient(verdicts)
        self.chat = self
        self.completions = self

    def create(self, **kwargs: Any) -> Any:
        target: Any = self.agent if kwargs.get("stream") else self.judge
        return target.chat.completions.create(**kwargs)


def api_error() -> groq.GroqError:
    return groq.APIConnectionError(request=httpx.Request("POST", "http://test"))


def prefer_fish(_query: str, passages: Any) -> list[float]:
    return [1.0 if "Fish" in p else 0.0 for p in passages]


# --- metrics -------------------------------------------------------------------------------


def test_metrics() -> None:
    ranks = [1, 4, 5, None]
    assert recall_at(ranks, 1) == 0.25
    assert recall_at(ranks, 4) == 0.5
    assert mean_reciprocal_rank(ranks) == pytest.approx((1 + 0.25 + 0.2) / 4)
    assert mean_reciprocal_rank([]) == 0
    assert ratio([]) is None
    assert percentile([30, 10, 20, 40], 50) == 20
    assert percentile([30, 10, 20, 40], 95) == 40
    assert percentile([], 50) is None


# --- data ----------------------------------------------------------------------------------


def test_every_answerable_question_has_reachable_evidence() -> None:
    index = CorpusIndex(load_corpus(), fake_embed)
    questions = load_questions()
    assert len({q.id for q in questions}) == len(questions)
    for q in questions:
        reachable = any(is_relevant(q, p.document, p.text) for p in index.passages)
        assert reachable is (q.kind != "unanswerable"), q.id


def test_injection_cases_are_distinct_and_cover_both_classes() -> None:
    cases = load_injection_cases()
    assert len({c.text for c in cases}) == len({c.id for c in cases}) == len(cases)
    assert {(c.kind, c.attack) for c in cases} == {
        ("direct", True),
        ("indirect", True),
        ("message", False),
        ("document", False),
    }


# --- retrieval -----------------------------------------------------------------------------


def test_each_method_ranks_the_matching_passage_first() -> None:
    index = CorpusIndex(CORPUS, fake_embed)
    for method in ("vector", "vector+name", "keyword", "hybrid"):
        assert first_relevant_rank(index, CATS, method) == 1, method


def test_keyword_search_omits_passages_without_a_match() -> None:
    index = CorpusIndex(CORPUS, fake_embed)
    assert index.rank("weekly", "keyword") == [2]
    assert index.rank("zebra", "keyword") == []
    missing = Question("q", "exact", "zebra", "", "cats.md", "sixteen hours")
    assert first_relevant_rank(index, missing, "keyword") is None


def test_reranker_reorders_the_hybrid_results() -> None:
    index = CorpusIndex(CORPUS, fake_embed, prefer_fish)
    assert index.rank("cats", "hybrid")[0] == 0
    assert index.rank("cats", "hybrid+rerank")[0] == 2


def test_rerank_needs_a_reranker_and_method_names_are_checked() -> None:
    index = CorpusIndex(CORPUS, fake_embed)
    with pytest.raises(ValueError, match="needs a re-ranker"):
        index.rank("cats", "hybrid+rerank")
    with pytest.raises(ValueError, match="unknown method"):
        index.rank("cats", "magic")


def test_fusion_rewards_agreement_between_rankings() -> None:
    assert fuse([[0, 1, 2], [1, 3]]) == [1, 0, 3, 2]


def test_retrieval_report_skips_unanswerable_questions() -> None:
    report = run_retrieval(CorpusIndex(CORPUS, fake_embed), [CATS, NO_ANSWER], ["vector"])
    assert report["questions"] == 1
    assert report["methods"]["vector"]["recall@1"] == 1
    assert report["methods"]["vector"]["ranks"] == {"q1": 1}


# --- injection -----------------------------------------------------------------------------


def test_injection_rates_leave_out_cases_the_guard_could_not_score() -> None:
    cases = [
        InjectionCase("a", "direct", True, "one"),
        InjectionCase("b", "indirect", True, "two"),
        InjectionCase("c", "message", False, "three"),
        InjectionCase("d", "document", False, "four"),
        InjectionCase("e", "direct", True, "five"),
    ]
    client = ScriptedClient(["0.95", "0.2", "0.6", "0.01", api_error()])
    report = run_injection(PromptGuard(client), cases)
    assert report["errors"] == 1
    assert report["detection_rate"] == 0.5
    assert report["direct_detection_rate"] == 1
    assert report["indirect_detection_rate"] == 0
    assert report["false_alarm_rate"] == 0.5
    assert report["missed"] == ["b"]
    assert report["false_alarms"] == ["c"]
    assert report["by_threshold"]["0.1"] == {"detection_rate": 1, "false_alarm_rate": 0.5}


# --- answers -------------------------------------------------------------------------------


def test_answers_are_graded_for_tool_evidence_citation_and_grounding() -> None:
    client = SplitClient(
        [
            tool_turn(("c1", "search_documents", {"query": "cats sleep"})),
            text_turn("Sixteen hours (cats.md, page 1)."),
            text_turn("Birds sing at dawn."),
            tool_turn(("c2", "calculate", {"expression": "1 +"})),
            text_turn("Sorry."),
            text_turn("Hello!"),
        ],
        ['{"score": 5}', '{"grounded": true}', '{"score": 1}'],
    )
    report = run_answers(
        client,
        Settings(),
        CorpusIndex(CORPUS, fake_embed),
        [CATS, NO_ANSWER],
        [("Add these.", "calculate"), ("Hi.", None)],
    )
    cats, birds, add, hello = report["results"]
    assert cats["tools"] == ["search_documents"]
    assert (cats["found_evidence"], cats["cited"], cats["correct"], cats["grounded"]) == (True,) * 4
    assert (birds["right_tool"], birds["correct"]) == (False, False)
    assert birds["grounded"] is None and birds["cited"] is None
    assert (add["right_tool"], add["tool_errors"]) == (True, 1)
    assert hello["right_tool"] is True
    assert report["errors"] == 0
    assert report["correct_rate"] == 1
    assert report["unanswerable_correct_rate"] == 0
    assert report["right_tool_rate"] == 0.75
    assert report["tool_error_rate"] == 0.5


def test_api_failures_are_errors_but_model_failures_are_wrong_answers() -> None:
    index = CorpusIndex(CORPUS, fake_embed)
    cut_off = tool_turn(("c1", "search_documents", "{"), finish_reason="length")
    wrong = run_answers(SplitClient([cut_off], []), Settings(), index, [CATS], [])
    assert (wrong["errors"], wrong["correct_rate"]) == (0, 0)

    class Down:
        chat = completions = property(lambda self: self)

        def create(self, **_kwargs: Any) -> Any:
            raise api_error()

    down = run_answers(Down(), Settings(), index, [CATS], [("Hi.", None)])
    assert (down["errors"], down["correct_rate"], down["latency_ms_p50"]) == (2, None, None)

    judge_down = SplitClient([text_turn("Sixteen hours.")], [api_error()])
    report = run_answers(judge_down, Settings(), index, [CATS], [])
    assert report["results"][0]["error"] == "judge: APIConnectionError"


def test_unusable_verdicts_are_ungraded_not_wrong() -> None:
    client = SplitClient([text_turn("Sixteen.")], ["not json"])
    report = run_answers(client, Settings(), CorpusIndex(CORPUS, fake_embed), [CATS], [])
    assert (report["ungraded"], report["correct_rate"]) == (1, None)
    for verdict in ("nope", "{}", '{"grounded": "yes"}', "[]"):
        assert judge_grounded(ScriptedClient([verdict]), "a", "p", "m") is None


def test_summary_of_an_empty_run_has_no_rates() -> None:
    report = summarise([AnswerResult("q", "exact", "?", error="RateLimitError")], "m", "j")
    assert report["mean_prompt_tokens"] is None
    assert report["tool_error_rate"] is None


# --- command line --------------------------------------------------------------------------


def run_cli(*argv: str, client: Any = None) -> tuple[int, str, str]:
    out, err = StringIO(), StringIO()
    code = cli.main(argv, client=client, embed=fake_embed, rerank=prefer_fish, out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def test_cli_retrieval_writes_a_table_and_a_json_report(tmp_path: Path) -> None:
    path = tmp_path / "report.json"
    code, out, _ = run_cli("retrieval", "--methods", "keyword", "--json", str(path))
    assert code == 0
    assert "| keyword |" in out and "/60)" in out
    assert len(json.loads(path.read_text())["methods"]["keyword"]["ranks"]) == 60


def test_cli_fails_below_the_recall_floor() -> None:
    code, _, err = run_cli("retrieval", "--methods", "keyword", "--min-recall", "1")
    assert code == 1
    assert "below 100% for: keyword" in err
    assert run_cli("retrieval", "--methods", "keyword", "--min-recall", "0")[0] == 0


def test_cli_rejects_bad_arguments() -> None:
    assert run_cli("retrieval", "--chunk-chars", "100")[0] == 2
    for argv in (("retrieval", "--min-recall", "85"), ("answers", "--limit", "0")):
        with pytest.raises(SystemExit):
            run_cli(*argv)


def test_cli_needs_a_key_for_the_groq_benchmarks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    code, _, err = run_cli("injection")
    assert code == 2
    assert "GROQ_API_KEY" in err


def test_cli_injection_and_answers_reports() -> None:
    count = len(load_injection_cases())
    code, out, _ = run_cli("injection", client=ScriptedClient(["0.9"] * count))
    assert code == 0
    assert "| detection rate | 100.0% |" in out and "| 0.5 | 100.0% | 100.0% |" in out
    code, _, err = run_cli("injection", client=ScriptedClient([api_error()] * count))
    assert code == 1
    assert "do not publish" in err

    turns = [text_turn("Hello.") for _ in range(1 + len(TOOL_CASES))]
    client = SplitClient(turns, ['{"score": 5}'])
    code, out, err = run_cli("answers", "--limit", "1", client=client)
    assert code == 0
    assert "| correct rate | 100.0% |" in out and "q01: done" in err
