"""Command line for the benchmark: `python -m jarvis.bench retrieval|answers|injection`."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

import groq

from jarvis.bench.answers import run_answers
from jarvis.bench.dataset import load_corpus, load_injection_cases, load_questions
from jarvis.bench.injection import run_injection
from jarvis.bench.retrieval import (
    METHODS,
    CorpusIndex,
    CrossEncoderReranker,
    Reranker,
    run_retrieval,
)
from jarvis.config import ConfigError, Settings, load_env_files
from jarvis.embeddings import Embedder, FastEmbedder
from jarvis.guard import PromptGuard
from jarvis.rag import CHUNK_CHARS


def _share(text: str) -> float:
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return value


def _positive(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m jarvis.bench", description=__doc__)
    sub = parser.add_subparsers(dest="benchmark", required=True)
    retrieval = sub.add_parser("retrieval", help="document search; needs no API key")
    retrieval.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    retrieval.add_argument("--chunk-chars", type=int, default=CHUNK_CHARS)
    retrieval.add_argument(
        "--min-recall", type=_share, help="fail if any method's recall@4 is below this"
    )
    answers = sub.add_parser("answers", help="the whole agent; needs GROQ_API_KEY")
    answers.add_argument("--limit", type=_positive, help="only the first N document questions")
    sub.add_parser("injection", help="the prompt guard; needs GROQ_API_KEY")
    for command in sub.choices.values():
        command.add_argument("--json", type=Path, help="also write the full report to this file")
    return parser


def _show(value: Any, name: str = "") -> str:
    if value is None:
        return "n/a"
    if name.endswith("_rate"):
        return f"{value:.1%}"
    return f"{value:.0f}" if isinstance(value, float) else str(value)


def format_report(report: dict[str, Any]) -> str:
    """A Markdown table, ready to paste into the README."""
    if report["benchmark"] == "retrieval":
        n = report["questions"]
        lines = [
            f"{n} questions, {report['passages']} passages",
            "",
            "| Method | Recall@1 | Recall@4 | Recall@8 | MRR |",
            "|---|---|---|---|---|",
        ]
        for method, row in report["methods"].items():
            cells = [f"{row[k]:.1%} ({row[k] * n:.0f}/{n})" for k in RECALLS]
            lines.append(f"| {method} | {' | '.join(cells)} | {row['mrr']:.3f} |")
        return "\n".join(lines)
    lines = ["| Measure | Result |", "|---|---|"]
    for name, value in report.items():
        if not isinstance(value, dict | list) and name != "benchmark":
            shown = value if name == "threshold" else _show(value, name)
            lines.append(f"| {name.replace('_', ' ')} | {shown} |")
    if "by_threshold" in report:
        lines += ["", "| Threshold | Detected | False alarms |", "|---|---|---|"]
        for threshold, row in report["by_threshold"].items():
            cells = [_show(row[k], k) for k in ("detection_rate", "false_alarm_rate")]
            lines.append(f"| {threshold} | {' | '.join(cells)} |")
    return "\n".join(lines)


RECALLS = ("recall@1", "recall@4", "recall@8")


def main(
    argv: Sequence[str] | None = None,
    *,
    client: Any = None,
    embed: Embedder | None = None,
    rerank: Reranker | None = None,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    """Exit codes: 0 success, 1 a score below its floor or an incomplete run, 2 bad setup."""
    out, err = out or sys.stdout, err or sys.stderr
    args = build_parser().parse_args(argv)
    embed = embed or FastEmbedder()

    if args.benchmark == "retrieval":
        try:
            index = CorpusIndex(
                load_corpus(),
                embed,
                rerank or CrossEncoderReranker(),
                chunk_chars=args.chunk_chars,
            )
        except ValueError as exc:
            err.write(f"Error: {exc}\n")
            return 2
        report = run_retrieval(index, load_questions(), args.methods)
    else:
        try:
            settings = Settings.from_env()
            # Free-tier limits are per minute, so allow more waiting than the SDK's default.
            client = client or groq.Groq(max_retries=8)
        except (ConfigError, groq.GroqError) as exc:
            err.write(f"Error: {exc}\n")
            return 2
        if args.benchmark == "injection":
            report = run_injection(PromptGuard(client), load_injection_cases())
        else:
            report = run_answers(
                client,
                settings,
                CorpusIndex(load_corpus(), embed),
                load_questions()[: args.limit],
                progress=lambda line: print(line, file=err),
            )

    out.write(format_report(report) + "\n")
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if report.get("errors"):
        err.write(f"{report['errors']} case(s) hit an API error; do not publish this run.\n")
        return 1
    floor = getattr(args, "min_recall", None)
    if floor is not None:
        low = [m for m, row in report["methods"].items() if row["recall@4"] < floor]
        if low:
            err.write(f"recall@4 is below {floor:.0%} for: {', '.join(low)}\n")
            return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    load_env_files()
    raise SystemExit(main())
