import argparse
import os
import sys
from pathlib import Path

import psycopg
from dotenv import find_dotenv, load_dotenv
from pydantic import ValidationError

from .config import RunConfig
from .evaluation import EvalReport, run_evaluation
from .ingestion import load_txt
from .provider_api import ProviderError
from .retrieval import open_store
from .testset import load_test_set


def _dollars(value: float | None) -> str:
    return "unknown (add the model to `prices`)" if value is None else f"${value:.6f}"


def _format_performance(report: EvalReport) -> list[str]:
    p, index = report.performance, report.index
    built = "reused" if index.reused else f"built in {index.seconds:.2f}s"
    lines = ["", "Speed and cost", f"  {'index':<18}{index.chunks} chunks, {built}"]
    if p is None:
        return lines
    for name, latency in [
        ("retrieval", p.retrieval_seconds),
        ("generation", p.generation_seconds),
        ("total latency", p.total_seconds),
    ]:
        lines.append(f"  {name:<18}{latency.average:.3f}s average, {latency.p95:.3f}s p95")
    tokens = f"{p.input_tokens_per_question:.0f} in, {p.output_tokens_per_question:.0f} out"
    lines += [
        f"  {'tokens/question':<18}{tokens}",
        f"  {'cost/question':<18}{_dollars(p.cost_per_question)}",
        f"  {'index cost':<18}{_dollars(p.index_cost)}",
        f"  {'judge cost':<18}{_dollars(p.judge_cost)} (evaluation only)",
    ]
    return lines


def format_report(report: EvalReport) -> str:
    lines = [f"{report.config.name}  ({len(report.results)} questions)", "", "Quality (0 to 1)"]
    if report.config.uses_mock:
        lines.insert(1, "MOCK RUN: checks the program, says nothing about real quality")
    for name, m in report.summary.items():
        average = "  n/a" if m.average is None else f"{m.average:5.2f}"
        note = f"on {m.scored} questions" + (f", {m.errors} ERRORS" if m.errors else "")
        lines.append(f"  {name:<18}{average}   {note}")
    lines += _format_performance(report)

    problems = []
    for r in report.results:
        if r.error:
            problems.append(f"  {r.case.id} FAILED: {r.error}")
        for m in r.metrics:
            if m.error:
                problems.append(f"  {r.case.id} {m.name} ERROR: {m.error}")
            elif m.score is not None and m.score < 1:
                problems.append(f"  {r.case.id} {m.name} {m.score:.2f}: {m.reason}")
    if problems:
        lines += ["", "To look at:", *problems]
    return "\n".join(lines)


def _run(args: argparse.Namespace) -> int:
    config = RunConfig.model_validate_json(args.config.read_text(encoding="utf-8"))
    test_set = load_test_set(args.test_set)
    documents = [load_txt(p) for p in sorted(args.documents.glob("*.txt"))]
    if not documents:
        raise ValueError(f"no .txt file in {args.documents}")

    store = open_store(os.environ.get("DATABASE_URL"))

    def progress(message: str) -> None:
        print(f"... {message}", file=sys.stderr)

    report = run_evaluation(config, documents, test_set, store, on_progress=progress)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{report.created_at:%Y%m%d-%H%M%S}-{report.index.id[:8]}.json"
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    print(format_report(report))
    print(f"\nFull report: {path}")
    has_errors = report.failed_cases or any(m.errors for m in report.summary.values())
    return 1 if has_errors else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ragscope")
    commands = parser.add_subparsers(required=True)
    run = commands.add_parser("run", help="evaluate one config on a test set")
    run.add_argument("config", type=Path, help="RunConfig as a JSON file")
    run.add_argument("--documents", type=Path, required=True, help="folder with .txt files")
    run.add_argument("--test-set", type=Path, required=True)
    run.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)

    load_dotenv(find_dotenv(usecwd=True))  # looks in this folder, then in its parents
    try:
        return _run(args)
    except (ValidationError, ValueError, OSError, ProviderError, psycopg.Error) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
