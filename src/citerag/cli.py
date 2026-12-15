"""Command line interface: ask a question, run the eval gate, or start the API."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

from citerag.bootstrap import build_llm, build_pipeline
from citerag.config import PROVIDERS, Settings
from citerag.errors import CiteragError
from citerag.evals import check_thresholds, format_report, run_eval
from citerag.index import MODES
from citerag.pipeline import PipelineConfig
from citerag.schemas import to_response


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="citerag", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--corpus", type=Path, help="directory of .md/.txt documents")
        p.add_argument("--llm", choices=PROVIDERS, help="LLM provider (default: env or 'fake')")
        p.add_argument("--top-k", type=int, help="passages to retrieve")

    ask = sub.add_parser("ask", help="answer one question with citations")
    common(ask)
    ask.add_argument("question")
    ask.add_argument("--mode", choices=MODES, default="hybrid")
    ask.add_argument("--json", action="store_true", help="print the full JSON response")

    ev = sub.add_parser("eval", help="run the golden-set evaluation and the regression gate")
    common(ev)
    ev.add_argument("--golden", type=Path, default=Path("evals/golden.jsonl"))
    ev.add_argument("--thresholds", type=Path, default=Path("evals/thresholds.json"))
    ev.add_argument("--report-json", type=Path, help="write the full report to this file")

    serve = sub.add_parser("serve", help="start the FastAPI server")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def _settings(args: argparse.Namespace) -> Settings:
    settings = Settings.from_env()
    overrides: dict[str, object] = {}
    if getattr(args, "corpus", None):
        overrides["corpus_dir"] = args.corpus
    if getattr(args, "llm", None):
        overrides["llm_provider"] = args.llm
    if getattr(args, "top_k", None):
        overrides["top_k"] = args.top_k
    return dataclasses.replace(settings, **overrides)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "serve":
            return _serve(args)
        settings = _settings(args)
        if args.command == "ask":
            pipeline = build_pipeline(settings, PipelineConfig(top_k=settings.top_k, mode=args.mode))
            answer = pipeline.ask(args.question)
            if args.json:
                print(to_response(answer).model_dump_json(indent=2))
            else:
                print(answer.text)
                for c in answer.citations:
                    print(f"  [{c.n}] {c.hit.chunk.doc_id}: {c.hit.chunk.text}")
            return 0
        return _eval(args, settings)
    except (CiteragError, FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _eval(args: argparse.Namespace, settings: Settings) -> int:
    report = run_eval(
        settings.corpus_dir,
        args.golden,
        build_llm(settings),
        PipelineConfig(top_k=settings.top_k),
    )
    print(format_report(report))
    if args.report_json:
        args.report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    thresholds = json.loads(args.thresholds.read_text(encoding="utf-8"))
    failures = check_thresholds(report, thresholds)
    if failures:
        print("\nREGRESSION GATE FAILED", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1
    print("\nRegression gate passed.")
    return 0


def _serve(args: argparse.Namespace) -> int:
    try:
        import uvicorn
        from citerag.api import create_app
    except ImportError as exc:
        print(f"error: the API needs the 'api' extras (pip install '.[api]'): {exc}", file=sys.stderr)
        return 2
    uvicorn.run(create_app(), host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
