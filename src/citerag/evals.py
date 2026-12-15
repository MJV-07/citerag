"""Evaluation harness with a regression gate.

Retrieval metrics are computed for BM25-only, dense-only and hybrid so the value of
fusion is visible. End-to-end metrics run the full pipeline: abstention accuracy,
answer correctness proxy, citation precision, and citation support rate.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from citerag.bootstrap import build_index
from citerag.index import MODES, HybridIndex
from citerag.llm import LLMClient
from citerag.pipeline import PipelineConfig, RagPipeline


@dataclass(frozen=True)
class GoldenCase:
    id: str
    question: str
    gold_docs: tuple[str, ...]
    answerable: bool
    must_contain: tuple[str, ...]


def load_golden(path: str | Path) -> list[GoldenCase]:
    cases: list[GoldenCase] = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            obj = json.loads(line)
            case = GoldenCase(
                id=obj["id"],
                question=obj["question"],
                gold_docs=tuple(obj.get("gold_docs", [])),
                answerable=bool(obj.get("answerable", True)),
                must_contain=tuple(obj.get("must_contain", [])),
            )
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON ({exc})") from exc
        except KeyError as exc:
            raise ValueError(f"{path}:{line_no}: missing field {exc}") from exc
        if case.answerable and not case.gold_docs:
            raise ValueError(f"{path}:{line_no}: answerable case {case.id!r} needs gold_docs")
        cases.append(case)
    if not cases:
        raise ValueError(f"no cases found in {path}")
    return cases


def _mean(values: Sequence[float]) -> float:
    return float(mean(values)) if values else 0.0


def retrieval_metrics(index: HybridIndex, cases: Sequence[GoldenCase], mode: str, k: int) -> dict[str, float]:
    """Document-level recall@k and MRR over the answerable cases."""
    recalls: list[float] = []
    reciprocal_ranks: list[float] = []
    for case in cases:
        if not case.answerable:
            continue
        docs = [h.chunk.doc_id for h in index.search(case.question, top_k=k, mode=mode)]
        gold = set(case.gold_docs)
        recalls.append(len(gold & set(docs)) / len(gold))
        rank = next((i for i, d in enumerate(docs, start=1) if d in gold), None)
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)
    return {"recall_at_k": _mean(recalls), "mrr": _mean(reciprocal_ranks)}


def end_to_end_metrics(pipeline: RagPipeline, cases: Sequence[GoldenCase]) -> tuple[dict[str, float], list[dict]]:
    per_case: list[dict] = []
    abstain_ok: list[float] = []
    contains: list[float] = []
    cite_precision: list[float] = []
    support: list[float] = []
    latency: list[float] = []

    for case in cases:
        answer = pipeline.ask(case.question)
        latency.append(answer.timings_ms.get("total_ms", 0.0))
        abstain_ok.append(1.0 if answer.abstained == (not case.answerable) else 0.0)
        row: dict = {
            "id": case.id,
            "answerable": case.answerable,
            "abstained": answer.abstained,
            "coverage": round(answer.coverage, 3),
        }
        if case.answerable:
            ok = (not answer.abstained) and all(s.lower() in answer.text.lower() for s in case.must_contain)
            contains.append(1.0 if ok else 0.0)
            row["answer_ok"] = ok
            if not answer.abstained:
                gold = set(case.gold_docs)
                cited_docs = [c.hit.chunk.doc_id for c in answer.citations]
                precision = (sum(d in gold for d in cited_docs) / len(cited_docs)) if cited_docs else 0.0
                cite_precision.append(precision)
                row["citation_precision"] = round(precision, 3)
        if not answer.abstained:
            support.append(answer.verification.support_rate)
            row["support_rate"] = round(answer.verification.support_rate, 3)
        per_case.append(row)

    metrics = {
        "abstain_accuracy": _mean(abstain_ok),
        "answer_contains": _mean(contains),
        "citation_precision": _mean(cite_precision),
        "support_rate": _mean(support),
        "mean_latency_ms": _mean(latency),
    }
    return metrics, per_case


def run_eval(
    corpus_dir: str | Path,
    golden_path: str | Path,
    llm: LLMClient,
    config: PipelineConfig | None = None,
) -> dict:
    config = config or PipelineConfig()
    cases = load_golden(golden_path)
    index = build_index(corpus_dir)
    retrieval = {mode: retrieval_metrics(index, cases, mode, config.top_k) for mode in MODES}
    e2e, per_case = end_to_end_metrics(RagPipeline(index, llm, config), cases)
    return {
        "llm": llm.name,
        "top_k": config.top_k,
        "n_cases": len(cases),
        "n_chunks": len(index),
        "retrieval": retrieval,
        "end_to_end": e2e,
        "per_case": per_case,
    }


def flatten_metrics(report: dict) -> dict[str, float]:
    """Metrics the regression gate can threshold on."""
    flat = {
        "hybrid_recall_at_k": report["retrieval"]["hybrid"]["recall_at_k"],
        "hybrid_mrr": report["retrieval"]["hybrid"]["mrr"],
    }
    flat.update({k: v for k, v in report["end_to_end"].items() if k != "mean_latency_ms"})
    return flat


def check_thresholds(report: dict, thresholds: dict[str, float]) -> list[str]:
    """Return a list of human-readable failures (empty means the gate passes)."""
    metrics = flatten_metrics(report)
    failures: list[str] = []
    for name, minimum in thresholds.items():
        if name not in metrics:
            failures.append(f"{name}: unknown metric")
        elif metrics[name] + 1e-9 < minimum:
            failures.append(f"{name}: {metrics[name]:.3f} < required {minimum:.3f}")
    return failures


def format_report(report: dict) -> str:
    lines = [
        f"citerag eval | llm={report['llm']} cases={report['n_cases']} "
        f"chunks={report['n_chunks']} top_k={report['top_k']}",
        "",
        "Retrieval (answerable questions, document level)",
        f"{'mode':<8} {'recall@k':>9} {'MRR':>7}",
    ]
    for mode in MODES:
        m = report["retrieval"][mode]
        lines.append(f"{mode:<8} {m['recall_at_k']:>9.3f} {m['mrr']:>7.3f}")
    e2e = report["end_to_end"]
    lines += [
        "",
        "End to end (hybrid)",
        f"abstain accuracy    {e2e['abstain_accuracy']:.3f}",
        f"answer contains     {e2e['answer_contains']:.3f}",
        f"citation precision  {e2e['citation_precision']:.3f}",
        f"citation support    {e2e['support_rate']:.3f}",
        f"mean latency (ms)   {e2e['mean_latency_ms']:.2f}",
    ]
    failed = [r["id"] for r in report["per_case"] if r.get("answer_ok") is False or (
        r["abstained"] == r["answerable"])]
    if failed:
        lines += ["", "Cases to inspect: " + ", ".join(failed)]
    return "\n".join(lines)
