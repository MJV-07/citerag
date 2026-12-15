"""End-to-end RAG pipeline: retrieve, decide whether to abstain, generate, verify."""

from __future__ import annotations

import time
from dataclasses import dataclass

from citerag.generate import build_prompt, is_abstention
from citerag.index import HybridIndex
from citerag.llm import ABSTAIN_TEXT, LLMClient
from citerag.types import Answer, Citation, Usage, Verification
from citerag.verify import verify_answer


@dataclass(frozen=True)
class PipelineConfig:
    top_k: int = 3
    mode: str = "hybrid"
    # Lenient pre-filter: minimum IDF-weighted query coverage in the best chunk. Lexical
    # coverage cannot reliably separate answerable from unanswerable questions (see README),
    # so this only catches clearly off-topic queries; the LLM's own abstention does the rest.
    abstain_threshold: float = 0.25
    min_support: float = 0.6  # minimum lexical support for a claim to count as supported
    max_tokens: int = 512
    strict_citations: bool = False  # abstain instead of returning an answer with unsupported claims


class RagPipeline:
    def __init__(
        self,
        index: HybridIndex,
        llm: LLMClient,
        config: PipelineConfig | None = None,
    ) -> None:
        self.index = index
        self.llm = llm
        self.config = config or PipelineConfig()

    def ask(self, question: str) -> Answer:
        query = " ".join(question.split())
        if not query:
            raise ValueError("question must not be empty")
        cfg = self.config
        t0 = time.perf_counter()

        hits = self.index.search(query, top_k=cfg.top_k, mode=cfg.mode)
        coverage = max((self.index.coverage(query, h.chunk) for h in hits), default=0.0)
        t1 = time.perf_counter()

        if not hits or coverage < cfg.abstain_threshold:
            return self._abstain(query, hits, coverage, {"retrieve_ms": _ms(t0, t1)}, Usage())

        system, user = build_prompt(query, hits)
        response = self.llm.complete(system, user, max_tokens=cfg.max_tokens)
        t2 = time.perf_counter()
        timings = {"retrieve_ms": _ms(t0, t1), "generate_ms": _ms(t1, t2)}

        if is_abstention(response.text):
            return self._abstain(query, hits, coverage, timings, response.usage)

        passages = {n: h.chunk.text for n, h in enumerate(hits, start=1)}
        verification = verify_answer(response.text, passages, min_support=cfg.min_support)
        t3 = time.perf_counter()
        timings["verify_ms"] = _ms(t2, t3)
        timings["total_ms"] = _ms(t0, t3)

        if cfg.strict_citations and not verification.all_supported:
            return self._abstain(query, hits, coverage, timings, response.usage)

        cited = sorted({n for claim in verification.claims for n in claim.cited if n in passages})
        return Answer(
            question=query,
            text=response.text,
            abstained=False,
            hits=hits,
            citations=[Citation(n=n, hit=hits[n - 1]) for n in cited],
            verification=verification,
            coverage=coverage,
            timings_ms=timings,
            usage=response.usage,
        )

    @staticmethod
    def _abstain(query, hits, coverage, timings, usage) -> Answer:
        timings = dict(timings)
        timings.setdefault("total_ms", round(sum(timings.values()), 3))
        return Answer(
            question=query,
            text=ABSTAIN_TEXT,
            abstained=True,
            hits=hits,
            citations=[],
            verification=Verification.empty(),
            coverage=coverage,
            timings_ms=timings,
            usage=usage,
        )


def _ms(start: float, end: float) -> float:
    return round((end - start) * 1000.0, 3)
