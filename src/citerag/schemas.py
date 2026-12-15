"""Pydantic request/response models for the HTTP API (importable without FastAPI)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from citerag.types import Answer


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class CitationOut(BaseModel):
    n: int
    doc_id: str
    chunk_id: str
    title: str
    text: str


class ClaimOut(BaseModel):
    text: str
    cited: list[int]
    supported: bool
    score: float
    issue: str | None = None


class VerificationOut(BaseModel):
    support_rate: float
    all_supported: bool
    claims: list[ClaimOut]


class UsageOut(BaseModel):
    input_tokens: int
    output_tokens: int


class AskResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    citations: list[CitationOut]
    verification: VerificationOut
    coverage: float
    timings_ms: dict[str, float]
    usage: UsageOut


def to_response(answer: Answer) -> AskResponse:
    return AskResponse(
        question=answer.question,
        answer=answer.text,
        abstained=answer.abstained,
        citations=[
            CitationOut(
                n=c.n,
                doc_id=c.hit.chunk.doc_id,
                chunk_id=c.hit.chunk.chunk_id,
                title=c.hit.chunk.title,
                text=c.hit.chunk.text,
            )
            for c in answer.citations
        ],
        verification=VerificationOut(
            support_rate=answer.verification.support_rate,
            all_supported=answer.verification.all_supported,
            claims=[
                ClaimOut(
                    text=c.text,
                    cited=list(c.cited),
                    supported=c.supported,
                    score=round(c.score, 4),
                    issue=c.issue,
                )
                for c in answer.verification.claims
            ],
        ),
        coverage=round(answer.coverage, 4),
        timings_ms=dict(answer.timings_ms),
        usage=UsageOut(
            input_tokens=answer.usage.input_tokens,
            output_tokens=answer.usage.output_tokens,
        ),
    )
