"""Plain data containers shared across the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str
    title: str = ""


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    title: str = ""

    @property
    def searchable(self) -> str:
        """Text used for indexing: the title gives each chunk document-level context."""
        return f"{self.title}. {self.text}" if self.title else self.text


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None


@dataclass(frozen=True)
class Citation:
    """A passage the answer cites. `n` is the 1-based number used in the answer text."""

    n: int
    hit: Hit


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass(frozen=True)
class ClaimCheck:
    text: str
    cited: list[int]
    supported: bool
    score: float
    issue: str | None = None


@dataclass(frozen=True)
class Verification:
    claims: list[ClaimCheck]
    support_rate: float
    all_supported: bool

    @classmethod
    def empty(cls) -> "Verification":
        """Vacuous verification used when the system abstains (nothing was claimed)."""
        return cls(claims=[], support_rate=1.0, all_supported=True)


@dataclass
class Answer:
    question: str
    text: str
    abstained: bool
    hits: list[Hit]
    citations: list[Citation]
    verification: Verification
    coverage: float
    timings_ms: dict[str, float] = field(default_factory=dict)
    usage: Usage = field(default_factory=Usage)
