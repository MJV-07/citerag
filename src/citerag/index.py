"""Hybrid retrieval: BM25 + dense vectors fused with reciprocal rank fusion (RRF)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from citerag.bm25 import BM25Index
from citerag.embeddings import Embedder, HashingEmbedder
from citerag.text import tokenize
from citerag.types import Chunk, Hit

MODES = ("hybrid", "bm25", "dense")


def rrf_fuse(rankings: Sequence[Sequence[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: score(d) = sum over rankings of 1 / (k + rank(d)).

    Each ranking is a list of item ids, best first. Returns (id, score) best first;
    ties are broken by id so results are deterministic.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class HybridIndex:
    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedder: Embedder | None = None,
        rrf_k: int = 60,
        min_dense_score: float = 0.1,
    ) -> None:
        if not chunks:
            raise ValueError("cannot build an index with no chunks")
        self.chunks: list[Chunk] = list(chunks)
        self.rrf_k = rrf_k
        self.min_dense_score = min_dense_score
        self.embedder: Embedder = embedder or HashingEmbedder()
        texts = [c.searchable for c in self.chunks]
        self._bm25 = BM25Index().fit(texts)
        self._matrix = self.embedder.embed(texts)

    def __len__(self) -> int:
        return len(self.chunks)

    def _bm25_ranked(self, query: str, pool: int) -> list[tuple[int, float]]:
        return self._bm25.search(query, top_k=pool)

    def _dense_ranked(self, query: str, pool: int) -> list[tuple[int, float]]:
        q = self.embedder.embed([query])[0]
        if not np.any(q):
            return []
        sims = self._matrix @ q
        order = np.argsort(-sims, kind="stable")[:pool]
        return [(int(i), float(sims[i])) for i in order if sims[i] >= self.min_dense_score]

    def search(self, query: str, top_k: int = 5, mode: str = "hybrid", pool: int = 20) -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        bm25 = self._bm25_ranked(query, pool) if mode in ("hybrid", "bm25") else []
        dense = self._dense_ranked(query, pool) if mode in ("hybrid", "dense") else []
        bm25_rank = {idx: r for r, (idx, _) in enumerate(bm25, start=1)}
        dense_rank = {idx: r for r, (idx, _) in enumerate(dense, start=1)}

        if mode == "bm25":
            fused = bm25
        elif mode == "dense":
            fused = dense
        else:
            fused = rrf_fuse([[i for i, _ in bm25], [i for i, _ in dense]], k=self.rrf_k)

        return [
            Hit(
                chunk=self.chunks[idx],
                score=score,
                bm25_rank=bm25_rank.get(idx),
                dense_rank=dense_rank.get(idx),
            )
            for idx, score in fused[:top_k]
        ]

    def coverage(self, query: str, chunk: Chunk) -> float:
        """How much of the question's (IDF-weighted) vocabulary a chunk contains."""
        return self._bm25.coverage(tokenize(query), tokenize(chunk.searchable))
