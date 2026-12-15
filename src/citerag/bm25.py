"""A small, dependency-free Okapi BM25 implementation."""

from __future__ import annotations

import math
import os
from collections import Counter, defaultdict
from collections.abc import Sequence

from citerag.text import tokenize


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0 or not 0.0 <= b <= 1.0:
            raise ValueError("require k1 >= 0 and 0 <= b <= 1")
        self.k1 = k1
        self.b = b
        self._n_docs = 0
        self._avg_len = 0.0
        self._doc_len: list[int] = []
        self._df: Counter[str] = Counter()
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

    def fit(self, texts: Sequence[str]) -> "BM25Index":
        self._n_docs = len(texts)
        self._doc_len = []
        self._df = Counter()
        self._postings = defaultdict(list)
        for doc_index, text in enumerate(texts):
            counts = Counter(tokenize(text))
            self._doc_len.append(sum(counts.values()))
            for term, freq in counts.items():
                self._df[term] += 1
                self._postings[term].append((doc_index, freq))
        self._avg_len = (sum(self._doc_len) / self._n_docs) if self._n_docs else 0.0
        return self

    def idf(self, term: str) -> float:
        """Inverse document frequency; unseen terms get the highest value."""
        df = self._df.get(term, 0)
        return math.log(1.0 + (self._n_docs - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        """Return up to `top_k` (doc_index, score) pairs with score > 0, best first."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self.idf(term)
            for doc_index, freq in postings:
                norm = 1.0 - self.b + self.b * (self._doc_len[doc_index] / (self._avg_len or 1.0))
                scores[doc_index] += idf * (freq * (self.k1 + 1.0)) / (freq + self.k1 * norm)
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return [(i, s) for i, s in ranked if s > 0][:top_k]

    def coverage(self, query_tokens: Sequence[str], doc_tokens: Sequence[str]) -> float:
        """IDF-weighted fraction of query terms present in a document, in [0, 1].

        Terms that never occur in the corpus carry the largest weight, so a question
        about something the corpus does not mention scores low even if it shares
        common words with the documents.
        """
        query_terms = set(query_tokens)
        if not query_terms:
            return 0.0
        present = set(doc_tokens)
        total = sum(self.idf(t) for t in query_terms)
        found = sum(self.idf(t) for t in query_terms if _term_present(t, present))
        return found / total if total > 0 else 0.0


def _term_present(term: str, present: set[str]) -> bool:
    """Exact match, or a close word variant ('respond' ~ 'response').

    Variants must share a prefix of at least 5 characters covering at least 70% of
    the shorter word. This handles inflection without pulling in a stemming library.
    """
    if term in present:
        return True
    if len(term) < 5:
        return False
    for other in present:
        if len(other) < 5:
            continue
        shared = len(os.path.commonprefix([term, other]))
        if shared >= 5 and shared >= 0.7 * min(len(term), len(other)):
            return True
    return False
