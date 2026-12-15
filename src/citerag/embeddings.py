"""Embedding interface plus a deterministic, dependency-free default.

`HashingEmbedder` hashes word and character n-gram features into a fixed-size
vector. It captures morphology and typos, not meaning. It exists so the whole
system runs offline and reproducibly; swap in a real embedding model by
implementing the `Embedder` protocol.
"""

from __future__ import annotations

import math
import zlib
from collections import Counter
from collections.abc import Iterator, Sequence
from typing import Protocol

import numpy as np

from citerag.text import tokenize


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return an (n_texts, dim) float32 array of L2-normalised vectors."""
        ...


class HashingEmbedder:
    def __init__(
        self,
        dim: int = 512,
        ngram_sizes: tuple[int, ...] = (3, 4, 5),
        char_weight: float = 0.5,
    ) -> None:
        if dim < 8:
            raise ValueError("dim must be >= 8")
        self.dim = dim
        self.ngram_sizes = ngram_sizes
        self.char_weight = char_weight

    def _features(self, text: str) -> Iterator[tuple[str, float]]:
        for token in tokenize(text):
            yield token, 1.0
            padded = f"<{token}>"
            for n in self.ngram_sizes:
                for i in range(len(padded) - n + 1):
                    yield padded[i : i + n], self.char_weight

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            counts: Counter[tuple[str, float]] = Counter(self._features(text))
            for (feature, weight), count in counts.items():
                raw = feature.encode("utf-8")
                index = zlib.crc32(raw) % self.dim
                sign = 1.0 if zlib.adler32(raw) & 1 else -1.0
                out[row, index] += sign * weight * (1.0 + math.log(count))
            norm = float(np.linalg.norm(out[row]))
            if norm > 0.0:
                out[row] /= norm
        return out
