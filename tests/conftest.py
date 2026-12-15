from __future__ import annotations

from pathlib import Path

import pytest

from citerag.bootstrap import build_index
from citerag.index import HybridIndex

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def corpus_dir() -> Path:
    return ROOT / "data" / "corpus"


@pytest.fixture(scope="session")
def golden_path() -> Path:
    return ROOT / "evals" / "golden.jsonl"


@pytest.fixture(scope="session")
def thresholds_path() -> Path:
    return ROOT / "evals" / "thresholds.json"


@pytest.fixture(scope="session")
def index(corpus_dir: Path) -> HybridIndex:
    return build_index(corpus_dir)
