"""Load a directory of .md / .txt files into Documents."""

from __future__ import annotations

import re
from pathlib import Path

from citerag.types import Document

_SUFFIXES = {".md", ".txt"}
_BULLET_RE = re.compile(r"^\s*[-*]\s+")


def _parse(raw: str, default_title: str) -> tuple[str, str]:
    title = default_title
    body_lines: list[str] = []
    title_found = False
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if not title_found and stripped.startswith("# "):
            title = stripped[2:].strip() or default_title
            title_found = True
            continue
        body_lines.append(_BULLET_RE.sub("", stripped).replace("`", ""))
    return title, " ".join(body_lines)


def load_corpus(directory: str | Path) -> list[Document]:
    path = Path(directory)
    if not path.is_dir():
        raise FileNotFoundError(f"corpus directory not found: {path}")
    docs: list[Document] = []
    for file in sorted(path.iterdir()):
        if not file.is_file() or file.suffix.lower() not in _SUFFIXES:
            continue
        title, body = _parse(file.read_text(encoding="utf-8"), file.stem.replace("-", " "))
        if body.strip():
            docs.append(Document(doc_id=file.stem, title=title, text=body))
    if not docs:
        raise ValueError(f"no .md or .txt documents found in {path}")
    return docs
