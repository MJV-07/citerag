"""Tokenization and sentence splitting shared by retrieval, generation and verification."""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_ANSWER_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_LEADING_CITES_RE = re.compile(r"^((?:\[\d+(?:\s*,\s*\d+)*\]\s*)+)(.*)$", re.DOTALL)

STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have
    how i if in into is it its of on or our so such than that the their them then
    there these they this to was we were what when where which who whom why will
    with would you your""".split()
)


def stem(token: str) -> str:
    """Very light plural stemmer: enough to match 'plans' with 'plan' without a dependency."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Lowercase, drop stopwords, then stem. Stopwords are removed before stemming."""
    return [stem(t) for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def split_sentences(text: str) -> list[str]:
    """Split source text into sentences (a new sentence must start with a capital or digit)."""
    collapsed = " ".join(text.split())
    if not collapsed:
        return []
    return [s for s in _SENTENCE_RE.split(collapsed) if s]


def split_answer_sentences(text: str) -> list[str]:
    """Split a model answer into sentences, keeping trailing citation markers attached.

    Models write both "Refunds take 5 days [1]." and "Refunds take 5 days. [1]".
    A fragment that starts with a citation marker is merged into the previous sentence.
    """
    collapsed = " ".join(text.split())
    if not collapsed:
        return []
    out: list[str] = []
    for fragment in _ANSWER_SPLIT_RE.split(collapsed):
        match = _LEADING_CITES_RE.match(fragment)
        if match and out:
            out[-1] = f"{out[-1]} {match.group(1).strip()}"
            rest = match.group(2).strip()
            if rest:
                out.append(rest)
        else:
            out.append(fragment)
    return out
