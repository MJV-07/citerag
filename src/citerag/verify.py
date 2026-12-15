"""Citation verification.

For every sentence in an answer we check that it (a) carries a citation, (b) cites a
passage that was actually supplied, and (c) is lexically supported by the cited
passage. This is a cheap, deterministic guard against fabricated or mismatched
citations. It is not a semantic entailment check; see the README for limits.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from citerag.text import split_answer_sentences, tokenize
from citerag.types import ClaimCheck, Verification

_CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def extract_citations(sentence: str) -> list[int]:
    """Citation numbers in order of appearance, without duplicates."""
    seen: list[int] = []
    for match in _CITE_RE.finditer(sentence):
        for part in match.group(1).split(","):
            number = int(part)
            if number not in seen:
                seen.append(number)
    return seen


def strip_citations(sentence: str) -> str:
    """Remove citation markers and tidy the spacing they leave behind."""
    cleaned = " ".join(_CITE_RE.sub("", sentence).split())
    return re.sub(r"\s+([.!?,;:])", r"\1", cleaned)


def verify_answer(
    answer: str,
    passages: Mapping[int, str],
    min_support: float = 0.6,
) -> Verification:
    """Check each claim in `answer` against the numbered `passages`."""
    if not 0.0 <= min_support <= 1.0:
        raise ValueError("min_support must be between 0 and 1")

    passage_tokens = {n: set(tokenize(text)) for n, text in passages.items()}
    claims: list[ClaimCheck] = []

    for sentence in split_answer_sentences(answer):
        text = strip_citations(sentence)
        claim_tokens = set(tokenize(text))
        if not claim_tokens:
            continue  # nothing substantive to verify (e.g. a bare marker)

        cited = extract_citations(sentence)
        if not cited:
            claims.append(ClaimCheck(text, [], False, 0.0, "uncited"))
            continue

        valid = [n for n in cited if n in passage_tokens]
        invalid = [n for n in cited if n not in passage_tokens]
        if not valid:
            claims.append(ClaimCheck(text, cited, False, 0.0, "invalid_citation"))
            continue

        score = max(len(claim_tokens & passage_tokens[n]) / len(claim_tokens) for n in valid)
        if invalid:
            claims.append(ClaimCheck(text, cited, False, score, "invalid_citation"))
        elif score < min_support:
            claims.append(ClaimCheck(text, cited, False, score, "unsupported"))
        else:
            claims.append(ClaimCheck(text, cited, True, score, None))

    if not claims:
        return Verification(claims=[], support_rate=0.0, all_supported=False)
    supported = sum(1 for c in claims if c.supported)
    return Verification(
        claims=claims,
        support_rate=supported / len(claims),
        all_supported=supported == len(claims),
    )
