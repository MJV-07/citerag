"""LLM clients.

* `FakeLLM`: deterministic and extractive. It lets tests and evals run offline and
  exercises retrieval, citation parsing and verification. It does NOT measure real
  generation quality.
* `AnthropicClient`: calls the Anthropic Messages API over HTTPS using only the
  standard library, with retries on rate limits and server errors.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from citerag.errors import LLMError
from citerag.text import split_sentences, tokenize
from citerag.types import Usage


@dataclass
class LLMResponse:
    text: str
    usage: Usage = field(default_factory=Usage)


class LLMClient(Protocol):
    name: str

    def complete(self, system: str, user: str, max_tokens: int = 512) -> LLMResponse: ...


_PASSAGE_RE = re.compile(r"^\[(\d+)\] \(doc: [^)]*\) (.+)$", re.MULTILINE)
_QUESTION_RE = re.compile(r"^Question: (.+)$", re.MULTILINE)
ABSTAIN_TEXT = "I don't know based on the provided documents."


class FakeLLM:
    """Answers by quoting the passage sentences that overlap most with the question."""

    name = "fake"

    def __init__(self, max_sentences: int = 2) -> None:
        self.max_sentences = max_sentences

    def complete(self, system: str, user: str, max_tokens: int = 512) -> LLMResponse:
        question = _QUESTION_RE.search(user)
        q_tokens = set(tokenize(question.group(1))) if question else set()

        candidates: list[tuple[int, int, int, str]] = []  # (-overlap, passage, order, sentence)
        order = 0
        for match in _PASSAGE_RE.finditer(user):
            passage_no = int(match.group(1))
            for sentence in split_sentences(match.group(2)):
                overlap = len(q_tokens & set(tokenize(sentence)))
                if overlap:
                    candidates.append((-overlap, passage_no, order, sentence))
                order += 1

        usage = Usage(
            input_tokens=len(system.split()) + len(user.split()),
            output_tokens=0,
        )
        if not candidates:
            return LLMResponse(ABSTAIN_TEXT, usage)

        chosen: list[tuple[int, int, int, str]] = []
        seen: set[str] = set()
        for candidate in sorted(candidates):
            if candidate[3] in seen:  # overlapping chunks repeat sentences; quote each once
                continue
            seen.add(candidate[3])
            chosen.append(candidate)
            if len(chosen) == self.max_sentences:
                break
        chosen.sort(key=lambda c: (c[1], c[2]))
        parts = [f"{sentence.rstrip('.!? ')} [{passage_no}]." for _, passage_no, _, sentence in chosen]
        text = " ".join(parts)
        usage.output_tokens = len(text.split())
        return LLMResponse(text, usage)


Transport = Callable[[str, dict[str, str], bytes, float], tuple[int, bytes]]


def _urllib_transport(url: str, headers: dict[str, str], body: bytes, timeout: float) -> tuple[int, bytes]:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise LLMError(f"network error calling LLM provider: {exc}") from exc


class AnthropicClient:
    name = "anthropic"
    _RETRYABLE = {408, 409, 429, 500, 502, 503, 504, 529}

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = "https://api.anthropic.com",
        timeout: float = 30.0,
        max_retries: int = 3,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key:
            raise LLMError("an Anthropic API key is required")
        self._api_key = api_key
        self.model = model
        self._url = base_url.rstrip("/") + "/v1/messages"
        self._timeout = timeout
        self._max_retries = max_retries
        self._transport = transport or _urllib_transport
        self._sleep = sleep

    def complete(self, system: str, user: str, max_tokens: int = 512) -> LLMResponse:
        payload = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": 0,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }

        status, raw = 0, b""
        for attempt in range(self._max_retries + 1):
            status, raw = self._transport(self._url, headers, body, self._timeout)
            if status == 200:
                return self._parse(raw)
            if status in self._RETRYABLE and attempt < self._max_retries:
                self._sleep(min(2.0**attempt, 8.0))
                continue
            break
        raise LLMError(f"provider returned HTTP {status}: {raw[:200].decode('utf-8', 'replace')}")

    @staticmethod
    def _parse(raw: bytes) -> LLMResponse:
        try:
            data = json.loads(raw)
            text = "".join(
                block.get("text", "") for block in data["content"] if block.get("type") == "text"
            )
            usage = data.get("usage", {})
            return LLMResponse(
                text=text.strip(),
                usage=Usage(
                    input_tokens=int(usage.get("input_tokens", 0)),
                    output_tokens=int(usage.get("output_tokens", 0)),
                ),
            )
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise LLMError(f"could not parse provider response: {exc}") from exc
