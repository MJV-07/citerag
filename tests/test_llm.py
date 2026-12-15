import json

import pytest

from citerag.errors import LLMError
from citerag.generate import build_prompt
from citerag.llm import ABSTAIN_TEXT, AnthropicClient, FakeLLM
from citerag.types import Chunk, Hit


def _hits() -> list[Hit]:
    return [
        Hit(Chunk("a#0", "refunds", "Annual plans can be refunded within 30 days. Fees are not refunded."), 1.0),
        Hit(Chunk("b#0", "limits", "The Pro plan allows 600 requests per minute."), 0.5),
    ]


def test_prompt_numbers_passages_and_includes_question():
    system, user = build_prompt("How many requests per minute?", _hits())
    assert "[1] (doc: refunds)" in user and "[2] (doc: limits)" in user
    assert user.rstrip().endswith("Question: How many requests per minute?")
    assert "untrusted" in system and ABSTAIN_TEXT in system


def test_fake_llm_quotes_best_sentence_with_citation():
    system, user = build_prompt("How many requests per minute on the Pro plan?", _hits())
    out = FakeLLM(max_sentences=1).complete(system, user)
    assert out.text == "The Pro plan allows 600 requests per minute [2]."
    assert out.usage.input_tokens > 0


def test_fake_llm_does_not_repeat_sentences_from_overlapping_chunks():
    dup = "The Pro plan allows 600 requests per minute."
    hits = [Hit(Chunk("a#0", "d", f"Intro text. {dup}"), 1.0), Hit(Chunk("a#1", "d", f"{dup} Other text."), 0.9)]
    system, user = build_prompt("How many requests per minute on the Pro plan?", hits)
    text = FakeLLM(max_sentences=2).complete(system, user).text
    assert text.count("600 requests") == 1


def test_fake_llm_abstains_without_overlap():
    system, user = build_prompt("zebra giraffe", _hits())
    assert FakeLLM().complete(system, user).text == ABSTAIN_TEXT


class FakeTransport:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, url, headers, body, timeout):
        self.calls.append((url, headers, json.loads(body)))
        return self.responses.pop(0)


def _ok(text="Hello [1].", inp=11, out=3):
    body = {"content": [{"type": "text", "text": text}], "usage": {"input_tokens": inp, "output_tokens": out}}
    return 200, json.dumps(body).encode()


def _client(transport, **kw):
    return AnthropicClient("sk-test", "test-model", transport=transport, sleep=lambda s: None, **kw)


def test_anthropic_client_request_shape_and_parsing():
    transport = FakeTransport(_ok())
    resp = _client(transport).complete("sys", "usr", max_tokens=99)
    url, headers, body = transport.calls[0]
    assert url == "https://api.anthropic.com/v1/messages"
    assert headers["x-api-key"] == "sk-test" and headers["anthropic-version"] == "2023-06-01"
    assert body["model"] == "test-model" and body["max_tokens"] == 99 and body["system"] == "sys"
    assert body["messages"] == [{"role": "user", "content": "usr"}]
    assert resp.text == "Hello [1]." and resp.usage.input_tokens == 11 and resp.usage.output_tokens == 3


def test_anthropic_client_retries_rate_limits_then_succeeds():
    transport = FakeTransport((429, b"slow down"), (529, b"overloaded"), _ok())
    assert _client(transport).complete("s", "u").text == "Hello [1]."
    assert len(transport.calls) == 3


def test_anthropic_client_gives_up_after_max_retries():
    transport = FakeTransport(*[(503, b"down")] * 3)
    with pytest.raises(LLMError, match="HTTP 503"):
        _client(transport, max_retries=2).complete("s", "u")
    assert len(transport.calls) == 3


def test_anthropic_client_does_not_retry_client_errors():
    transport = FakeTransport((401, b"bad key"))
    with pytest.raises(LLMError, match="HTTP 401"):
        _client(transport).complete("s", "u")
    assert len(transport.calls) == 1


def test_anthropic_client_rejects_malformed_json():
    with pytest.raises(LLMError, match="parse"):
        _client(FakeTransport((200, b"not json"))).complete("s", "u")
    with pytest.raises(LLMError, match="parse"):
        _client(FakeTransport((200, b'{"unexpected": true}'))).complete("s", "u")


def test_anthropic_client_requires_key():
    with pytest.raises(LLMError):
        AnthropicClient("", "m")
