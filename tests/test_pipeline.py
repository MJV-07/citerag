import pytest

from citerag.config import Settings
from citerag.errors import ConfigError, LLMError
from citerag.index import HybridIndex
from citerag.llm import ABSTAIN_TEXT, FakeLLM, LLMResponse
from citerag.pipeline import PipelineConfig, RagPipeline
from citerag.schemas import to_response


class SpyLLM:
    name = "spy"

    def __init__(self, text: str):
        self.text = text
        self.calls = 0

    def complete(self, system, user, max_tokens=512):
        self.calls += 1
        return LLMResponse(self.text)


class BrokenLLM:
    name = "broken"

    def complete(self, system, user, max_tokens=512):
        raise LLMError("boom")


def test_answers_with_verified_citations(index: HybridIndex):
    answer = RagPipeline(index, FakeLLM()).ask("How many requests per minute does the Pro plan allow?")
    assert not answer.abstained
    assert "600" in answer.text
    assert answer.verification.all_supported
    assert answer.citations and answer.citations[0].hit.chunk.doc_id == "rate-limits"
    assert {"retrieve_ms", "generate_ms", "verify_ms", "total_ms"} <= set(answer.timings_ms)


def test_abstains_without_calling_llm_when_nothing_matches(index: HybridIndex):
    llm = SpyLLM("should not be used")
    answer = RagPipeline(index, llm).ask("zebra giraffe xylophone quasar")
    assert answer.abstained and answer.text == ABSTAIN_TEXT
    assert llm.calls == 0
    assert answer.citations == []


def test_respects_llm_abstention(index: HybridIndex):
    llm = SpyLLM(ABSTAIN_TEXT)
    answer = RagPipeline(index, llm).ask("How many requests per minute does the Pro plan allow?")
    assert llm.calls == 1 and answer.abstained and answer.verification.all_supported


def test_flags_fabricated_citations(index: HybridIndex):
    llm = SpyLLM("The Pro plan allows 600 requests per minute [7].")
    answer = RagPipeline(index, llm).ask("How many requests per minute does the Pro plan allow?")
    assert not answer.abstained
    assert not answer.verification.all_supported
    assert answer.verification.claims[0].issue == "invalid_citation"


def test_strict_mode_turns_unsupported_answers_into_abstentions(index: HybridIndex):
    llm = SpyLLM("The office has a rooftop garden [1].")
    cfg = PipelineConfig(strict_citations=True)
    answer = RagPipeline(index, llm, cfg).ask("How many requests per minute does the Pro plan allow?")
    assert answer.abstained and answer.text == ABSTAIN_TEXT


def test_empty_question_rejected(index: HybridIndex):
    with pytest.raises(ValueError):
        RagPipeline(index, FakeLLM()).ask("   ")


def test_llm_errors_propagate(index: HybridIndex):
    with pytest.raises(LLMError):
        RagPipeline(index, BrokenLLM()).ask("How many requests per minute does the Pro plan allow?")


def test_response_schema_round_trip(index: HybridIndex):
    answer = RagPipeline(index, FakeLLM()).ask("Which encryption is used for data at rest?")
    payload = to_response(answer).model_dump()
    assert payload["abstained"] is False
    assert payload["citations"][0]["doc_id"] == "security"
    assert payload["verification"]["all_supported"] is True
    assert set(payload["usage"]) == {"input_tokens", "output_tokens"}


def test_settings_from_env_validation():
    assert Settings.from_env({}).llm_provider == "fake"
    with pytest.raises(ConfigError):
        Settings.from_env({"CITERAG_LLM_PROVIDER": "bogus"})
    with pytest.raises(ConfigError):
        Settings.from_env({"CITERAG_TOP_K": "zero"})
    with pytest.raises(ConfigError):
        Settings.from_env({"CITERAG_TOP_K": "0"})
    env = {"CITERAG_LLM_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": " sk-x ", "CITERAG_TOP_K": "5"}
    s = Settings.from_env(env)
    assert s.anthropic_api_key == "sk-x" and s.top_k == 5


def test_anthropic_provider_requires_key():
    from citerag.bootstrap import build_llm

    with pytest.raises(ConfigError):
        build_llm(Settings(llm_provider="anthropic"))
