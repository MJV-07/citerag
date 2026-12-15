"""Wiring: turn Settings into a ready-to-use pipeline."""

from __future__ import annotations

from pathlib import Path

from citerag.chunking import chunk_document
from citerag.config import Settings
from citerag.errors import ConfigError
from citerag.index import HybridIndex
from citerag.llm import AnthropicClient, FakeLLM, LLMClient
from citerag.loader import load_corpus
from citerag.pipeline import PipelineConfig, RagPipeline


def build_llm(settings: Settings) -> LLMClient:
    if settings.llm_provider == "fake":
        return FakeLLM()
    if settings.llm_provider == "anthropic":
        if not settings.anthropic_api_key:
            raise ConfigError("ANTHROPIC_API_KEY is required when CITERAG_LLM_PROVIDER=anthropic")
        return AnthropicClient(api_key=settings.anthropic_api_key, model=settings.model)
    raise ConfigError(f"unknown LLM provider {settings.llm_provider!r}")


def build_index(corpus_dir: str | Path) -> HybridIndex:
    chunks = [chunk for doc in load_corpus(corpus_dir) for chunk in chunk_document(doc)]
    return HybridIndex(chunks)


def build_pipeline(settings: Settings, config: PipelineConfig | None = None) -> RagPipeline:
    index = build_index(settings.corpus_dir)
    return RagPipeline(index, build_llm(settings), config or PipelineConfig(top_k=settings.top_k))
