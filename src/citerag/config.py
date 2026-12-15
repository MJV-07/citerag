"""Settings read from environment variables (and an optional local .env file)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from citerag.errors import ConfigError

DEFAULT_MODEL = "claude-sonnet-5-5"
PROVIDERS = ("fake", "anthropic")


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # python-dotenv is optional at runtime
        return
    load_dotenv()


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "fake"
    anthropic_api_key: str | None = None
    model: str = DEFAULT_MODEL
    corpus_dir: Path = Path("data/corpus")
    top_k: int = 3

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Settings":
        if env is None:
            _load_dotenv()
            env = os.environ

        provider = env.get("CITERAG_LLM_PROVIDER", "fake").strip().lower()
        if provider not in PROVIDERS:
            raise ConfigError(f"CITERAG_LLM_PROVIDER must be one of {PROVIDERS}, got {provider!r}")

        raw_top_k = env.get("CITERAG_TOP_K", "3").strip()
        try:
            top_k = int(raw_top_k)
        except ValueError as exc:
            raise ConfigError(f"CITERAG_TOP_K must be an integer, got {raw_top_k!r}") from exc
        if top_k < 1:
            raise ConfigError("CITERAG_TOP_K must be >= 1")

        return cls(
            llm_provider=provider,
            anthropic_api_key=(env.get("ANTHROPIC_API_KEY") or "").strip() or None,
            model=(env.get("CITERAG_MODEL") or DEFAULT_MODEL).strip(),
            corpus_dir=Path(env.get("CITERAG_CORPUS_DIR", "data/corpus")),
            top_k=top_k,
        )
