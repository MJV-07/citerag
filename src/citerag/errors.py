"""Exception hierarchy so callers can catch library errors in one place."""

from __future__ import annotations


class CiteragError(Exception):
    """Base class for all citerag errors."""


class ConfigError(CiteragError):
    """Invalid or missing configuration (for example a missing API key)."""


class LLMError(CiteragError):
    """The language model provider failed or returned an unusable response."""
