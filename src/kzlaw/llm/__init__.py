from __future__ import annotations

from kzlaw.config import Settings, get_settings
from kzlaw.llm.base import LLMProvider, LLMResponse

__all__ = ["LLMProvider", "LLMResponse", "get_llm"]


def get_llm(provider: str | None = None, settings: Settings | None = None) -> LLMProvider:
    """Build the configured provider. SDKs are imported lazily, so only the one in use
    has to be installed."""
    settings = settings or get_settings()
    provider = provider or settings.llm_provider
    if provider == "gemini":
        from kzlaw.llm.gemini import GeminiProvider

        return GeminiProvider(settings.gemini_model)
    if provider == "anthropic":
        from kzlaw.llm.anthropic import AnthropicProvider

        return AnthropicProvider(settings.anthropic_model)
    raise ValueError(f"Unknown LLM provider: {provider!r}")
