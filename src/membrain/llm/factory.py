"""
MemBrain — LLM/Embedding Factory

Factory functions to create adapters based on configuration.
"""

from __future__ import annotations

from ..config import EmbeddingConfig, LLMConfig
from .base import EmbeddingAdapter, LLMAdapter
from .embedding import LocalEmbeddingAdapter


def create_llm_adapter(config: LLMConfig) -> LLMAdapter:
    """Create an LLM adapter based on the provider config."""
    provider = config.provider.lower()

    if provider == "ollama":
        from .ollama import OllamaAdapter
        return OllamaAdapter(config.ollama)

    elif provider in ("openai_compatible", "openai"):
        from .openai_compat import OpenAICompatibleAdapter
        return OpenAICompatibleAdapter(config.openai_compatible)

    elif provider == "llamacpp":
        # Placeholder — full implementation in Phase 2
        raise NotImplementedError(
            "llama.cpp adapter not yet implemented. Use 'ollama' or 'openai_compatible'."
        )

    else:
        raise ValueError(f"Unknown LLM provider: {provider}")


def create_embedding_adapter(config: EmbeddingConfig) -> EmbeddingAdapter:
    """Create an Embedding adapter based on the config."""
    provider = config.text.provider.lower()

    if provider == "local":
        return LocalEmbeddingAdapter(
            text_model=config.text.model,
            text_device=config.text.device,
            text_dimension=config.text.dimension,
        )

    elif provider == "api":
        # Placeholder for remote embedding API
        raise NotImplementedError("Remote embedding API adapter not yet implemented.")

    else:
        raise ValueError(f"Unknown embedding provider: {provider}")
