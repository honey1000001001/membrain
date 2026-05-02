"""
MemBrain — LLM Abstraction Layer

Provides abstract base classes and factory for LLM and Embedding adapters.
All LLM/Embedding calls go through this layer — fully provider-agnostic.
"""

from .base import EmbeddingAdapter, LLMAdapter
from .factory import create_embedding_adapter, create_llm_adapter

__all__ = [
    "LLMAdapter",
    "EmbeddingAdapter",
    "create_llm_adapter",
    "create_embedding_adapter",
]
