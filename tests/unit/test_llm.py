"""
MemBrain — Unit Tests for LLM Abstraction Layer
"""

import pytest
from abc import ABC

from membrain.llm.base import LLMAdapter, EmbeddingAdapter
from membrain.llm.factory import create_llm_adapter, create_embedding_adapter
from membrain.config import LLMConfig, EmbeddingConfig


class TestLLMAdapterABC:
    def test_is_abstract(self):
        """LLMAdapter should not be instantiable."""
        assert hasattr(LLMAdapter, "generate")
        assert hasattr(LLMAdapter, "generate_structured")
        assert hasattr(LLMAdapter, "health_check")

    def test_cannot_instantiate(self):
        with pytest.raises(TypeError):
            LLMAdapter()


class TestEmbeddingAdapterABC:
    def test_is_abstract(self):
        assert hasattr(EmbeddingAdapter, "encode_text")
        assert hasattr(EmbeddingAdapter, "encode_image")
        assert hasattr(EmbeddingAdapter, "encode_audio")
        assert hasattr(EmbeddingAdapter, "dimension")

    def test_cannot_instantiate(self):
        with pytest.raises(TypeError):
            EmbeddingAdapter()


class TestFactory:
    def test_create_ollama_adapter(self):
        config = LLMConfig(provider="ollama")
        adapter = create_llm_adapter(config)
        assert adapter is not None
        assert isinstance(adapter, LLMAdapter)

    def test_create_openai_adapter(self):
        config = LLMConfig(provider="openai_compatible")
        adapter = create_llm_adapter(config)
        assert adapter is not None
        assert isinstance(adapter, LLMAdapter)

    def test_create_unknown_llm_raises(self):
        config = LLMConfig(provider="unknown_provider")
        with pytest.raises(ValueError, match="Unknown LLM provider"):
            create_llm_adapter(config)

    def test_create_local_embedding_adapter(self):
        config = EmbeddingConfig()
        adapter = create_embedding_adapter(config)
        assert adapter is not None
        assert isinstance(adapter, EmbeddingAdapter)

    def test_embedding_adapter_dimensions(self):
        config = EmbeddingConfig()
        adapter = create_embedding_adapter(config)
        dims = adapter.dimension()
        assert dims["text"] == 1024
        assert dims["image"] == 768
        assert dims["audio"] == 512


class TestLocalEmbeddingAdapter:
    @pytest.fixture
    def adapter(self):
        from membrain.llm.embedding import LocalEmbeddingAdapter
        return LocalEmbeddingAdapter()

    async def test_encode_text_mock(self, adapter):
        """Mock embedding should return vectors of correct dimension."""
        results = await adapter.encode_text(["hello world", "test"])
        assert len(results) == 2
        assert len(results[0]) == 1024
        assert len(results[1]) == 1024

    async def test_encode_text_deterministic(self, adapter):
        """Same text should produce same embedding."""
        r1 = await adapter.encode_text(["hello"])
        r2 = await adapter.encode_text(["hello"])
        assert r1 == r2

    async def test_encode_image_mock(self, adapter):
        results = await adapter.encode_image(["test.jpg"])
        assert len(results) == 1
        assert len(results[0]) == 768

    async def test_encode_audio_mock(self, adapter):
        results = await adapter.encode_audio(["test.wav"])
        assert len(results) == 1
        assert len(results[0]) == 512
