"""
MemBrain — Unit Tests for LLM Adapter Interfaces

Tests for membrain.llm.base:
  - LLMAdapter abstract methods
  - EmbeddingAdapter abstract methods
  - Mock adapter implementations
  - Factory function behavior (with mocks)
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import BaseModel

from membrain.llm.base import EmbeddingAdapter, LLMAdapter


# ============================================================
# Abstract Interface Tests
# ============================================================


@pytest.mark.unit
class TestLLMAdapterAbstract:
    """Verify LLMAdapter cannot be instantiated and defines correct abstract methods."""

    def test_cannot_instantiate_directly(self):
        """LLMAdapter is abstract — direct instantiation should raise TypeError."""
        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            LLMAdapter()  # type: ignore[abstract]

    def test_has_generate_method(self):
        assert hasattr(LLMAdapter, "generate")
        # Should be abstract
        assert getattr(LLMAdapter.generate, "__isabstractmethod__", False) is True

    def test_has_generate_structured_method(self):
        assert hasattr(LLMAdapter, "generate_structured")
        assert getattr(LLMAdapter.generate_structured, "__isabstractmethod__", False) is True

    def test_has_health_check_method(self):
        assert hasattr(LLMAdapter, "health_check")
        assert getattr(LLMAdapter.health_check, "__isabstractmethod__", False) is True

    def test_subclass_must_implement_all_methods(self):
        """A subclass that doesn't implement all abstract methods can't be instantiated."""

        class IncompleteAdapter(LLMAdapter):
            async def generate(self, prompt, **kwargs):
                return "ok"

        with pytest.raises(TypeError):
            IncompleteAdapter()  # type: ignore[abstract]

    def test_subclass_with_all_methods_can_instantiate(self):
        """A subclass implementing all abstract methods should be instantiable."""

        class CompleteAdapter(LLMAdapter):
            async def generate(self, prompt, **kwargs):
                return "generated text"

            async def generate_structured(self, prompt, schema, **kwargs):
                return schema.model_validate({})

            async def health_check(self):
                return True

        adapter = CompleteAdapter()
        assert isinstance(adapter, LLMAdapter)


@pytest.mark.unit
class TestEmbeddingAdapterAbstract:
    """Verify EmbeddingAdapter cannot be instantiated and defines correct abstract methods."""

    def test_cannot_instantiate_directly(self):
        with pytest.raises(TypeError, match="Can't instantiate abstract class"):
            EmbeddingAdapter()  # type: ignore[abstract]

    def test_has_encode_text_method(self):
        assert hasattr(EmbeddingAdapter, "encode_text")
        assert getattr(EmbeddingAdapter.encode_text, "__isabstractmethod__", False) is True

    def test_has_encode_image_method(self):
        assert hasattr(EmbeddingAdapter, "encode_image")
        assert getattr(EmbeddingAdapter.encode_image, "__isabstractmethod__", False) is True

    def test_has_encode_audio_method(self):
        assert hasattr(EmbeddingAdapter, "encode_audio")
        assert getattr(EmbeddingAdapter.encode_audio, "__isabstractmethod__", False) is True

    def test_has_dimension_method(self):
        assert hasattr(EmbeddingAdapter, "dimension")
        assert getattr(EmbeddingAdapter.dimension, "__isabstractmethod__", False) is True

    def test_subclass_must_implement_all_methods(self):
        class IncompleteEmbedding(EmbeddingAdapter):
            async def encode_text(self, texts):
                return [[0.0] * 1024]

        with pytest.raises(TypeError):
            IncompleteEmbedding()  # type: ignore[abstract]

    def test_subclass_with_all_methods_can_instantiate(self):
        class CompleteEmbedding(EmbeddingAdapter):
            async def encode_text(self, texts):
                return [[0.1] * 1024 for _ in texts]

            async def encode_image(self, image_paths):
                return [[0.2] * 768 for _ in image_paths]

            async def encode_audio(self, audio_paths):
                return [[0.3] * 512 for _ in audio_paths]

            def dimension(self):
                return {"text": 1024, "image": 768, "audio": 512}

        adapter = CompleteEmbedding()
        assert isinstance(adapter, EmbeddingAdapter)


# ============================================================
# Mock LLM Adapter Tests
# ============================================================


@pytest.mark.unit
class TestMockLLMAdapter:
    """Test behavior of a mock LLM adapter implementation."""

    @pytest.fixture
    def mock_llm_adapter(self):
        """Create a concrete mock LLMAdapter for testing."""

        class MockLLMAdapter(LLMAdapter):
            def __init__(self):
                self.call_count = 0
                self.last_prompt = None

            async def generate(
                self,
                prompt: str,
                system_prompt: str = "",
                temperature: float = 0.3,
                max_tokens: int = 2048,
                response_format: str | None = None,
            ) -> str:
                self.call_count += 1
                self.last_prompt = prompt
                return f"Mock response to: {prompt[:50]}"

            async def generate_structured(
                self,
                prompt: str,
                schema: type[BaseModel],
                system_prompt: str = "",
                temperature: float = 0.1,
                max_retries: int = 2,
            ) -> BaseModel:
                self.call_count += 1
                self.last_prompt = prompt
                # Return a dummy instance — in real usage this would parse LLM output
                return schema.model_construct()

            async def health_check(self) -> bool:
                return True

        return MockLLMAdapter()

    async def test_mock_generate(self, mock_llm_adapter):
        result = await mock_llm_adapter.generate("Hello, world!")
        assert isinstance(result, str)
        assert "Mock response" in result
        assert mock_llm_adapter.call_count == 1
        assert mock_llm_adapter.last_prompt == "Hello, world!"

    async def test_mock_generate_with_system_prompt(self, mock_llm_adapter):
        result = await mock_llm_adapter.generate(
            "Tell me a joke",
            system_prompt="You are a comedian",
            temperature=0.8,
            max_tokens=100,
        )
        assert isinstance(result, str)
        assert mock_llm_adapter.last_prompt == "Tell me a joke"

    async def test_mock_generate_structured(self, mock_llm_adapter):
        class TestSchema(BaseModel):
            name: str = "test"
            value: int = 42

        result = await mock_llm_adapter.generate_structured(
            "Generate a test object", TestSchema
        )
        assert isinstance(result, BaseModel)

    async def test_mock_health_check(self, mock_llm_adapter):
        healthy = await mock_llm_adapter.health_check()
        assert healthy is True

    async def test_mock_tracks_multiple_calls(self, mock_llm_adapter):
        await mock_llm_adapter.generate("First call")
        await mock_llm_adapter.generate("Second call")
        await mock_llm_adapter.generate("Third call")
        assert mock_llm_adapter.call_count == 3
        assert mock_llm_adapter.last_prompt == "Third call"


@pytest.mark.unit
class TestMockEmbeddingAdapter:
    """Test behavior of a mock Embedding adapter implementation."""

    @pytest.fixture
    def mock_embedding_adapter(self):
        """Create a concrete mock EmbeddingAdapter for testing."""

        class MockEmbeddingAdapter(EmbeddingAdapter):
            def __init__(self, text_dim=1024, image_dim=768, audio_dim=512):
                self._text_dim = text_dim
                self._image_dim = image_dim
                self._audio_dim = audio_dim

            async def encode_text(self, texts: list[str]) -> list[list[float]]:
                return [[0.1] * self._text_dim for _ in texts]

            async def encode_image(self, image_paths: list[str]) -> list[list[float]]:
                return [[0.2] * self._image_dim for _ in image_paths]

            async def encode_audio(self, audio_paths: list[str]) -> list[list[float]]:
                return [[0.3] * self._audio_dim for _ in audio_paths]

            def dimension(self) -> dict[str, int]:
                return {
                    "text": self._text_dim,
                    "image": self._image_dim,
                    "audio": self._audio_dim,
                }

        return MockEmbeddingAdapter()

    async def test_encode_text_single(self, mock_embedding_adapter):
        result = await mock_embedding_adapter.encode_text(["hello world"])
        assert len(result) == 1
        assert len(result[0]) == 1024

    async def test_encode_text_multiple(self, mock_embedding_adapter):
        texts = ["hello", "world", "test"]
        result = await mock_embedding_adapter.encode_text(texts)
        assert len(result) == 3
        for embedding in result:
            assert len(embedding) == 1024

    async def test_encode_image(self, mock_embedding_adapter):
        result = await mock_embedding_adapter.encode_image(["/img1.jpg", "/img2.png"])
        assert len(result) == 2
        assert len(result[0]) == 768

    async def test_encode_audio(self, mock_embedding_adapter):
        result = await mock_embedding_adapter.encode_audio(["/audio.mp3"])
        assert len(result) == 1
        assert len(result[0]) == 512

    def test_dimension(self, mock_embedding_adapter):
        dims = mock_embedding_adapter.dimension()
        assert dims["text"] == 1024
        assert dims["image"] == 768
        assert dims["audio"] == 512

    async def test_encode_text_empty_list(self, mock_embedding_adapter):
        result = await mock_embedding_adapter.encode_text([])
        assert result == []

    async def test_encode_image_empty_list(self, mock_embedding_adapter):
        result = await mock_embedding_adapter.encode_image([])
        assert result == []


# ============================================================
# Factory Tests (with mocks)
# ============================================================


@pytest.mark.unit
class TestLLMFactory:
    """Test the LLM factory functions with mocked providers."""

    def test_create_ollama_adapter(self):
        from membrain.config import LLMConfig, OllamaConfig
        from membrain.llm.factory import create_llm_adapter

        config = LLMConfig(provider="ollama", ollama=OllamaConfig(base_url="http://test:11434"))
        with patch("membrain.llm.ollama.OllamaAdapter") as MockOllama:
            mock_instance = MagicMock(spec=LLMAdapter)
            MockOllama.return_value = mock_instance
            adapter = create_llm_adapter(config)
            MockOllama.assert_called_once_with(config.ollama)
            assert adapter is mock_instance

    def test_create_openai_adapter(self):
        from membrain.config import LLMConfig, OpenAICompatibleConfig
        from membrain.llm.factory import create_llm_adapter

        config = LLMConfig(
            provider="openai_compatible",
            openai_compatible=OpenAICompatibleConfig(api_key="test-key"),
        )
        with patch("membrain.llm.openai_compat.OpenAICompatibleAdapter") as MockOpenAI:
            mock_instance = MagicMock(spec=LLMAdapter)
            MockOpenAI.return_value = mock_instance
            adapter = create_llm_adapter(config)
            MockOpenAI.assert_called_once()

    def test_create_llamacpp_raises_not_implemented(self):
        from membrain.config import LLMConfig
        from membrain.llm.factory import create_llm_adapter

        config = LLMConfig(provider="llamacpp")
        with pytest.raises(NotImplementedError, match="llama.cpp adapter not yet implemented"):
            create_llm_adapter(config)

    def test_create_unknown_provider_raises_value_error(self):
        from membrain.config import LLMConfig
        from membrain.llm.factory import create_llm_adapter

        config = LLMConfig(provider="unknown_provider")
        with pytest.raises(ValueError, match="Unknown LLM provider"):
            create_llm_adapter(config)

    def test_create_unknown_embedding_provider_raises_value_error(self):
        from membrain.config import EmbeddingConfig, EmbeddingModelConfig
        from membrain.llm.factory import create_embedding_adapter

        config = EmbeddingConfig(
            text=EmbeddingModelConfig(provider="unknown_api")
        )
        with pytest.raises(ValueError, match="Unknown embedding provider"):
            create_embedding_adapter(config)


# ============================================================
# Async Behavior Tests
# ============================================================


@pytest.mark.unit
class TestAsyncBehavior:
    """Test that adapter methods work correctly in async context."""

    async def test_llm_generate_is_awaitable(self):
        class AsyncLLM(LLMAdapter):
            async def generate(self, prompt, **kwargs):
                return "response"
            async def generate_structured(self, prompt, schema, **kwargs):
                return schema.model_construct()
            async def health_check(self):
                return True

        adapter = AsyncLLM()
        result = await adapter.generate("test")
        assert result == "response"

    async def test_embedding_encode_is_awaitable(self):
        class AsyncEmb(EmbeddingAdapter):
            async def encode_text(self, texts):
                return [[0.0] * 10]
            async def encode_image(self, image_paths):
                return [[0.0] * 10]
            async def encode_audio(self, audio_paths):
                return [[0.0] * 10]
            def dimension(self):
                return {"text": 10, "image": 10, "audio": 10}

        adapter = AsyncEmb()
        result = await adapter.encode_text(["hello"])
        assert len(result) == 1
        assert len(result[0]) == 10

    async def test_concurrent_generate_calls(self):
        import asyncio

        class SlowLLM(LLMAdapter):
            async def generate(self, prompt, **kwargs):
                await asyncio.sleep(0.01)
                return f"response to {prompt}"
            async def generate_structured(self, prompt, schema, **kwargs):
                return schema.model_construct()
            async def health_check(self):
                return True

        adapter = SlowLLM()
        tasks = [adapter.generate(f"prompt_{i}") for i in range(5)]
        results = await asyncio.gather(*tasks)
        assert len(results) == 5
        for i, result in enumerate(results):
            assert f"prompt_{i}" in result
