"""
MemBrain — LLM/Embedding Abstract Base Classes

These interfaces define the contract that all provider adapters must implement.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel


class LLMAdapter(ABC):
    """LLM 适配器抽象基类"""

    @abstractmethod
    async def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.3,
        max_tokens: int = 2048,
        response_format: str | None = None,
    ) -> str:
        """Generate a text completion from the LLM."""
        ...

    @abstractmethod
    async def generate_structured(
        self,
        prompt: str,
        schema: type[BaseModel],
        system_prompt: str = "",
        temperature: float = 0.1,
        max_retries: int = 2,
    ) -> BaseModel:
        """Generate a structured (JSON) output validated against a Pydantic schema."""
        ...

    @abstractmethod
    async def health_check(self) -> bool:
        """Check if the LLM backend is reachable and responsive."""
        ...
    async def generate_multimodal(
        self,
        messages: list[dict],
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> str:
        """Generate a completion from multimodal messages.

        Messages can contain multimodal content blocks:
        - image_url: {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}
        - input_audio: {"type": "input_audio", "input_audio": {"data": "data:audio/mp3;base64,..."}}
        - video_url: {"type": "video_url", "video_url": {"url": "..."}, "fps": 2}

        Default implementation raises NotImplementedError.
        Subclasses that support multimodal inputs should override this.
        """
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support generate_multimodal"
        )



class EmbeddingAdapter(ABC):
    """Embedding 模型适配器抽象基类"""

    @abstractmethod
    async def encode_text(self, texts: list[str]) -> list[list[float]]:
        """Encode one or more text strings into embeddings."""
        ...

    @abstractmethod
    async def encode_image(self, image_paths: list[str]) -> list[list[float]]:
        """Encode one or more image files into embeddings."""
        ...

    @abstractmethod
    async def encode_audio(self, audio_paths: list[str]) -> list[list[float]]:
        """Encode one or more audio files into embeddings."""
        ...

    @abstractmethod
    def dimension(self) -> dict[str, int]:
        """Return the embedding dimensions for each modality."""
        ...
