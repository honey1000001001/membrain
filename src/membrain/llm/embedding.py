"""
MemBrain — Embedding Adapter

Local embedding model management using sentence-transformers / ONNX Runtime.
"""

from __future__ import annotations

import structlog
from .base import EmbeddingAdapter

logger = structlog.get_logger()


class LocalEmbeddingAdapter(EmbeddingAdapter):
    """Embedding adapter using local models via sentence-transformers."""

    def __init__(
        self,
        text_model: str = "BAAI/bge-m3",
        text_device: str = "cpu",
        text_dimension: int = 1024,
    ) -> None:
        self._text_model_name = text_model
        self._text_device = text_device
        self._text_dimension = text_dimension
        self._text_model = None  # Lazy-loaded

    def _ensure_text_model(self):
        """Lazy-load the text embedding model."""
        if self._text_model is None:
            try:
                from sentence_transformers import SentenceTransformer
                logger.info("Loading text embedding model", model=self._text_model_name, device=self._text_device)
                self._text_model = SentenceTransformer(
                    self._text_model_name,
                    device=self._text_device,
                )
                logger.info("Text embedding model loaded")
            except ImportError:
                logger.warning("sentence-transformers not installed, using mock embeddings")
                self._text_model = "mock"

    async def encode_text(self, texts: list[str]) -> list[list[float]]:
        """Encode text strings into embeddings."""
        self._ensure_text_model()

        if self._text_model == "mock":
            # Return mock embeddings for testing
            import hashlib
            import math
            results = []
            for text in texts:
                # Deterministic mock embedding from text hash
                h = hashlib.sha256(text.encode()).hexdigest()
                vec = [float(int(h[i:i+2], 16)) / 255.0 for i in range(0, min(len(h), self._text_dimension * 2), 2)]
                # Pad or truncate to dimension
                vec = vec[:self._text_dimension]
                while len(vec) < self._text_dimension:
                    vec.append(0.0)
                # Normalize
                norm = math.sqrt(sum(x * x for x in vec))
                if norm > 0:
                    vec = [x / norm for x in vec]
                results.append(vec)
            return results

        import numpy as np
        embeddings = self._text_model.encode(texts, normalize_embeddings=True)
        return embeddings.tolist()

    async def encode_image(self, image_paths: list[str]) -> list[list[float]]:
        """Encode images into embeddings. Requires SigLIP model."""
        logger.warning("Image encoding not yet implemented, returning mock embeddings")
        return [[0.0] * 768 for _ in image_paths]

    async def encode_audio(self, audio_paths: list[str]) -> list[list[float]]:
        """Encode audio into embeddings. Requires CLAP model."""
        logger.warning("Audio encoding not yet implemented, returning mock embeddings")
        return [[0.0] * 512 for _ in audio_paths]

    def dimension(self) -> dict[str, int]:
        return {
            "text": self._text_dimension,
            "image": 768,
            "audio": 512,
        }
