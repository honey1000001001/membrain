"""
MemBrain — Multi-Modal Encoder Pipeline Module

Wraps the EmbeddingAdapter to provide simple encode_text/encode_image/encode_audio
functions. Falls back to deterministic mock embeddings when models aren't loaded.
"""

from __future__ import annotations

import hashlib
import math

import structlog

from membrain.llm.embedding import LocalEmbeddingAdapter

logger = structlog.get_logger()

# Default dimension map (matches LocalEmbeddingAdapter defaults)
_MODALITY_DIMS = {
    "text": 1024,
    "image": 768,
    "audio": 512,
}


def _mock_embedding(text: str, dim: int) -> list[float]:
    """Generate a deterministic mock embedding from a text hash."""
    h = hashlib.sha256(text.encode()).hexdigest()
    vec = [
        float(int(h[i : i + 2], 16)) / 255.0
        for i in range(0, min(len(h), dim * 2), 2)
    ]
    vec = vec[:dim]
    while len(vec) < dim:
        vec.append(0.0)
    norm = math.sqrt(sum(x * x for x in vec))
    if norm > 0:
        vec = [x / norm for x in vec]
    return vec


def _mock_zero_embedding(dim: int) -> list[float]:
    """Return a zero-vector of the given dimension."""
    return [0.0] * dim


async def encode_text(
    text: str,
    adapter: LocalEmbeddingAdapter | None = None,
) -> list[float]:
    """
    Encode a single text string into an embedding vector.

    Uses the provided LocalEmbeddingAdapter; falls back to mock
    embedding if no adapter is available or the model isn't loaded.
    """
    dim = _MODALITY_DIMS["text"]

    if adapter is not None:
        try:
            results = await adapter.encode_text([text])
            if results and len(results[0]) > 0:
                return results[0]
        except Exception:
            logger.warning("Text encoding failed, falling back to mock embedding")

    # Fallback: deterministic mock
    return _mock_embedding(text, dim)


async def encode_image(
    path: str,
    adapter: LocalEmbeddingAdapter | None = None,
) -> list[float]:
    """
    Encode an image file into an embedding vector.

    Uses the provided adapter; returns a mock zero-vector if not available.
    """
    dim = _MODALITY_DIMS["image"]

    if adapter is not None:
        try:
            results = await adapter.encode_image([path])
            if results and len(results[0]) > 0:
                # Check if it's a non-trivial result (not all zeros)
                if any(v != 0.0 for v in results[0]):
                    return results[0]
        except Exception:
            logger.warning("Image encoding failed", path=path)

    logger.warning("Image encoder not available, returning zero-vector", path=path)
    return _mock_zero_embedding(dim)


async def encode_audio(
    path: str,
    adapter: LocalEmbeddingAdapter | None = None,
) -> list[float]:
    """
    Encode an audio file into an embedding vector.

    Uses the provided adapter; returns a mock zero-vector if not available.
    """
    dim = _MODALITY_DIMS["audio"]

    if adapter is not None:
        try:
            results = await adapter.encode_audio([path])
            if results and len(results[0]) > 0:
                if any(v != 0.0 for v in results[0]):
                    return results[0]
        except Exception:
            logger.warning("Audio encoding failed", path=path)

    logger.warning("Audio encoder not available, returning zero-vector", path=path)
    return _mock_zero_embedding(dim)
