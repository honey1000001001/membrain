"""
MemBrain — Multi-Modal Encoder Pipeline Module

Provides API-based multimodal understanding (image description, audio transcription,
video description) via LLM's generate_multimodal, plus text/embedding encoding.

All modalities fall back to text embedding of their descriptions when a dedicated
embedding model is not available (API-based approach).
"""

from __future__ import annotations

import hashlib
import math
from typing import TYPE_CHECKING

import structlog

if TYPE_CHECKING:
    from membrain.llm.base import EmbeddingAdapter, LLMAdapter

logger = structlog.get_logger()

# Default dimension map (matches LocalEmbeddingAdapter defaults)
MODALITY_DIMS: dict[str, int] = {
    "text": 1024,
    "image": 1024,
    "audio": 1024,
    "video": 1024,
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


# ── Text Embedding ────────────────────────────────────────────


async def encode_text(
    text: str,
    adapter: EmbeddingAdapter | None = None,
) -> list[float]:
    """
    Encode a single text string into an embedding vector.

    Uses the provided EmbeddingAdapter; falls back to mock embedding
    if no adapter is available or the model isn't loaded.
    """
    dim = MODALITY_DIMS["text"]

    if adapter is not None:
        try:
            results = await adapter.encode_text([text])
            if results and len(results[0]) > 0:
                return results[0]
        except Exception:
            logger.warning("Text encoding failed, falling back to mock embedding")

    # Fallback: deterministic mock
    return _mock_embedding(text, dim)


# ── Multimodal Description Functions ─────────────────────────


async def describe_image(
    image_path_or_bytes: str | bytes,
    llm: LLMAdapter | None = None,
) -> str:
    """
    Generate a text description of an image via LLM vision.

    Uses generate_multimodal with an image_url content block.
    Falls back to a generic placeholder if LLM is unavailable.
    """
    if llm is None:
        logger.warning("No LLM available for image description, using fallback")
        return "[Image content]"

    try:
        from membrain.llm.openai_compat import OpenAICompatibleAdapter

        if isinstance(llm, OpenAICompatibleAdapter):
            image_block = llm._prepare_image_content(image_path_or_bytes)
            messages = [
                {
                    "role": "user",
                    "content": [
                        image_block,
                        {
                            "type": "text",
                            "text": "Please describe this image in detail. Describe the visual content, objects, people, setting, colors, and any text visible.",
                        },
                    ],
                }
            ]
            description = await llm.generate_multimodal(messages=messages)
            return description.strip()
        else:
            # Generic LLM fallback — cannot do vision
            logger.warning("LLM does not support multimodal, using text fallback")
            return "[Image content]"
    except Exception as e:
        logger.warning("Image description failed", error=str(e))
        return "[Image description failed]"


async def transcribe_audio(
    audio_path_or_bytes: str | bytes,
    llm: LLMAdapter | None = None,
) -> str:
    """
    Transcribe audio content via LLM audio understanding.

    Uses generate_multimodal with an input_audio content block.
    Falls back to a generic placeholder if LLM is unavailable.
    """
    if llm is None:
        logger.warning("No LLM available for audio transcription, using fallback")
        return "[Audio content]"

    try:
        from membrain.llm.openai_compat import OpenAICompatibleAdapter

        if isinstance(llm, OpenAICompatibleAdapter):
            audio_block = llm._prepare_audio_content(audio_path_or_bytes)
            messages = [
                {
                    "role": "user",
                    "content": [
                        audio_block,
                        {
                            "type": "text",
                            "text": "Please transcribe the audio content. Include all spoken words, and describe any notable sounds or music if present.",
                        },
                    ],
                }
            ]
            transcription = await llm.generate_multimodal(messages=messages)
            return transcription.strip()
        else:
            logger.warning("LLM does not support multimodal, using text fallback")
            return "[Audio content]"
    except Exception as e:
        logger.warning("Audio transcription failed", error=str(e))
        return "[Audio transcription failed]"


async def describe_video(
    video_path_or_url: str,
    llm: LLMAdapter | None = None,
    fps: int = 2,
) -> str:
    """
    Describe video content via LLM video understanding.

    Uses generate_multimodal with a video_url content block.
    Falls back to a generic placeholder if LLM is unavailable.
    """
    if llm is None:
        logger.warning("No LLM available for video description, using fallback")
        return "[Video content]"

    try:
        from membrain.llm.openai_compat import OpenAICompatibleAdapter

        if isinstance(llm, OpenAICompatibleAdapter):
            video_block = llm._prepare_video_content(video_path_or_url)
            # Override fps if caller specified a different value
            if fps != 2:
                video_block["fps"] = fps
            messages = [
                {
                    "role": "user",
                    "content": [
                        video_block,
                        {
                            "type": "text",
                            "text": "Please describe this video in detail. Describe the visual scenes, actions, people, objects, setting, and any audio or dialogue if present.",
                        },
                    ],
                }
            ]
            description = await llm.generate_multimodal(messages=messages)
            return description.strip()
        else:
            logger.warning("LLM does not support multimodal, using text fallback")
            return "[Video content]"
    except Exception as e:
        logger.warning("Video description failed", error=str(e))
        return "[Video description failed]"


# ── Embedding Encoding (API-based multimodal) ─────────────────


async def encode_image(
    image_path: str,
    embedding_adapter: EmbeddingAdapter | None = None,
    llm_adapter: LLMAdapter | None = None,
) -> list[float]:
    """
    Encode an image into an embedding vector.

    Strategy: describe the image via LLM, then embed the text description.
    Falls back to EmbeddingAdapter.encode_image if LLM is unavailable,
    then to a mock zero-vector as last resort.
    """
    dim = MODALITY_DIMS["image"]

    # Primary: text embedding of image description
    if llm_adapter is not None:
        try:
            description = await describe_image(image_path, llm_adapter)
            if description and not description.startswith("["):
                return await encode_text(description, embedding_adapter)
        except Exception as e:
            logger.warning("Image description-based encoding failed", error=str(e))

    # Fallback: dedicated image embedding adapter
    if embedding_adapter is not None:
        try:
            results = await embedding_adapter.encode_image([image_path])
            if results and len(results[0]) > 0 and any(v != 0.0 for v in results[0]):
                return results[0]
        except Exception:
            logger.warning("Image encoding failed", path=image_path)

    logger.warning("Image encoder not available, returning zero-vector", path=image_path)
    return _mock_zero_embedding(dim)


async def encode_audio(
    audio_path: str,
    embedding_adapter: EmbeddingAdapter | None = None,
    llm_adapter: LLMAdapter | None = None,
) -> list[float]:
    """
    Encode an audio file into an embedding vector.

    Strategy: transcribe the audio via LLM, then embed the text transcription.
    Falls back to EmbeddingAdapter.encode_audio if LLM is unavailable,
    then to a mock zero-vector as last resort.
    """
    dim = MODALITY_DIMS["audio"]

    # Primary: text embedding of audio transcription
    if llm_adapter is not None:
        try:
            transcription = await transcribe_audio(audio_path, llm_adapter)
            if transcription and not transcription.startswith("["):
                return await encode_text(transcription, embedding_adapter)
        except Exception as e:
            logger.warning("Audio transcription-based encoding failed", error=str(e))

    # Fallback: dedicated audio embedding adapter
    if embedding_adapter is not None:
        try:
            results = await embedding_adapter.encode_audio([audio_path])
            if results and len(results[0]) > 0 and any(v != 0.0 for v in results[0]):
                return results[0]
        except Exception:
            logger.warning("Audio encoding failed", path=audio_path)

    logger.warning("Audio encoder not available, returning zero-vector", path=audio_path)
    return _mock_zero_embedding(dim)


# ── Full Multimodal Pipeline ─────────────────────────────────


async def encode_multimodal(
    text: str,
    image_paths: list[str] | None = None,
    audio_path: str | None = None,
    video_path: str | None = None,
    llm_adapter: LLMAdapter | None = None,
    embedding_adapter: EmbeddingAdapter | None = None,
) -> tuple[str, list[float]]:
    """
    Full multimodal pipeline: describe/transcribe media, concatenate with
    original text, then encode into a fused embedding.

    Parameters
    ----------
    text : str
        Original text content.
    image_paths : list[str] | None
        Paths to image files.
    audio_path : str | None
        Path to an audio file.
    video_path : str | None
        Path to a video file.
    llm_adapter : LLMAdapter | None
        LLM adapter for multimodal understanding.
    embedding_adapter : EmbeddingAdapter | None
        Embedding adapter for encoding text.

    Returns
    -------
    tuple[str, list[float]]
        (enriched_text, fused_embedding)
        enriched_text: original text + concatenated media descriptions
        fused_embedding: text embedding of the enriched text
    """
    parts: list[str] = []
    if text:
        parts.append(text)

    # Describe images
    if image_paths:
        for img_path in image_paths:
            try:
                desc = await describe_image(img_path, llm_adapter)
                parts.append(f"[Image: {desc}]")
            except Exception as e:
                logger.warning("Image description failed in multimodal", path=img_path, error=str(e))

    # Transcribe audio
    if audio_path:
        try:
            transcript = await transcribe_audio(audio_path, llm_adapter)
            parts.append(f"[Audio: {transcript}]")
        except Exception as e:
            logger.warning("Audio transcription failed in multimodal", path=audio_path, error=str(e))

    # Describe video
    if video_path:
        try:
            desc = await describe_video(video_path, llm_adapter)
            parts.append(f"[Video: {desc}]")
        except Exception as e:
            logger.warning("Video description failed in multimodal", path=video_path, error=str(e))

    enriched_text = "\n".join(parts)

    logger.info(
        "Multimodal encoding complete",
        original_text_length=len(text),
        num_images=len(image_paths) if image_paths else 0,
        has_audio=audio_path is not None,
        has_video=video_path is not None,
        enriched_text_length=len(enriched_text),
    )

    # Encode the enriched text
    fused_embedding = await encode_text(enriched_text, embedding_adapter)

    return (enriched_text, fused_embedding)
