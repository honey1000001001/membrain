"""
MemBrain — Memory Pipeline Orchestrator

Coordinates all pipeline steps to transform raw text + optional media
into a fully-processed MemoryRecord ready for storage.

Steps:
  1. Encode text (and media) into embeddings
  2. Extract associative cues (LLM)
  3. Analyze emotion (LLM)
  4. Compute salience (rule-based)
  5. Fuse embeddings
  6. Assemble MemoryRecord

Steps 2 & 3 run in parallel via asyncio.gather.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import structlog

from membrain.core.pipeline.cue_extractor import extract_cues
from membrain.core.pipeline.emotion import analyze_emotion
from membrain.core.pipeline.encoder import encode_text, encode_image, encode_audio
from membrain.core.pipeline.fusion import fuse_embeddings
from membrain.core.pipeline.salience import compute_salience
from membrain.llm.base import LLMAdapter, EmbeddingAdapter
from membrain.models.cues import MemoryCues
from membrain.models.enums import ModalityType, SourceType
from membrain.models.memory import EmbeddingSet, MediaReference, MemoryRecord

if TYPE_CHECKING:
    pass

logger = structlog.get_logger()


class MemoryPipeline:
    """
    Orchestrates the full memory encoding pipeline.

    Transforms raw text (and optional media) into a fully-fledged MemoryRecord
    with embeddings, cues, emotion, and salience score.
    """

    async def process(
        self,
        text: str,
        source_type: SourceType,
        user_id: str,
        llm: LLMAdapter,
        embedding: EmbeddingAdapter,
        media: list[MediaReference] | None = None,
    ) -> MemoryRecord:
        """
        Process raw text (+ optional media) into a MemoryRecord.

        Parameters
        ----------
        text : str
            The text content of the memory.
        source_type : SourceType
            How this memory was created (conversation, observation, etc.).
        user_id : str
            The user this memory belongs to.
        llm : LLMAdapter
            LLM adapter for cue extraction and emotion analysis.
        embedding : EmbeddingAdapter
            Embedding adapter for encoding text and media.
        media : list[MediaReference] | None
            Optional list of media attachments.

        Returns
        -------
        MemoryRecord
            A fully processed memory record ready for storage.
        """
        has_media = media is not None and len(media) > 0

        logger.info(
            "Pipeline processing started",
            source_type=source_type.value,
            text_length=len(text),
            has_media=has_media,
        )

        # ── Step 1: Encode text ──────────────────────────────────
        text_embedding = await encode_text(text, embedding)

        # ── Steps 2+3: Extract cues & analyze emotion (parallel) ──
        cues, emotion = await asyncio.gather(
            extract_cues(text, llm),
            analyze_emotion(text, [], llm),
        )

        # After cues are extracted, re-analyze emotion with emotion tags
        # (the first pass generates tags; second pass uses them as hints)
        # But to avoid an extra LLM call, we use the tags from cues
        # to refine emotion if tags were found.
        if cues.emotion_tags:
            logger.debug(
                "Re-running emotion analysis with extracted tags",
                tags=cues.emotion_tags,
            )
            emotion = await analyze_emotion(text, cues.emotion_tags, llm)

        # ── Step 4: Compute salience ──────────────────────────────
        salience = compute_salience(
            emotion=emotion,
            cues=cues,
            content_length=len(text),
            has_media=has_media,
        )

        # ── Step 5: Fuse embeddings ───────────────────────────────
        embedding_dict: dict[str, list[float]] = {"text": text_embedding}

        # Encode media if present
        visual_embedding: list[float] | None = None
        audio_embedding: list[float] | None = None

        if media:
            for ref in media:
                if ref.file_type.startswith("image/") and visual_embedding is None:
                    visual_embedding = await encode_image(ref.file_path, embedding)
                    embedding_dict["visual"] = visual_embedding
                elif ref.file_type.startswith("audio/") and audio_embedding is None:
                    audio_embedding = await encode_audio(ref.file_path, embedding)
                    embedding_dict["audio"] = audio_embedding

        fused = fuse_embeddings(embedding_dict)

        # ── Step 6: Assemble MemoryRecord ─────────────────────────
        embedding_set = EmbeddingSet(
            text=text_embedding if text_embedding else None,
            visual=visual_embedding,
            audio=audio_embedding,
            fused=fused,
        )

        # Determine modality type
        modality = ModalityType.TEXT
        if visual_embedding and audio_embedding:
            modality = ModalityType.MULTIMODAL
        elif visual_embedding:
            modality = ModalityType.IMAGE
        elif audio_embedding:
            modality = ModalityType.AUDIO
        elif has_media:
            modality = ModalityType.MULTIMODAL

        record = MemoryRecord(
            user_id=user_id,
            source_type=source_type,
            modality_type=modality,
            content_text=text,
            content_media=media or [],
            embeddings=embedding_set,
            cues=cues,
            emotion=emotion,
            salience=salience,
        )

        logger.info(
            "Pipeline processing complete",
            memory_id=str(record.memory_id),
            primary_emotion=emotion.primary,
            salience=round(salience, 3),
            modality=modality.value,
            topics=cues.topics[:3] if cues.topics else [],
        )

        return record
