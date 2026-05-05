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
import os
from typing import TYPE_CHECKING

import structlog

from membrain.core.pipeline.cue_extractor import extract_cues
from membrain.core.pipeline.emotion import analyze_emotion
from membrain.core.pipeline.encoder import encode_text, encode_multimodal
from membrain.core.pipeline.fusion import fuse_embeddings
from membrain.core.pipeline.salience import compute_salience
from membrain.llm.base import LLMAdapter, EmbeddingAdapter
from membrain.models.cues import MemoryCues
from membrain.models.enums import ModalityType, SourceType
from membrain.models.memory import EmbeddingSet, MediaReference, MemoryRecord

if TYPE_CHECKING:
    pass

logger = structlog.get_logger()


def _detect_mime_type(file_path: str) -> str:
    """Detect MIME type from file extension."""
    ext = os.path.splitext(file_path)[1].lower()
    mime_map = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".gif": "image/gif",
        ".webp": "image/webp",
        ".bmp": "image/bmp",
        ".svg": "image/svg+xml",
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".ogg": "audio/ogg",
        ".flac": "audio/flac",
        ".m4a": "audio/mp4",
        ".aac": "audio/aac",
        ".mp4": "video/mp4",
        ".avi": "video/x-msvideo",
        ".mov": "video/quicktime",
        ".mkv": "video/x-matroska",
        ".webm": "video/webm",
    }
    return mime_map.get(ext, "application/octet-stream")


def _determine_modality(
    image_paths: list[str],
    audio_path: str | None,
    video_path: str | None,
    has_media: bool,
) -> ModalityType:
    """Determine the modality type based on what media is present."""
    has_image = bool(image_paths)
    has_audio = audio_path is not None
    has_video = video_path is not None

    modalities_present = sum([has_image, has_audio, has_video])

    if modalities_present > 1:
        return ModalityType.MULTIMODAL
    elif has_image:
        return ModalityType.IMAGE
    elif has_audio:
        return ModalityType.AUDIO
    elif has_video:
        return ModalityType.VIDEO
    elif has_media:
        return ModalityType.MULTIMODAL
    else:
        return ModalityType.TEXT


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

        If media files are provided, uses the multimodal pipeline to:
        - Describe/transcribe each media file via LLM
        - Concatenate descriptions with original text
        - Embed the enriched text as a unified vector
        - Create MediaReference objects for each file

        Parameters
        ----------
        text : str
            The text content of the memory.
        source_type : SourceType
            How this memory was created (conversation, observation, etc.).
        user_id : str
            The user this memory belongs to.
        llm : LLMAdapter
            LLM adapter for cue extraction, emotion analysis, and multimodal understanding.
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
            num_media=len(media) if media else 0,
        )

        # ── Classify media files ───────────────────────────────
        image_paths: list[str] = []
        audio_path: str | None = None
        video_path: str | None = None
        media_references: list[MediaReference] = []

        if media:
            for ref in media:
                if ref.file_type.startswith("image/"):
                    image_paths.append(ref.file_path)
                elif ref.file_type.startswith("audio/") and audio_path is None:
                    audio_path = ref.file_path
                elif ref.file_type.startswith("video/") and video_path is None:
                    video_path = ref.file_path
                media_references.append(ref)

        has_multimodal = bool(image_paths or audio_path or video_path)

        # ── Step 1: Encode text + media ────────────────────────
        if has_multimodal:
            # Use the full multimodal pipeline: describe/transcribe media,
            # concatenate with text, then encode the enriched text
            enriched_text, text_embedding = await encode_multimodal(
                text=text,
                image_paths=image_paths if image_paths else None,
                audio_path=audio_path,
                video_path=video_path,
                llm_adapter=llm,
                embedding_adapter=embedding,
            )

            # Update media references with descriptions from the enriched text
            # The enriched_text already contains all descriptions
            content_text = enriched_text
        else:
            text_embedding = await encode_text(text, embedding)
            content_text = text

        # ── Steps 2+3: Extract cues & analyze emotion (parallel) ──
        # Use original text for cue extraction (descriptions are supplementary)
        cues, emotion = await asyncio.gather(
            extract_cues(text, llm),
            analyze_emotion(text, [], llm),
        )

        # After cues are extracted, re-analyze emotion with emotion tags
        if cues.emotion_tags:
            logger.debug(
                "Re-running emotion analysis with extracted tags",
                tags=cues.emotion_tags,
            )
            emotion = await analyze_emotion(text, cues.emotion_tags, llm)

        # ── Step 4: Compute salience ──────────────────────────
        salience = compute_salience(
            emotion=emotion,
            cues=cues,
            content_length=len(text),
            has_media=has_media,
        )

        # ── Step 5: Fuse embeddings ───────────────────────────
        # In API-based multimodal mode, the text embedding already contains
        # all modal information (from enriched_text). Use multimodal_enriched
        # fusion mode to give it weight=1.0.
        if has_multimodal:
            embedding_dict: dict[str, list[float]] = {"text": text_embedding}
            fused = fuse_embeddings(embedding_dict, mode="multimodal_enriched")
        else:
            embedding_dict = {"text": text_embedding}
            fused = fuse_embeddings(embedding_dict)

        # ── Step 6: Assemble MemoryRecord ─────────────────────
        embedding_set = EmbeddingSet(
            text=text_embedding if text_embedding else None,
            visual=None,  # In API mode, visual info is in text embedding
            audio=None,   # In API mode, audio info is in text embedding
            fused=fused,
        )

        # Determine modality type
        modality = _determine_modality(image_paths, audio_path, video_path, has_media)

        # Create MediaReference objects for any media files that weren't
        # already in the provided list (from file paths)
        all_media_refs = list(media_references)

        record = MemoryRecord(
            user_id=user_id,
            source_type=source_type,
            modality_type=modality,
            content_text=content_text,
            content_media=all_media_refs,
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
            content_text_length=len(content_text),
        )

        return record
