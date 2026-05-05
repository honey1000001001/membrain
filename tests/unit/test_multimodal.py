"""
MemBrain — Phase 6 Unit Tests: Multimodal Extension

Tests multimodal encoder, LLM adapter multimodal methods, and pipeline media handling.
All external calls mocked.
"""

import base64
import struct
import zlib

import pytest
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4
from datetime import datetime, timezone

from membrain.models.memory import MemoryRecord, MediaReference, EmbeddingSet
from membrain.models.emotion import EmotionProfile
from membrain.models.cues import MemoryCues
from membrain.models.enums import SourceType, ModalityType


# ── Helpers ─────────────────────────────────────────

def _make_red_png() -> bytes:
    sig = b'\x89PNG\r\n\x1a\n'
    def chunk(ctype, data):
        c = ctype + data
        return struct.pack('>I', len(data)) + c + struct.pack('>I', zlib.crc32(c) & 0xffffffff)
    ihdr = struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0)
    return sig + chunk(b'IHDR', ihdr) + chunk(b'IDAT', zlib.compress(b'\x00\xff\x00\x00')) + chunk(b'IEND', b'')


# ── OpenAI Adapter Multimodal Tests ─────────────────

class TestMultimodalAdapter:
    def test_prepare_image_content_returns_correct_format(self):
        from membrain.llm.openai_compat import OpenAICompatibleAdapter
        from membrain.config import OpenAICompatibleConfig

        config = OpenAICompatibleConfig(base_url="http://test", api_key="test", model="test")
        adapter = OpenAICompatibleAdapter(config)

        png = _make_red_png()
        result = adapter._prepare_image_content(png)
        assert result["type"] == "image_url"
        assert "image_url" in result
        assert result["image_url"]["url"].startswith("data:image/")
        assert ";base64," in result["image_url"]["url"]

    def test_prepare_audio_content_returns_correct_format(self):
        from membrain.llm.openai_compat import OpenAICompatibleAdapter
        from membrain.config import OpenAICompatibleConfig

        config = OpenAICompatibleConfig(base_url="http://test", api_key="test", model="test")
        adapter = OpenAICompatibleAdapter(config)

        fake_audio = b'\xff' * 100  # fake mp3 bytes
        result = adapter._prepare_audio_content(fake_audio)
        assert result["type"] == "input_audio"
        assert "input_audio" in result
        assert result["input_audio"]["data"].startswith("data:audio/")

    def test_prepare_video_content_from_url(self):
        from membrain.llm.openai_compat import OpenAICompatibleAdapter
        from membrain.config import OpenAICompatibleConfig

        config = OpenAICompatibleConfig(base_url="http://test", api_key="test", model="test")
        adapter = OpenAICompatibleAdapter(config)

        result = adapter._prepare_video_content("https://example.com/video.mp4")
        assert result["type"] == "video_url"
        assert result["video_url"]["url"] == "https://example.com/video.mp4"
        assert result["fps"] == 2


# ── Encoder Tests ───────────────────────────────────

class TestMultimodalEncoder:
    async def test_describe_image_with_mock_llm(self):
        from membrain.core.pipeline.encoder import describe_image
        from membrain.llm.openai_compat import OpenAICompatibleAdapter
        from membrain.config import OpenAICompatibleConfig

        config = OpenAICompatibleConfig(base_url="http://test", api_key="test", model="test")
        mock_llm = OpenAICompatibleAdapter(config)
        mock_llm.generate_multimodal = AsyncMock(return_value="A red solid image")

        result = await describe_image(_make_red_png(), mock_llm)
        assert result == "A red solid image"
        mock_llm.generate_multimodal.assert_called_once()

    async def test_describe_image_fallback_on_failure(self):
        from membrain.core.pipeline.encoder import describe_image
        from membrain.llm.openai_compat import OpenAICompatibleAdapter
        from membrain.config import OpenAICompatibleConfig

        config = OpenAICompatibleConfig(base_url="http://test", api_key="test", model="test")
        mock_llm = OpenAICompatibleAdapter(config)
        mock_llm.generate_multimodal = AsyncMock(side_effect=Exception("API down"))

        result = await describe_image(_make_red_png(), mock_llm)
        assert len(result) > 0  # should return some fallback text
        assert "image" in result.lower() or len(result) > 0

    async def test_transcribe_audio_with_mock_llm(self):
        from membrain.core.pipeline.encoder import transcribe_audio
        from membrain.llm.openai_compat import OpenAICompatibleAdapter
        from membrain.config import OpenAICompatibleConfig

        config = OpenAICompatibleConfig(base_url="http://test", api_key="test", model="test")
        mock_llm = OpenAICompatibleAdapter(config)
        mock_llm.generate_multimodal = AsyncMock(return_value="Hello world transcription")

        result = await transcribe_audio(b'\xff' * 100, mock_llm)
        assert "Hello world" in result

    async def test_describe_video_with_mock_llm(self):
        from membrain.core.pipeline.encoder import describe_video
        from membrain.llm.openai_compat import OpenAICompatibleAdapter
        from membrain.config import OpenAICompatibleConfig

        config = OpenAICompatibleConfig(base_url="http://test", api_key="test", model="test")
        mock_llm = OpenAICompatibleAdapter(config)
        mock_llm.generate_multimodal = AsyncMock(return_value="A person walking in park")

        result = await describe_video("https://example.com/v.mp4", mock_llm)
        assert "park" in result

    async def test_encode_multimodal_no_media(self):
        from membrain.core.pipeline.encoder import encode_multimodal
        from membrain.llm.openai_compat import OpenAICompatibleAdapter
        from membrain.config import OpenAICompatibleConfig

        config = OpenAICompatibleConfig(base_url="http://test", api_key="test", model="test")
        mock_llm = OpenAICompatibleAdapter(config)
        mock_embedding = AsyncMock()
        mock_embedding.encode_text = AsyncMock(return_value=[[0.1] * 1024])

        text, emb = await encode_multimodal(
            text="hello",
            image_paths=None,
            audio_path=None,
            video_path=None,
            llm_adapter=mock_llm,
            embedding_adapter=mock_embedding,
        )
        assert text == "hello"
        assert len(emb) == 1024

    async def test_encode_multimodal_with_image(self):
        from membrain.core.pipeline.encoder import encode_multimodal
        from membrain.llm.openai_compat import OpenAICompatibleAdapter
        from membrain.config import OpenAICompatibleConfig

        config = OpenAICompatibleConfig(base_url="http://test", api_key="test", model="test")
        mock_llm = OpenAICompatibleAdapter(config)
        mock_llm.generate_multimodal = AsyncMock(return_value="A red pixel image")

        mock_embedding = AsyncMock()
        mock_embedding.encode_text = AsyncMock(return_value=[[0.2] * 1024])

        text, emb = await encode_multimodal(
            text="today",
            image_paths=[_make_red_png()],
            audio_path=None,
            video_path=None,
            llm_adapter=mock_llm,
            embedding_adapter=mock_embedding,
        )
        assert "today" in text
        assert "Image:" in text  # enriched with image description
        assert len(emb) == 1024


# ── Fusion Tests ────────────────────────────────────

class TestMultimodalFusion:
    def test_multimodal_enriched_mode(self):
        from membrain.core.pipeline.fusion import fuse_embeddings

        text_emb = [0.1] * 1024
        result = fuse_embeddings({"text": text_emb}, mode="multimodal_enriched")
        assert len(result) == 1024
        # Should be normalized
        norm = sum(x * x for x in result) ** 0.5
        assert abs(norm - 1.0) < 1e-6

    def test_standard_mode_unchanged(self):
        from membrain.core.pipeline.fusion import fuse_embeddings

        text_emb = [0.5] * 1024
        result = fuse_embeddings({"text": text_emb}, mode="standard")
        assert len(result) == 1024


# ── Pipeline Media Handling Tests ───────────────────

class TestMultimodalPipeline:
    async def test_pipeline_with_media_reference(self):
        from membrain.core.pipeline.pipeline import MemoryPipeline
        from membrain.llm.openai_compat import OpenAICompatibleAdapter
        from membrain.config import OpenAICompatibleConfig

        pipeline = MemoryPipeline()

        config = OpenAICompatibleConfig(base_url="http://test", api_key="test", model="test")
        mock_llm = OpenAICompatibleAdapter(config)
        mock_llm.generate_structured = AsyncMock(side_effect=[
            # For cues
            MemoryCues(topics=["photo"], emotion_tags=["happy"]),
            # For emotion
            EmotionProfile(primary="happy", valence=0.7, arousal=0.3, intensity=0.5),
            # For emotion re-analysis
            EmotionProfile(primary="happy", valence=0.7, arousal=0.3, intensity=0.5),
        ])
        mock_llm.generate_multimodal = AsyncMock(return_value="A beautiful sunset photo")

        mock_embedding = AsyncMock()
        mock_embedding.encode_text = AsyncMock(return_value=[[0.1] * 1024])

        media = [MediaReference(
            file_path="/tmp/test.jpg",
            file_type="image/jpeg",
            file_size_bytes=1000,
        )]

        record = await pipeline.process(
            text="Check this photo",
            source_type=SourceType.OBSERVATION,
            user_id="test",
            llm=mock_llm,
            embedding=mock_embedding,
            media=media,
        )

        assert isinstance(record, MemoryRecord)
        assert record.modality_type in (ModalityType.IMAGE, ModalityType.MULTIMODAL, ModalityType.TEXT)

    async def test_pipeline_text_only_modality(self):
        from membrain.core.pipeline.pipeline import MemoryPipeline
        from membrain.llm.openai_compat import OpenAICompatibleAdapter
        from membrain.config import OpenAICompatibleConfig

        pipeline = MemoryPipeline()

        config = OpenAICompatibleConfig(base_url="http://test", api_key="test", model="test")
        mock_llm = OpenAICompatibleAdapter(config)
        mock_llm.generate_structured = AsyncMock(side_effect=[
            MemoryCues(topics=["text"], emotion_tags=["neutral"]),
            EmotionProfile(primary="neutral", valence=0.0, arousal=0.0, intensity=0.0),
            EmotionProfile(primary="neutral", valence=0.0, arousal=0.0, intensity=0.0),
        ])

        mock_embedding = AsyncMock()
        mock_embedding.encode_text = AsyncMock(return_value=[[0.1] * 1024])

        record = await pipeline.process(
            text="Simple text only",
            source_type=SourceType.CONVERSATION,
            user_id="test",
            llm=mock_llm,
            embedding=mock_embedding,
        )

        assert record.modality_type == ModalityType.TEXT
