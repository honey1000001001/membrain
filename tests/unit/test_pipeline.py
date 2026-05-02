"""Phase 2 unit tests — salience, fusion, cue extraction, emotion, pipeline, association."""

import pytest
import math
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4
from datetime import datetime, timezone

from membrain.models.emotion import EmotionProfile
from membrain.models.cues import MemoryCues, Entity, SensoryCues
from membrain.models.memory import MemoryRecord
from membrain.models.enums import SourceType, ModalityType, AssociationType


# ── Salience Tests ─────────────────────────────────

class TestSalienceScorer:
    def test_basic_salience(self):
        from membrain.core.pipeline.salience import compute_salience
        ep = EmotionProfile(primary="neutral", intensity=0.0)
        cues = MemoryCues()
        s = compute_salience(ep, cues, content_length=50, has_media=False)
        assert 0.0 <= s <= 1.0
        assert s >= 0.3  # base score

    def test_high_emotion_increases_salience(self):
        from membrain.core.pipeline.salience import compute_salience
        low = EmotionProfile(primary="calm", intensity=0.1)
        high = EmotionProfile(primary="怀旧", intensity=0.9, valence=0.8, arousal=0.7)
        cues = MemoryCues()
        s_low = compute_salience(low, cues, 100, False)
        s_high = compute_salience(high, cues, 100, False)
        assert s_high > s_low

    def test_rich_cues_increase_salience(self):
        from membrain.core.pipeline.salience import compute_salience
        ep = EmotionProfile(primary="neutral", intensity=0.3)
        sparse = MemoryCues(topics=["a"])
        rich = MemoryCues(
            topics=["a", "b", "c", "d", "e"],
            entities=[Entity(name="x", entity_type="地点")],
            scene="a scene",
            cause="a cause",
            consequence="a consequence",
        )
        s_sparse = compute_salience(ep, sparse, 100, False)
        s_rich = compute_salience(ep, rich, 100, False)
        assert s_rich > s_sparse

    def test_media_bonus(self):
        from membrain.core.pipeline.salience import compute_salience
        ep = EmotionProfile(primary="neutral", intensity=0.3)
        cues = MemoryCues()
        s_no_media = compute_salience(ep, cues, 100, False)
        s_media = compute_salience(ep, cues, 100, True)
        assert s_media > s_no_media

    def test_clamping(self):
        from membrain.core.pipeline.salience import compute_salience
        ep = EmotionProfile(primary="extreme", intensity=1.0, valence=1.0, arousal=1.0)
        cues = MemoryCues(
            topics=[f"topic_{i}" for i in range(20)],
            entities=[Entity(name=f"e{i}") for i in range(10)],
            scene="x" * 200,
            cause="y",
            consequence="z",
        )
        s = compute_salience(ep, cues, 10000, True)
        assert s <= 1.0


# ── Fusion Tests ───────────────────────────────────

class TestFusion:
    def test_text_only(self):
        from membrain.core.pipeline.fusion import fuse_embeddings
        text = [1.0] * 10
        fused = fuse_embeddings({"text": text})
        norm = math.sqrt(sum(x*x for x in fused))
        assert abs(norm - 1.0) < 1e-6

    def test_two_modalities(self):
        from membrain.core.pipeline.fusion import fuse_embeddings
        text = [1.0] * 10
        visual = [0.5] * 10
        fused = fuse_embeddings({"text": text, "visual": visual})
        assert len(fused) == 10
        norm = math.sqrt(sum(x*x for x in fused))
        assert abs(norm - 1.0) < 1e-6

    def test_empty(self):
        from membrain.core.pipeline.fusion import fuse_embeddings
        fused = fuse_embeddings({})
        assert fused == []

    def test_custom_weights(self):
        from membrain.core.pipeline.fusion import fuse_embeddings
        text = [1.0] * 4
        visual = [0.0] * 4
        fused_heavy_text = fuse_embeddings({"text": text, "visual": visual}, {"text": 1.0, "visual": 0.0})
        assert all(v > 0 for v in fused_heavy_text)


# ── Strength Tests ─────────────────────────────────

class TestAssociationStrength:
    def test_cosine_identical(self):
        from membrain.core.association.strength import cosine_similarity
        assert abs(cosine_similarity([1,0,0], [1,0,0]) - 1.0) < 1e-6

    def test_cosine_orthogonal(self):
        from membrain.core.association.strength import cosine_similarity
        assert abs(cosine_similarity([1,0,0], [0,1,0])) < 1e-6

    def test_cosine_opposite(self):
        from membrain.core.association.strength import cosine_similarity
        assert abs(cosine_similarity([1,0,0], [-1,0,0]) - (-1.0)) < 1e-6

    def test_cosine_empty(self):
        from membrain.core.association.strength import cosine_similarity
        assert cosine_similarity([], []) == 0.0

    def test_temporal_strength(self):
        from membrain.core.association.strength import temporal_strength
        t1 = datetime(2026, 1, 1, 12, 0, 0)
        t2 = datetime(2026, 1, 1, 12, 30, 0)
        s = temporal_strength(t1, t2, window_minutes=60)
        assert s == pytest.approx(0.5, abs=0.01)

    def test_temporal_outside_window(self):
        from membrain.core.association.strength import temporal_strength
        t1 = datetime(2026, 1, 1, 12, 0, 0)
        t2 = datetime(2026, 1, 1, 14, 0, 0)
        s = temporal_strength(t1, t2, window_minutes=60)
        assert s == 0.0


# ── Cue Extractor Tests (with mock LLM) ───────────

class TestCueExtractor:
    @pytest.fixture
    def mock_llm(self):
        llm = AsyncMock()
        llm.generate_structured = AsyncMock(return_value=MemoryCues(
            topics=["下雨", "咖啡馆", "大学", "怀旧"],
            entities=[Entity(name="星巴克", entity_type="地点", confidence=0.9)],
            scene="雨天独处咖啡馆",
            sensory=SensoryCues(visual=["雨景"], auditory=["雨声"], olfactory=["咖啡香"]),
            emotion_tags=["怀旧", "独处"],
            cause="下雨天无法外出",
            consequence="回忆起大学时光",
        ))
        return llm

    async def test_extract_with_mock(self, mock_llm):
        from membrain.core.pipeline.cue_extractor import extract_cues
        cues = await extract_cues("今天下雨了，在咖啡馆想起大学时光", mock_llm)
        assert "下雨" in cues.topics
        assert len(cues.entities) >= 1
        assert cues.scene is not None

    async def test_extract_fallback_on_failure(self):
        from membrain.core.pipeline.cue_extractor import extract_cues
        fail_llm = AsyncMock()
        fail_llm.generate_structured = AsyncMock(side_effect=Exception("LLM down"))
        cues = await extract_cues("今天下雨了在咖啡馆想起大学时光", fail_llm)
        assert len(cues.topics) > 0  # fallback should produce some topics


# ── Emotion Analyzer Tests (with mock LLM) ────────

class TestEmotionAnalyzer:
    @pytest.fixture
    def mock_llm(self):
        llm = AsyncMock()
        llm.generate_structured = AsyncMock(return_value=EmotionProfile(
            primary="怀旧",
            secondary="略带伤感",
            valence=0.1,
            arousal=0.3,
            intensity=0.7,
        ))
        return llm

    async def test_analyze_with_mock(self, mock_llm):
        from membrain.core.pipeline.emotion import analyze_emotion
        emotion = await analyze_emotion("今天下雨了想起大学时光", ["怀旧"], mock_llm)
        assert emotion.primary == "怀旧"
        assert emotion.intensity == 0.7
        assert len(emotion.emotion_vector) == 2

    async def test_analyze_fallback(self):
        from membrain.core.pipeline.emotion import analyze_emotion
        fail_llm = AsyncMock()
        fail_llm.generate_structured = AsyncMock(side_effect=Exception("fail"))
        emotion = await analyze_emotion("text", [], fail_llm)
        assert emotion.primary == "neutral"


# ── Pipeline Tests ─────────────────────────────────

class TestMemoryPipeline:
    @pytest.fixture
    def mock_llm(self):
        llm = AsyncMock()
        llm.generate_structured = AsyncMock(side_effect=[
            MemoryCues(
                topics=["test"],
                entities=[],
                scene="test scene",
            ),
            EmotionProfile(primary="happy", valence=0.5, arousal=0.3, intensity=0.6),
            EmotionProfile(primary="happy", valence=0.5, arousal=0.3, intensity=0.6),
        ])
        return llm

    @pytest.fixture
    def mock_embedding(self):
        emb = AsyncMock()
        emb.encode_text = AsyncMock(return_value=[[0.1] * 1024])
        return emb

    async def test_pipeline_creates_record(self, mock_llm, mock_embedding):
        from membrain.core.pipeline.pipeline import MemoryPipeline
        pipeline = MemoryPipeline()
        record = await pipeline.process(
            text="今天下雨了，在咖啡馆想起大学时光",
            source_type=SourceType.CONVERSATION,
            user_id="test_user",
            llm=mock_llm,
            embedding=mock_embedding,
        )
        assert isinstance(record, MemoryRecord)
        assert record.user_id == "test_user"
        assert record.content_text is not None
        assert len(record.embeddings.fused) == 1024
        assert record.emotion.primary == "happy"
        assert len(record.cues.topics) > 0
        assert 0.0 <= record.salience <= 1.0
