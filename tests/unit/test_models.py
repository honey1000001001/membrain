"""
MemBrain — Unit Tests for Data Models

Tests all Pydantic models: creation, validation, serialization.
"""

import pytest
from uuid import UUID
from datetime import datetime, timezone

from membrain.models.enums import (
    SourceType,
    ModalityType,
    MemoryLevel,
    AssociationType,
)
from membrain.models.emotion import EmotionProfile
from membrain.models.cues import Entity, SensoryCues, MemoryCues
from membrain.models.memory import (
    MediaReference,
    EmbeddingSet,
    MemoryRecord,
)
from membrain.models.association import Association
from membrain.models.retrieval import RetrievalQuery, ScoredMemory, RetrievalResult


# ── Enum tests ──────────────────────────────────────

class TestEnums:
    def test_source_types(self):
        assert SourceType.CONVERSATION == "conversation"
        assert SourceType.OBSERVATION == "observation"
        assert SourceType.REFLECTION == "reflection"
        assert SourceType.USER_INPUT == "user_input"
        assert SourceType.EXTERNAL == "external"

    def test_modality_types(self):
        assert ModalityType.TEXT == "text"
        assert ModalityType.IMAGE == "image"
        assert ModalityType.AUDIO == "audio"
        assert ModalityType.VIDEO == "video"
        assert ModalityType.MULTIMODAL == "multimodal"

    def test_memory_levels(self):
        assert MemoryLevel.SHORT_TERM == "short_term"
        assert MemoryLevel.MEDIUM_TERM == "medium_term"
        assert MemoryLevel.LONG_TERM == "long_term"
        assert MemoryLevel.ARCHIVED == "archived"

    def test_association_types(self):
        assert len(AssociationType) == 8
        assert AssociationType.TEMPORAL == "temporal"
        assert AssociationType.EMOTIONAL == "emotional"


# ── EmotionProfile tests ────────────────────────────

class TestEmotionProfile:
    def test_defaults(self):
        ep = EmotionProfile()
        assert ep.primary == "neutral"
        assert ep.secondary is None
        assert ep.valence == 0.0
        assert ep.arousal == 0.0
        assert ep.intensity == 0.0
        assert ep.emotion_vector == [0.0, 0.0]

    def test_custom_values(self):
        ep = EmotionProfile(
            primary="快乐",
            secondary="兴奋",
            valence=0.9,
            arousal=0.8,
            intensity=0.85,
        )
        assert ep.primary == "快乐"
        assert ep.valence == 0.9

    def test_valence_range(self):
        ep = EmotionProfile(valence=-1.0)
        assert ep.valence == -1.0
        ep = EmotionProfile(valence=1.0)
        assert ep.valence == 1.0

    def test_valence_out_of_range(self):
        with pytest.raises(Exception):
            EmotionProfile(valence=-1.1)
        with pytest.raises(Exception):
            EmotionProfile(valence=1.1)

    def test_arousal_range(self):
        ep = EmotionProfile(arousal=0.0)
        assert ep.arousal == 0.0
        ep = EmotionProfile(arousal=1.0)
        assert ep.arousal == 1.0

    def test_intensity_out_of_range(self):
        with pytest.raises(Exception):
            EmotionProfile(intensity=1.5)

    def test_serialization(self):
        ep = EmotionProfile(primary="怀旧", valence=0.1, arousal=0.3, intensity=0.7)
        data = ep.model_dump()
        assert data["primary"] == "怀旧"
        assert data["valence"] == 0.1
        # Roundtrip
        ep2 = EmotionProfile.model_validate(data)
        assert ep2 == ep


# ── Entity tests ────────────────────────────────────

class TestEntity:
    def test_defaults(self):
        e = Entity(name="星巴克")
        assert e.name == "星巴克"
        assert e.entity_type == "其他"
        assert e.confidence == 1.0

    def test_custom(self):
        e = Entity(name="星巴克", entity_type="地点", confidence=0.9)
        assert e.entity_type == "地点"
        assert e.confidence == 0.9

    def test_confidence_range(self):
        e = Entity(name="test", confidence=0.0)
        assert e.confidence == 0.0
        e = Entity(name="test", confidence=1.0)
        assert e.confidence == 1.0
        with pytest.raises(Exception):
            Entity(name="test", confidence=1.5)


# ── SensoryCues tests ───────────────────────────────

class TestSensoryCues:
    def test_defaults(self):
        sc = SensoryCues()
        assert sc.visual == []
        assert sc.auditory == []
        assert sc.olfactory == []
        assert sc.tactile == []
        assert sc.mood_visual is None
        assert sc.dominant_colors == []

    def test_custom(self):
        sc = SensoryCues(
            visual=["暖色调"],
            auditory=["雨声"],
            olfactory=["咖啡香"],
            mood_visual="暖色调, 低饱和度",
        )
        assert len(sc.visual) == 1
        assert len(sc.olfactory) == 1


# ── MemoryCues tests ────────────────────────────────

class TestMemoryCues:
    def test_defaults(self):
        mc = MemoryCues()
        assert mc.topics == []
        assert mc.entities == []
        assert mc.scene is None
        assert isinstance(mc.sensory, SensoryCues)
        assert mc.emotion_tags == []
        assert mc.cause is None
        assert mc.consequence is None
        assert mc.temporal_marker is None

    def test_custom(self, sample_cues):
        assert len(sample_cues.topics) == 5
        assert len(sample_cues.entities) == 2
        assert sample_cues.scene == "雨天独处咖啡馆"
        assert sample_cues.cause == "下雨天无法外出"

    def test_serialization(self, sample_cues):
        data = sample_cues.model_dump()
        mc2 = MemoryCues.model_validate(data)
        assert mc2.topics == sample_cues.topics


# ── EmbeddingSet tests ──────────────────────────────

class TestEmbeddingSet:
    def test_defaults(self):
        es = EmbeddingSet()
        assert es.text is None
        assert es.visual is None
        assert es.audio is None
        assert es.fused == []
        assert es.qdrant_point_id is None

    def test_with_vectors(self):
        es = EmbeddingSet(
            text=[0.1] * 1024,
            fused=[0.2] * 1024,
        )
        assert len(es.text) == 1024
        assert len(es.fused) == 1024


# ── MediaReference tests ────────────────────────────

class TestMediaReference:
    def test_defaults(self):
        mr = MediaReference()
        assert mr.file_path == ""
        assert mr.file_type == ""
        assert mr.file_size_bytes == 0
        assert mr.thumbnail_path is None
        assert mr.duration_seconds is None

    def test_custom(self):
        mr = MediaReference(
            file_path="/data/media/photo.jpg",
            file_type="image/jpeg",
            file_size_bytes=102400,
            description="咖啡馆照片",
        )
        assert mr.file_path == "/data/media/photo.jpg"
        assert mr.description == "咖啡馆照片"


# ── MemoryRecord tests ──────────────────────────────

class TestMemoryRecord:
    def test_defaults(self):
        mr = MemoryRecord()
        assert mr.user_id == "default"
        assert mr.source_type == SourceType.CONVERSATION
        assert mr.modality_type == ModalityType.TEXT
        assert mr.memory_level == MemoryLevel.MEDIUM_TERM
        assert mr.salience == 0.5
        assert mr.consolidation_level == 0.0
        assert mr.access_count == 0
        assert mr.decay_factor == 1.0
        assert mr.is_encrypted is False

    def test_custom(self, sample_memory):
        assert sample_memory.user_id == "test_user"
        assert sample_memory.source_type == SourceType.CONVERSATION
        assert sample_memory.salience == 0.75
        assert sample_memory.emotion.primary == "怀旧"
        assert len(sample_memory.cues.topics) == 5

    def test_salience_range(self):
        mr = MemoryRecord(salience=0.0)
        assert mr.salience == 0.0
        mr = MemoryRecord(salience=1.0)
        assert mr.salience == 1.0
        with pytest.raises(Exception):
            MemoryRecord(salience=1.5)
        with pytest.raises(Exception):
            MemoryRecord(salience=-0.1)

    def test_serialization(self, sample_memory):
        data = sample_memory.model_dump()
        assert data["user_id"] == "test_user"
        assert data["emotion"]["primary"] == "怀旧"
        # Roundtrip
        mr2 = MemoryRecord.model_validate(data)
        assert mr2.user_id == sample_memory.user_id
        assert mr2.emotion.primary == sample_memory.emotion.primary

    def test_json_roundtrip(self, sample_memory):
        json_str = sample_memory.model_dump_json()
        mr2 = MemoryRecord.model_validate_json(json_str)
        assert mr2.memory_id == sample_memory.memory_id


# ── Association tests ───────────────────────────────

class TestAssociation:
    def test_defaults(self):
        a = Association(
            source_memory_id=UUID("12345678-1234-5678-1234-567812345678"),
            target_memory_id=UUID("87654321-4321-8765-4321-876543210987"),
            association_type=AssociationType.TEMPORAL,
        )
        assert a.strength == 0.5
        assert a.shared_cues == []
        assert a.reinforcement_count == 0

    def test_custom(self, sample_association):
        assert sample_association.strength == 0.85
        assert sample_association.association_type == AssociationType.ENTITY_SHARED
        assert "星巴克" in sample_association.shared_cues

    def test_strength_range(self):
        a = Association(
            source_memory_id=UUID("12345678-1234-5678-1234-567812345678"),
            target_memory_id=UUID("87654321-4321-8765-4321-876543210987"),
            association_type=AssociationType.THEMATIC,
            strength=0.0,
        )
        assert a.strength == 0.0
        with pytest.raises(Exception):
            Association(
                source_memory_id=UUID("12345678-1234-5678-1234-567812345678"),
                target_memory_id=UUID("87654321-4321-8765-4321-876543210987"),
                association_type=AssociationType.THEMATIC,
                strength=1.5,
            )


# ── RetrievalQuery tests ────────────────────────────

class TestRetrievalQuery:
    def test_defaults(self):
        rq = RetrievalQuery()
        assert rq.text is None
        assert rq.top_k == 5
        assert rq.min_salience == 0.0
        assert rq.include_archived is False

    def test_custom(self, sample_retrieval_query):
        assert sample_retrieval_query.text == "看到一张下雨的照片"
        assert sample_retrieval_query.top_k == 5

    def test_top_k_range(self):
        rq = RetrievalQuery(top_k=1)
        assert rq.top_k == 1
        rq = RetrievalQuery(top_k=50)
        assert rq.top_k == 50
        with pytest.raises(Exception):
            RetrievalQuery(top_k=0)
        with pytest.raises(Exception):
            RetrievalQuery(top_k=51)


# ── ScoredMemory tests ──────────────────────────────

class TestScoredMemory:
    def test_defaults(self, sample_memory):
        sm = ScoredMemory(memory=sample_memory)
        assert sm.final_score == 0.0
        assert sm.semantic_score == 0.0
        assert sm.retrieval_path == []

    def test_custom(self, sample_memory):
        sm = ScoredMemory(
            memory=sample_memory,
            final_score=0.87,
            semantic_score=0.82,
            cue_score=0.91,
            retrieval_path=["semantic:fused=0.82"],
        )
        assert sm.final_score == 0.87


# ── RetrievalResult tests ───────────────────────────

class TestRetrievalResult:
    def test_defaults(self):
        rr = RetrievalResult()
        assert rr.results == []
        assert rr.total_candidates == 0
        assert rr.retrieval_time_ms == 0.0
        assert rr.channels_used == []
