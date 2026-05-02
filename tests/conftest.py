"""
MemBrain — Shared Test Fixtures
"""

import pytest
from uuid import UUID
from datetime import datetime, timezone

from membrain.models.enums import SourceType, ModalityType, MemoryLevel, AssociationType
from membrain.models.emotion import EmotionProfile
from membrain.models.cues import MemoryCues, Entity, SensoryCues
from membrain.models.memory import MemoryRecord, EmbeddingSet
from membrain.models.association import Association
from membrain.models.retrieval import RetrievalQuery, ScoredMemory, RetrievalResult
from membrain.config import Settings, load_settings


@pytest.fixture
def sample_emotion() -> EmotionProfile:
    return EmotionProfile(
        primary="怀旧",
        secondary="略带伤感",
        valence=0.1,
        arousal=0.3,
        intensity=0.7,
        emotion_vector=[0.1, 0.3],
    )


@pytest.fixture
def sample_cues() -> MemoryCues:
    return MemoryCues(
        topics=["下雨", "咖啡馆", "大学回忆", "怀旧", "独处"],
        entities=[
            Entity(name="星巴克", entity_type="地点", confidence=0.9),
            Entity(name="小明", entity_type="人物", confidence=0.8),
        ],
        scene="雨天独处咖啡馆",
        sensory=SensoryCues(
            visual=["雨景", "咖啡馆暖色灯光"],
            auditory=["雨声", "咖啡馆背景音乐"],
            olfactory=["咖啡香"],
            mood_visual="暖色调, 低饱和度",
        ),
        emotion_tags=["怀旧", "独处", "温暖"],
        cause="下雨天无法外出",
        consequence="回忆起大学时光",
        temporal_marker="2024年春天",
    )


@pytest.fixture
def sample_memory(sample_emotion, sample_cues) -> MemoryRecord:
    return MemoryRecord(
        memory_id=UUID("12345678-1234-5678-1234-567812345678"),
        user_id="test_user",
        source_type=SourceType.CONVERSATION,
        modality_type=ModalityType.TEXT,
        content_text="今天下雨了，我一个人坐在咖啡馆，突然想起以前的大学时光...",
        summary="雨天在咖啡馆回忆大学时光和老朋友",
        embeddings=EmbeddingSet(
            text=[0.1] * 1024,
            fused=[0.1] * 1024,
        ),
        cues=sample_cues,
        emotion=sample_emotion,
        salience=0.75,
        memory_level=MemoryLevel.MEDIUM_TERM,
        consolidation_level=0.3,
        access_count=5,
        decay_factor=0.92,
    )


@pytest.fixture
def sample_association() -> Association:
    return Association(
        source_memory_id=UUID("12345678-1234-5678-1234-567812345678"),
        target_memory_id=UUID("87654321-4321-8765-4321-876543210987"),
        association_type=AssociationType.ENTITY_SHARED,
        strength=0.85,
        shared_cues=["星巴克", "朋友"],
        description="两次都是在星巴克和朋友见面",
    )


@pytest.fixture
def sample_retrieval_query() -> RetrievalQuery:
    return RetrievalQuery(
        text="看到一张下雨的照片",
        top_k=5,
        min_salience=0.0,
    )
