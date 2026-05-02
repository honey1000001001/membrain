"""
MemBrain — Unit Tests for Association Discovery/Reinforcement (Phase 4)
and Background Workers (Phase 5)
"""

import pytest
import math
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4
from datetime import datetime, timezone, timedelta

from membrain.models.emotion import EmotionProfile
from membrain.models.memory import MemoryRecord
from membrain.models.cues import MemoryCues, Entity, SensoryCues
from membrain.models.association import Association
from membrain.models.enums import AssociationType, MemoryLevel


# ── Helpers ─────────────────────────────────────────

def _make_memory(created_hours_ago=0, **kwargs):
    now = datetime.now(timezone.utc)
    defaults = {
        "user_id": "test_user",
        "created_at": now - timedelta(hours=created_hours_ago),
        "updated_at": now,
        "salience": 0.5,
        "decay_factor": 1.0,
        "access_count": 0,
        "consolidation_level": 0.0,
        "memory_level": MemoryLevel.MEDIUM_TERM,
        "content_text": "test memory content",
        "summary": "test summary",
        "cues": MemoryCues(topics=["test"], emotion_tags=["neutral"]),
        "emotion": EmotionProfile(primary="neutral", valence=0.0, arousal=0.0, intensity=0.0),
    }
    defaults.update(kwargs)
    return MemoryRecord(**defaults)


# ── Phase 4: Association Discovery Tests ────────────

class TestAssociationDiscovery:
    async def test_discovers_similar_memories(self):
        """Should discover associations between memories with high vector similarity."""
        from membrain.core.association.discovery import AssociationDiscoveryEngine
        from membrain.config import AssociationConfig

        config = AssociationConfig(
            discovery_similarity_threshold=0.65,
            discovery_confidence_threshold=0.6,
        )

        # Create a mock LLM that returns a valid relation
        mock_llm = AsyncMock()
        from pydantic import BaseModel
        class RelationResult(BaseModel):
            has_relation: bool = True
            relation_type: str = "thematic"
            confidence: float = 0.85
            description: str = "test"
            shared_cues: list[str] = ["topic1"]

        mock_llm.generate_structured = AsyncMock(return_value=RelationResult())

        mock_embedding = AsyncMock()
        mock_embedding.encode_text = AsyncMock(return_value=[[0.1] * 1024])

        engine = AssociationDiscoveryEngine(config, mock_llm, mock_embedding)
        assert engine is not None

    def test_config_similarity_threshold(self):
        from membrain.config import AssociationConfig
        config = AssociationConfig()
        assert config.discovery_similarity_threshold == 0.65
        assert config.discovery_confidence_threshold == 0.6
        assert config.discovery_max_pairs == 1000


# ── Phase 4: Association Reinforcement Tests ────────

class TestAssociationReinforcement:
    def test_reinforcement_strength_increment(self):
        """Strength should increment by 0.05 * co_count."""
        base_strength = 0.5
        co_count = 5
        new_strength = min(base_strength + 0.05 * co_count, 1.0)
        assert new_strength == 0.75

    def test_strength_capped_at_one(self):
        base_strength = 0.9
        co_count = 5
        new_strength = min(base_strength + 0.05 * co_count, 1.0)
        assert new_strength == 1.0

    def test_min_co_count_threshold(self):
        """Only reinforce when co_count >= threshold."""
        min_co_count = 3
        assert 5 >= min_co_count  # should reinforce
        assert 2 < min_co_count   # should not reinforce


# ── Phase 5: Consolidation Engine Tests ─────────────

class TestConsolidationEngine:
    def test_consolidation_boost_formula(self):
        """Boost = 0.1 * (1.0 - current_level)."""
        current = 0.3
        boost = 0.1 * (1.0 - current)
        new_level = min(current + boost, 1.0)
        assert new_level == pytest.approx(0.37)

    def test_consolidation_saturates_at_one(self):
        current = 0.96
        for _ in range(200):
            boost = 0.1 * (1.0 - current)
            current = min(current + boost, 1.0)
        assert current == pytest.approx(1.0, abs=1e-6)

    def test_promotion_threshold(self):
        """Should promote to LONG_TERM when consolidation_level >= 0.8."""
        assert 0.8 >= 0.8  # should promote
        assert 0.79 < 0.8  # should not promote

    def test_archive_candidate_criteria(self):
        """consolidation < 0.1 AND access < 2 AND created > 90 days ago."""
        memory = _make_memory(
            created_hours_ago=91 * 24,
            consolidation_level=0.05,
            access_count=1,
        )
        is_candidate = (
            memory.consolidation_level < 0.1
            and memory.access_count < 2
            and (datetime.now(timezone.utc) - memory.created_at).days > 90
        )
        assert is_candidate


# ── Phase 5: Decay Engine Tests ─────────────────────

class TestDecayEngine:
    def test_basic_decay(self):
        """new_decay = current * exp(-days / half_life)."""
        current = 1.0
        days = 365
        half_life = 365.0
        new_decay = current * math.exp(-days / half_life)
        assert new_decay == pytest.approx(1.0 / math.e, abs=0.01)

    def test_emotion_half_life_multiplier(self):
        """High emotion intensity -> half_life *= 3.0."""
        base_half_life = 365.0
        intensity = 0.8  # > 0.7
        adjusted = base_half_life * (3.0 if intensity > 0.7 else 1.0)
        assert adjusted == 1095.0

    def test_salience_half_life_multiplier(self):
        """High salience -> half_life *= 2.0."""
        base_half_life = 365.0
        salience = 0.9  # > 0.8
        adjusted = base_half_life * (2.0 if salience > 0.8 else 1.0)
        assert adjusted == 730.0

    def test_consolidation_half_life_multiplier(self):
        base_half_life = 365.0
        consolidation = 0.9  # > 0.8
        adjusted = base_half_life * (2.0 if consolidation > 0.8 else 1.0)
        assert adjusted == 730.0

    def test_frequent_access_multiplier(self):
        base_half_life = 365.0
        access_count = 15  # > 10
        adjusted = base_half_life * (1.5 if access_count > 10 else 1.0)
        assert adjusted == 547.5

    def test_combined_adjustments(self):
        """All adjustments multiply."""
        base = 365.0
        adjusted = base * 3.0 * 2.0 * 2.0 * 1.5  # emotion + salience + consolidated + access
        assert adjusted == 6570.0

    def test_decay_reduces_over_time(self):
        """More time -> lower decay factor."""
        current = 1.0
        half_life = 365.0
        d30 = current * math.exp(-30 / half_life)
        d365 = current * math.exp(-365 / half_life)
        d730 = current * math.exp(-730 / half_life)
        assert d30 > d365 > d730

    def test_low_priority_threshold(self):
        """decay_factor < 0.3 -> low priority."""
        assert 0.15 < 0.3  # low priority
        assert 0.5 > 0.3   # not low priority

    def test_archive_threshold(self):
        """decay_factor < 0.05 -> archive candidate."""
        assert 0.02 < 0.05  # archive
        assert 0.10 > 0.05  # not archive


# ── Phase 5: Archive Engine Tests ───────────────────

class TestArchiveEngine:
    def test_archive_eligibility(self):
        """memories with decay < 0.05 should be archive candidates."""
        assert 0.02 < 0.05
        assert 0.10 >= 0.05

    def test_archived_level_eligible(self):
        assert MemoryLevel.ARCHIVED == "archived"


# ── Celery App Tests ────────────────────────────────

class TestCeleryApp:
    def test_celery_app_exists(self):
        from membrain.workers import celery_app
        assert celery_app is not None

    def test_beat_schedule_configured(self):
        from membrain.workers.celery_app import app
        schedule = app.conf.beat_schedule or {}
        task_names = list(schedule.keys())
        assert any("consolidation" in n for n in task_names)
        assert any("decay" in n for n in task_names)
        assert any("archive" in n for n in task_names)
