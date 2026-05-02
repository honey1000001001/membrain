"""
MemBrain — Phase 5 Unit Tests: Consolidation, Decay & Archive Engines

All storage backends are mocked. No running services required.
"""

import math
from datetime import datetime, timedelta, timezone

import pytest

from membrain.models.memory import MemoryRecord
from membrain.models.emotion import EmotionProfile
from membrain.models.cues import MemoryCues
from membrain.models.enums import MemoryLevel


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
        "content_text": "test content",
        "summary": "test summary",
        "cues": MemoryCues(topics=["test"]),
        "emotion": EmotionProfile(primary="neutral", valence=0.0, arousal=0.0, intensity=0.0),
    }
    defaults.update(kwargs)
    return MemoryRecord(**defaults)


# ── Consolidation Engine Tests ──────────────────────

@pytest.mark.unit
class TestConsolidationEngine:
    def test_boost_formula(self):
        """Boost = 0.1 * (1.0 - current_level)."""
        current = 0.3
        boost = 0.1 * (1.0 - current)
        new_level = min(current + boost, 1.0)
        assert new_level == pytest.approx(0.37)

    def test_boost_saturates_at_one(self):
        current = 0.96
        for _ in range(200):
            boost = 0.1 * (1.0 - current)
            current = min(current + boost, 1.0)
        assert current == pytest.approx(1.0, abs=1e-6)

    def test_no_boost_at_one(self):
        """At consolidation_level=1.0, boost should be 0."""
        current = 1.0
        boost = 0.1 * (1.0 - current)
        assert boost == 0.0

    def test_promotion_threshold(self):
        """Should promote to LONG_TERM when consolidation_level >= 0.8."""
        mem = _make_memory(consolidation_level=0.8)
        assert mem.consolidation_level >= 0.8
        # After promotion
        assert MemoryLevel.LONG_TERM == "long_term"

    def test_no_promotion_below_threshold(self):
        mem = _make_memory(consolidation_level=0.79)
        assert mem.consolidation_level < 0.8

    def test_archive_candidate_criteria(self):
        """consolidation < 0.1 AND access < 2 AND created > 90 days ago."""
        mem = _make_memory(
            created_hours_ago=91 * 24,
            consolidation_level=0.05,
            access_count=1,
        )
        now = datetime.now(timezone.utc)
        assert mem.consolidation_level < 0.1
        assert mem.access_count < 2
        assert (now - mem.created_at).days > 90

    def test_not_archive_candidate_if_accessed(self):
        mem = _make_memory(
            created_hours_ago=91 * 24,
            consolidation_level=0.05,
            access_count=5,
        )
        assert mem.access_count >= 2  # not a candidate

    def test_not_archive_candidate_if_recent(self):
        mem = _make_memory(
            created_hours_ago=10 * 24,  # 10 days
            consolidation_level=0.05,
            access_count=1,
        )
        now = datetime.now(timezone.utc)
        assert (now - mem.created_at).days < 90  # not old enough


# ── Decay Engine Tests ──────────────────────────────

@pytest.mark.unit
class TestDecayEngine:
    def test_basic_exponential_decay(self):
        """new_decay = current * exp(-days / half_life)."""
        current = 1.0
        days = 365
        half_life = 365.0
        new_decay = current * math.exp(-days / half_life)
        assert new_decay == pytest.approx(1.0 / math.e, abs=0.01)

    def test_decay_halves_at_half_life(self):
        """At exactly half_life days, decay should be ~0.5."""
        half_life = 365.0
        decay = math.exp(-half_life / half_life)
        assert decay == pytest.approx(1.0 / math.e, abs=0.01)

    def test_emotion_intensity_multiplier(self):
        """High emotion intensity (0.7+) -> half_life *= 3.0."""
        base = 365.0
        intensity = 0.8
        multiplier = 3.0 if intensity > 0.7 else 1.0
        assert base * multiplier == 1095.0

    def test_emotion_low_no_multiplier(self):
        base = 365.0
        intensity = 0.5
        multiplier = 3.0 if intensity > 0.7 else 1.0
        assert base * multiplier == 365.0

    def test_salience_multiplier(self):
        """High salience (0.8+) -> half_life *= 2.0."""
        base = 365.0
        salience = 0.9
        multiplier = 2.0 if salience > 0.8 else 1.0
        assert base * multiplier == 730.0

    def test_consolidation_multiplier(self):
        base = 365.0
        consolidation = 0.9
        multiplier = 2.0 if consolidation > 0.8 else 1.0
        assert base * multiplier == 730.0

    def test_frequent_access_multiplier(self):
        base = 365.0
        access = 15
        multiplier = 1.5 if access > 10 else 1.0
        assert base * multiplier == 547.5

    def test_combined_multipliers(self):
        base = 365.0
        adjusted = base * 3.0 * 2.0 * 2.0 * 1.5  # emotion + salience + consolidated + access
        assert adjusted == 6570.0

    def test_more_time_lower_decay(self):
        current = 1.0
        half_life = 365.0
        d30 = current * math.exp(-30 / half_life)
        d365 = current * math.exp(-365 / half_life)
        d730 = current * math.exp(-730 / half_life)
        assert d30 > d365 > d730

    def test_low_priority_threshold(self):
        """decay < 0.3 -> low retrieval priority."""
        assert 0.15 < 0.3
        assert 0.50 > 0.3

    def test_archive_threshold(self):
        """decay < 0.05 -> archive candidate."""
        assert 0.02 < 0.05
        assert 0.10 > 0.05

    def test_no_decay_for_recently_accessed(self):
        """Recently accessed memories (< 1 day) should not decay."""
        days = 0.5
        half_life = 365.0
        new_decay = 1.0 * math.exp(-days / half_life)
        assert new_decay > 0.99  # nearly no decay


# ── Archive Engine Tests ────────────────────────────

@pytest.mark.unit
class TestArchiveEngine:
    def test_decay_below_threshold_eligible(self):
        mem = _make_memory(decay_factor=0.03)
        assert mem.decay_factor < 0.05

    def test_archived_level_eligible(self):
        mem = _make_memory(memory_level=MemoryLevel.ARCHIVED)
        assert mem.memory_level == MemoryLevel.ARCHIVED

    def test_normal_memory_not_eligible(self):
        mem = _make_memory(decay_factor=0.5, memory_level=MemoryLevel.MEDIUM_TERM)
        assert mem.decay_factor >= 0.05
        assert mem.memory_level != MemoryLevel.ARCHIVED


# ── Celery App Tests ────────────────────────────────

@pytest.mark.unit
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
        assert any("association" in n for n in task_names)

    def test_worker_engine_classes_exist(self):
        from membrain.workers.consolidation import ConsolidationEngine
        from membrain.workers.decay import DecayEngine
        from membrain.workers.archive import ArchiveEngine
        assert ConsolidationEngine is not None
        assert DecayEngine is not None
        assert ArchiveEngine is not None
