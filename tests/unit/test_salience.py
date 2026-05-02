"""
MemBrain — Unit Tests for Salience Scorer

Tests compute_salience() — pure computation, no LLM or external services needed.
"""

import pytest

from membrain.core.pipeline.salience import compute_salience
from membrain.models.emotion import EmotionProfile
from membrain.models.cues import MemoryCues, Entity, SensoryCues


@pytest.mark.unit
class TestComputeSalience:
    """Tests for the salience scoring function."""

    def test_default_values(self):
        """Default emotion + empty cues + 50 chars -> base salience."""
        score = compute_salience(EmotionProfile(), MemoryCues(), 50, False)
        assert 0.0 <= score <= 1.0
        assert score >= 0.3  # base score

    def test_high_emotion_intensity_increases_salience(self):
        """Higher emotion intensity should produce higher salience."""
        low_emotion = EmotionProfile(intensity=0.1)
        high_emotion = EmotionProfile(intensity=1.0)

        low_score = compute_salience(low_emotion, MemoryCues(), 100, False)
        high_score = compute_salience(high_emotion, MemoryCues(), 100, False)
        assert high_score > low_score

    def test_rich_cues_topics_increase_salience(self):
        """More topics should increase content richness bonus."""
        emotion = EmotionProfile(intensity=0.3)
        sparse = MemoryCues(topics=["a"])
        rich = MemoryCues(topics=["a", "b", "c", "d", "e"])

        s_sparse = compute_salience(emotion, sparse, 100, False)
        s_rich = compute_salience(emotion, rich, 100, False)
        assert s_rich > s_sparse

    def test_rich_cues_entities_increase_salience(self):
        """Entities should increase content richness bonus."""
        emotion = EmotionProfile(intensity=0.3)
        no_entities = MemoryCues()
        with_entities = MemoryCues(
            entities=[Entity(name="星巴克", entity_type="地点"), Entity(name="小明", entity_type="人物")]
        )

        s_no = compute_salience(emotion, no_entities, 100, False)
        s_yes = compute_salience(emotion, with_entities, 100, False)
        assert s_yes > s_no

    def test_scene_increases_salience(self):
        """Having a scene description should increase salience."""
        emotion = EmotionProfile(intensity=0.3)
        no_scene = MemoryCues()
        with_scene = MemoryCues(scene="雨天独处咖啡馆")

        s_no = compute_salience(emotion, no_scene, 100, False)
        s_yes = compute_salience(emotion, with_scene, 100, False)
        assert s_yes > s_no

    def test_sensory_richness_increases_salience(self):
        """Sensory cues should increase salience."""
        emotion = EmotionProfile(intensity=0.3)
        no_sensory = MemoryCues()
        with_sensory = MemoryCues(
            sensory=SensoryCues(visual=["雨景"], auditory=["雨声"], olfactory=["咖啡香"])
        )

        s_no = compute_salience(emotion, no_sensory, 100, False)
        s_yes = compute_salience(emotion, with_sensory, 100, False)
        assert s_yes > s_no

    def test_media_bonus(self):
        """Having media should add a bonus."""
        emotion = EmotionProfile(intensity=0.3)
        cues = MemoryCues()

        s_no_media = compute_salience(emotion, cues, 100, False)
        s_media = compute_salience(emotion, cues, 100, True)
        assert s_media > s_no_media
        assert s_media - s_no_media == pytest.approx(0.1, abs=0.01)

    def test_extreme_valence_bonus(self):
        """Extreme valence (|valence| > 0.7) should add bonus."""
        emotion = EmotionProfile(intensity=0.3)
        extreme = EmotionProfile(intensity=0.3, valence=0.9)

        s_normal = compute_salience(emotion, MemoryCues(), 100, False)
        s_extreme = compute_salience(extreme, MemoryCues(), 100, False)
        assert s_extreme > s_normal

    def test_high_arousal_bonus(self):
        """High arousal (> 0.7) should add bonus."""
        emotion = EmotionProfile(intensity=0.3)
        high_arousal = EmotionProfile(intensity=0.3, arousal=0.8)

        s_normal = compute_salience(emotion, MemoryCues(), 100, False)
        s_high = compute_salience(high_arousal, MemoryCues(), 100, False)
        assert s_high > s_normal

    def test_clamping_to_one(self):
        """Score should never exceed 1.0."""
        emotion = EmotionProfile(intensity=1.0, valence=1.0, arousal=1.0)
        rich_cues = MemoryCues(
            topics=[f"t{i}" for i in range(20)],
            entities=[Entity(name=f"e{i}") for i in range(10)],
            scene="x" * 200,
            cause="c",
            consequence="c",
            sensory=SensoryCues(visual=["v"], auditory=["a"], olfactory=["o"]),
        )
        score = compute_salience(emotion, rich_cues, 10000, True)
        assert score <= 1.0

    def test_clamping_to_zero(self):
        """Score should never go below 0.0."""
        emotion = EmotionProfile(intensity=0.0, valence=0.0, arousal=0.0)
        score = compute_salience(emotion, MemoryCues(), 0, False)
        assert score >= 0.0

    def test_cause_consequence_bonus(self):
        """Having cause/consequence should increase salience."""
        emotion = EmotionProfile(intensity=0.3)
        plain = MemoryCues()
        with_cause = MemoryCues(cause="下雨天", consequence="回忆大学时光")

        s_plain = compute_salience(emotion, plain, 100, False)
        s_cause = compute_salience(emotion, with_cause, 100, False)
        assert s_cause > s_plain

    def test_all_factors_combined(self):
        """All factors at maximum should give highest salience."""
        emotion = EmotionProfile(intensity=1.0, valence=1.0, arousal=1.0)
        cues = MemoryCues(
            topics=[f"t{i}" for i in range(10)],
            entities=[Entity(name=f"e{i}") for i in range(5)],
            scene="a rich scene",
            cause="a cause",
            consequence="a consequence",
        )
        max_score = compute_salience(emotion, cues, 5000, True)
        min_score = compute_salience(
            EmotionProfile(intensity=0.0), MemoryCues(), 10, False
        )
        assert max_score > min_score
        assert max_score <= 1.0
