"""
MemBrain — Salience Scoring Pipeline Module

Rule-based salience scorer (no LLM required). Computes a [0, 1] salience
score from emotion intensity, content richness, media presence, and
extreme emotion bonuses.

Formula (from planning doc section 6.2 M1.5):
    base_score = 0.3
    + emotion.intensity * 0.3
    + 内容丰富度加分 (entities, cause/consequence, topics 数量)
    + 媒体加分 (has_media: +0.1)
    + 极端情绪加分 (|valence| > 0.7: +0.1, arousal > 0.7: +0.05)
    → clamp(base_score, 0.0, 1.0)
"""

from __future__ import annotations

import structlog

from membrain.models.cues import MemoryCues
from membrain.models.emotion import EmotionProfile

logger = structlog.get_logger()


def compute_salience(
    emotion: EmotionProfile,
    cues: MemoryCues,
    content_length: int,
    has_media: bool,
) -> float:
    """
    Compute a salience score for a memory based on its features.

    Parameters
    ----------
    emotion : EmotionProfile
        The emotion profile from the emotion analysis step.
    cues : MemoryCues
        The extracted cues (used for richness assessment).
    content_length : int
        Length of the text content in characters.
    has_media : bool
        Whether the memory includes media attachments.

    Returns
    -------
    float
        Salience score clamped to [0.0, 1.0].
    """
    # Base score
    base = 0.3

    # Emotion intensity contribution (0 to 0.3)
    emotion_bonus = emotion.intensity * 0.3

    # Content richness from cue diversity
    content_richness = 0.0
    if cues:
        cue_count = (
            len(cues.topics)
            + len(cues.entities)
            + (1 if cues.scene else 0)
            + len(cues.emotion_tags)
            + (1 if cues.cause else 0)
            + (1 if cues.consequence else 0)
            + len(cues.sensory.visual)
            + len(cues.sensory.auditory)
            + len(cues.sensory.olfactory)
            + len(cues.sensory.tactile)
        )
        # Up to 0.15 bonus for rich cues (saturates at 15+ cue items)
        content_richness = min(0.15, cue_count / 15 * 0.15)

    # Media bonus
    media_bonus = 0.1 if has_media else 0.0

    # Extreme emotion bonuses (from planning doc)
    extreme_emotion_bonus = 0.0
    if abs(emotion.valence) > 0.7:
        extreme_emotion_bonus += 0.1
    if emotion.arousal > 0.7:
        extreme_emotion_bonus += 0.05

    # Sum and clamp
    score = base + emotion_bonus + content_richness + media_bonus + extreme_emotion_bonus
    score = max(0.0, min(1.0, score))

    logger.debug(
        "Salience computed",
        base=base,
        emotion_bonus=round(emotion_bonus, 3),
        content_richness=round(content_richness, 3),
        media_bonus=media_bonus,
        extreme_emotion_bonus=round(extreme_emotion_bonus, 3),
        score=round(score, 3),
    )

    return score
