"""
MemBrain — Emotion Analysis Pipeline Module

Analyzes the emotional content of text using LLM structured output.
Produces an EmotionProfile with primary/secondary emotions,
valence, arousal, and intensity scores.

Prompt template follows Appendix B from the planning doc.
"""

from __future__ import annotations

import structlog

from membrain.llm.base import LLMAdapter
from membrain.models.emotion import EmotionProfile

logger = structlog.get_logger()

# ──────────────────────────────────────────────
# Appendix B: Emotion Analysis Prompt (Chinese, optimized for MiMo)
# ──────────────────────────────────────────────

EMOTION_ANALYSIS_SYSTEM_PROMPT = """你是一个情绪分析助手。请分析以下内容的情绪状态。

只输出JSON，不要输出任何其他内容。不要用markdown代码块包裹。"""

EMOTION_ANALYSIS_USER_TEMPLATE = """分析以下文本的情绪。

【文本】
{text}
情绪线索: {emotion_tags}

请以严格的 JSON 格式输出:
{{
  "primary": "主情绪 (快乐/悲伤/愤怒/恐惧/惊讶/厌恶/信任/期待/怀旧/焦虑/平静/感激/敬畏/尴尬)",
  "secondary": "次情绪或null",
  "valence": -1.0到1.0之间的浮点数,
  "arousal": 0.0到1.0之间的浮点数,
  "intensity": 0.0到1.0之间的浮点数
}}"""


# Default neutral profile for fallback
_NEUTRAL_PROFILE = EmotionProfile(
    primary="neutral",
    secondary=None,
    valence=0.0,
    arousal=0.0,
    intensity=0.0,
    emotion_vector=[0.0, 0.0],
)


async def analyze_emotion(
    text: str,
    emotion_tags: list[str] | None,
    llm_adapter: LLMAdapter,
) -> EmotionProfile:
    """
    Analyze the emotional content of text using LLM structured output.

    Parameters
    ----------
    text : str
        The text content to analyze.
    emotion_tags : list[str] | None
        Pre-extracted emotion tags (from cue extraction) used as hints.
    llm_adapter : LLMAdapter
        The LLM adapter to use for structured extraction.

    Returns
    -------
    EmotionProfile
        The emotion profile. On failure, returns a neutral default profile.
    """
    if not text or not text.strip():
        logger.debug("Empty text, returning neutral emotion profile")
        return _NEUTRAL_PROFILE.model_copy()

    tags_str = ", ".join(emotion_tags) if emotion_tags else "无"

    try:
        user_prompt = EMOTION_ANALYSIS_USER_TEMPLATE.format(
            text=text,
            emotion_tags=tags_str,
        )
        result = await llm_adapter.generate_structured(
            prompt=user_prompt,
            schema=EmotionProfile,
            system_prompt=EMOTION_ANALYSIS_SYSTEM_PROMPT,
            temperature=0.1,
            max_retries=2,
        )

        if isinstance(result, EmotionProfile):
            # Ensure emotion_vector is populated
            if not result.emotion_vector or len(result.emotion_vector) < 2:
                result.emotion_vector = [result.valence, result.arousal]
            logger.debug(
                "Emotion analyzed via LLM",
                primary=result.primary,
                valence=round(result.valence, 2),
                arousal=round(result.arousal, 2),
                intensity=round(result.intensity, 2),
            )
            return result

        # Try parsing as dict
        profile = EmotionProfile.model_validate(result)
        if not profile.emotion_vector or len(profile.emotion_vector) < 2:
            profile.emotion_vector = [profile.valence, profile.arousal]
        return profile

    except Exception as e:
        logger.warning("LLM emotion analysis failed, returning neutral profile", error=str(e))
        return _NEUTRAL_PROFILE.model_copy()
