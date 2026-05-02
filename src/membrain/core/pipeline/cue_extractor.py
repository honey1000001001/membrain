"""
MemBrain — Cue Extraction Pipeline Module

Extracts associative cues (topics, entities, scene, sensory cues,
emotion tags, cause, consequence, temporal markers) from text
using LLM structured output.

Prompt template follows Appendix A from the planning doc.
"""

from __future__ import annotations

import re

import structlog

from membrain.llm.base import LLMAdapter
from membrain.models.cues import MemoryCues, Entity, SensoryCues

logger = structlog.get_logger()

# ──────────────────────────────────────────────
# Appendix A: Cue Extraction Prompt (Chinese, optimized for MiMo)
# ──────────────────────────────────────────────

CUE_EXTRACTION_SYSTEM_PROMPT = """你是一个专业的记忆分析助手。请从以下记忆内容中提取关联线索。
这些线索将用于未来的记忆检索和联想，因此请尽可能丰富和准确。

只输出JSON，不要输出任何其他内容。不要用markdown代码块包裹。"""

CUE_EXTRACTION_USER_TEMPLATE = """请从以下文本提取线索。

【文本】
{text}

请以严格的 JSON 格式输出以下字段（注意entities是对象数组，每个对象包含name/entity_type/confidence字段）:

{{
  "topics": ["主题1", "主题2", "..."],
  "entities": [{{"name": "实体名", "entity_type": "人物|地点|组织|事件|作品|其他", "confidence": 0.9}}],
  "scene": "场景描述或null",
  "sensory": {{
    "visual": ["视觉线索"],
    "auditory": ["听觉线索"],
    "olfactory": ["嗅觉线索"],
    "tactile": ["触觉线索"],
    "mood_visual": "整体视觉氛围或null",
    "dominant_colors": ["颜色"]
  }},
  "emotion_tags": ["情绪标签"],
  "cause": "前因或null",
  "consequence": "后果或null",
  "temporal_marker": "时间标记或null"
}}"""


async def extract_cues(
    text: str,
    llm_adapter: LLMAdapter,
) -> MemoryCues:
    """
    Extract associative cues from text using LLM structured output.

    Parameters
    ----------
    text : str
        The text content to analyze.
    llm_adapter : LLMAdapter
        The LLM adapter to use for structured extraction.

    Returns
    -------
    MemoryCues
        Extracted cues. On LLM failure, returns basic fallback cues
        derived from simple heuristics.
    """
    if not text or not text.strip():
        logger.debug("Empty text, returning empty cues")
        return MemoryCues()

    try:
        user_prompt = CUE_EXTRACTION_USER_TEMPLATE.format(text=text)
        result = await llm_adapter.generate_structured(
            prompt=user_prompt,
            schema=MemoryCues,
            system_prompt=CUE_EXTRACTION_SYSTEM_PROMPT,
            temperature=0.1,
            max_retries=2,
        )

        if isinstance(result, MemoryCues):
            # Fix entities: LLM sometimes returns plain strings instead of Entity objects
            fixed_entities = []
            for e in result.entities:
                if isinstance(e, str):
                    fixed_entities.append(Entity(name=e, entity_type="其他", confidence=0.8))
                elif isinstance(e, Entity):
                    fixed_entities.append(e)
                elif isinstance(e, dict):
                    fixed_entities.append(Entity.model_validate(e))
            result.entities = fixed_entities

            logger.debug(
                "Cues extracted via LLM",
                topics=len(result.topics),
                entities=len(result.entities),
                has_scene=result.scene is not None,
            )
            return result

        # If generate_structured returned a dict-like, try to parse
        validated = MemoryCues.model_validate(result)
        return validated

    except Exception as e:
        logger.warning("LLM cue extraction failed, using fallback heuristics", error=str(e))
        return _fallback_cues(text)


def _fallback_cues(text: str) -> MemoryCues:
    """
    Produce basic cues from text using simple heuristics.
    Used when LLM extraction fails.
    """
    # Extract topics from keywords (simple heuristic: longer unique words)
    stop_words = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "shall",
        "should", "may", "might", "must", "can", "could", "to", "of", "in",
        "for", "on", "with", "at", "by", "from", "as", "into", "through",
        "during", "before", "after", "above", "below", "between", "and",
        "but", "or", "nor", "not", "so", "yet", "both", "either", "neither",
        "each", "every", "all", "any", "few", "more", "most", "other", "some",
        "such", "no", "only", "own", "same", "than", "too", "very", "just",
        "because", "if", "when", "where", "how", "what", "which", "who",
        "whom", "this", "that", "these", "those", "i", "me", "my", "we",
        "our", "you", "your", "he", "him", "his", "she", "her", "it", "its",
        "they", "them", "their",
        # Common Chinese stop words
        "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都",
        "一", "一个", "上", "也", "很", "到", "说", "要", "去", "你",
        "会", "着", "没有", "看", "好", "自己", "这",
    }

    # Tokenize (simple split on whitespace + punctuation)
    words = re.findall(r"[\w\u4e00-\u9fff]{2,}", text.lower())
    # Count word frequencies
    freq: dict[str, int] = {}
    for w in words:
        if w not in stop_words and len(w) >= 2:
            freq[w] = freq.get(w, 0) + 1

    # Top keywords as topics
    sorted_words = sorted(freq.items(), key=lambda x: x[1], reverse=True)
    topics = [w for w, _ in sorted_words[:5]]

    if not topics:
        # Absolute fallback: first few non-trivial words
        topics = words[:3] if words else ["general"]

    return MemoryCues(
        topics=topics,
        entities=[],
        scene=None,
        sensory=SensoryCues(),
        emotion_tags=[],
        cause=None,
        consequence=None,
        temporal_marker=None,
    )
