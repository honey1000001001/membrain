"""
MemBrain — Cue Models

MemoryCues, Entity, SensoryCues: represent the associative cues extracted from memory content.
"""

from pydantic import BaseModel, Field


class Entity(BaseModel):
    """实体"""
    name: str
    entity_type: str = "其他"  # 人物 | 地点 | 组织 | 事件 | 作品 | 其他
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class SensoryCues(BaseModel):
    """感官线索"""
    visual: list[str] = Field(default_factory=list)     # ["暖色调", "木质桌面"]
    auditory: list[str] = Field(default_factory=list)   # ["爵士乐", "雨声"]
    olfactory: list[str] = Field(default_factory=list)  # ["咖啡香"] (推断)
    tactile: list[str] = Field(default_factory=list)    # ["温暖"] (推断)
    mood_visual: str | None = None                      # "暖色调, 低饱和度"
    dominant_colors: list[str] = Field(default_factory=list)


class MemoryCues(BaseModel):
    """关联线索集合 — 实现"闻到咖啡味想起事情"的核心"""
    topics: list[str] = Field(default_factory=list)
    entities: list[Entity] = Field(default_factory=list)
    scene: str | None = None
    sensory: SensoryCues = Field(default_factory=SensoryCues)
    emotion_tags: list[str] = Field(default_factory=list)
    cause: str | None = None
    consequence: str | None = None
    temporal_marker: str | None = None
