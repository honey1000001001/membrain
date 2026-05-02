"""
MemBrain — Emotion Model

EmotionProfile: represents the emotional characteristics of a memory.
"""

from pydantic import BaseModel, Field


class EmotionProfile(BaseModel):
    """情绪画像"""
    primary: str = "neutral"                              # 主情绪
    secondary: str | None = None                          # 次情绪
    valence: float = Field(default=0.0, ge=-1.0, le=1.0)  # 效价: -1(消极) ~ 1(积极)
    arousal: float = Field(default=0.0, ge=0.0, le=1.0)   # 唤醒度: 0(平静) ~ 1(激动)
    intensity: float = Field(default=0.0, ge=0.0, le=1.0)  # 强度: 0(淡) ~ 1(强烈)
    emotion_vector: list[float] = Field(
        default_factory=lambda: [0.0, 0.0]  # [valence, arousal] 归一化
    )
