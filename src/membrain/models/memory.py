"""
MemBrain — Core Memory Model

MemoryRecord is the central data structure representing a single memory.
"""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from .cues import MemoryCues
from .emotion import EmotionProfile
from .enums import MemoryLevel, ModalityType, SourceType


class MediaReference(BaseModel):
    """媒体文件引用"""
    file_id: UUID = Field(default_factory=uuid4)
    file_path: str = ""
    file_type: str = ""  # MIME type
    file_size_bytes: int = 0
    thumbnail_path: str | None = None
    duration_seconds: float | None = None
    description: str | None = None
    embedding_id: str | None = None  # Qdrant point ID


class EmbeddingSet(BaseModel):
    """多模态 Embedding 集合"""
    text: list[float] | None = None       # 1024d
    visual: list[float] | None = None     # 768d
    audio: list[float] | None = None      # 512d
    fused: list[float] = Field(default_factory=list)  # 1024d
    qdrant_point_id: str | None = None


class MemoryRecord(BaseModel):
    """记忆记录 — 核心数据模型"""

    # === 基础标识 ===
    memory_id: UUID = Field(default_factory=uuid4)
    user_id: str = "default"
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    source_type: SourceType = SourceType.CONVERSATION
    modality_type: ModalityType = ModalityType.TEXT

    # === 内容 ===
    content_text: str | None = None
    content_media: list[MediaReference] = Field(default_factory=list)
    summary: str = ""

    # === Embedding ===
    embeddings: EmbeddingSet = Field(
        default_factory=lambda: EmbeddingSet(fused=[])
    )

    # === 关联线索 ===
    cues: MemoryCues = Field(default_factory=MemoryCues)

    # === 情绪 ===
    emotion: EmotionProfile = Field(
        default_factory=lambda: EmotionProfile(
            primary="neutral", valence=0.0, arousal=0.0, intensity=0.0
        )
    )

    # === 重要性 ===
    salience: float = Field(default=0.5, ge=0.0, le=1.0)

    # === 记忆层级与巩固 ===
    memory_level: MemoryLevel = MemoryLevel.MEDIUM_TERM
    consolidation_level: float = Field(default=0.0, ge=0.0, le=1.0)

    # === 访问记录 ===
    access_count: int = 0
    last_accessed_at: datetime | None = None

    # === 衰减 ===
    decay_factor: float = Field(default=1.0, ge=0.0, le=1.0)

    # === 原始上下文 ===
    conversation_id: str | None = None
    turn_index: int | None = None

    # === 加密 ===
    is_encrypted: bool = False
    encryption_key_id: str | None = None
