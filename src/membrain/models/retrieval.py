"""
MemBrain — Retrieval Models

RetrievalQuery, ScoredMemory, RetrievalResult: used by the retrieval engine.
"""

from datetime import datetime
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from .memory import MemoryRecord


class RetrievalQuery(BaseModel):
    """检索查询"""
    text: str | None = None
    image_paths: list[str] = Field(default_factory=list)
    audio_path: str | None = None
    explicit_topics: list[str] = Field(default_factory=list)
    explicit_emotion: str | None = None
    top_k: int = Field(default=5, ge=1, le=50)
    time_range_start: datetime | None = None
    time_range_end: datetime | None = None
    min_salience: float = Field(default=0.0, ge=0.0, le=1.0)
    include_archived: bool = False
    weights: dict[str, float] | None = None


class ScoredMemory(BaseModel):
    """带分数的检索结果"""
    memory: MemoryRecord
    final_score: float = 0.0
    semantic_score: float = 0.0
    cue_score: float = 0.0
    emotion_score: float = 0.0
    salience_score: float = 0.0
    recency_score: float = 0.0
    access_score: float = 0.0
    retrieval_path: list[str] = Field(default_factory=list)


class RetrievalResult(BaseModel):
    """检索结果"""
    query_id: UUID = Field(default_factory=uuid4)
    results: list[ScoredMemory] = Field(default_factory=list)
    total_candidates: int = 0
    retrieval_time_ms: float = 0.0
    channels_used: list[str] = Field(default_factory=list)
