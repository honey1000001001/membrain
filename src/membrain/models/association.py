"""
MemBrain — Association Model

Association represents a typed, weighted edge between two memories in the graph.
"""

from datetime import datetime, timezone
from uuid import UUID, uuid4

from pydantic import BaseModel, Field

from .enums import AssociationType


class Association(BaseModel):
    """记忆关联 — 图谱中的边"""
    association_id: UUID = Field(default_factory=uuid4)
    source_memory_id: UUID
    target_memory_id: UUID
    association_type: AssociationType
    strength: float = Field(default=0.5, ge=0.0, le=1.0)
    shared_cues: list[str] = Field(default_factory=list)
    description: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_reinforced_at: datetime | None = None
    reinforcement_count: int = 0
