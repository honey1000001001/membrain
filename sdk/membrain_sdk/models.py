"""MemBrain SDK data models (Pydantic)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class MemoryResponse(BaseModel):
    """A single memory as returned by the API."""

    memory_id: str
    text: str = ""
    source_type: str = "conversation"
    user_id: str = "default"
    conversation_id: str | None = None
    turn_index: int | None = None
    summary: str | None = None
    salience: float | None = None
    emotion: str | None = None
    embedding: list[float] | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScoredMemory(BaseModel):
    """A memory with a relevance score (from retrieval)."""

    memory_id: str
    text: str = ""
    score: float = 0.0
    source_type: str = "conversation"
    user_id: str = "default"
    summary: str | None = None
    salience: float | None = None
    emotion: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    channel: str | None = None


class RetrievalResult(BaseModel):
    """Result of a retrieval (recall) call."""

    query_id: str = ""
    results: list[ScoredMemory] = Field(default_factory=list)
    total_candidates: int = 0
    retrieval_time_ms: float = 0.0
    channels_used: list[str] = Field(default_factory=list)


class AssociationResponse(BaseModel):
    """An association between two memories."""

    id: str = ""
    source_memory_id: str = ""
    target_memory_id: str = ""
    association_type: str = "thematic"
    strength: float = 0.5
    created_at: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class CreateMemoryResponse(BaseModel):
    """Response from creating (remembering) a new memory."""

    memory_id: str
    message: str = ""
    summary: str | None = None
    salience: float | None = None
    emotion: str | None = None


class AdminStatsResponse(BaseModel):
    """Administrative statistics."""

    total_memories: int = 0
    total_users: int = 0
    total_associations: int = 0
    uptime_seconds: float = 0.0
    version: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
