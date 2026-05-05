"""
MemBrain — API Response Schemas

Pydantic models for all outgoing API response bodies.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


# ──────────────────────────────────────────────
# Common / envelope
# ──────────────────────────────────────────────

class ErrorDetail(BaseModel):
    code: str
    message: str
    details: dict[str, Any] | None = None


class ErrorResponse(BaseModel):
    """Standard error envelope."""
    error: ErrorDetail


class PaginationMeta(BaseModel):
    page: int
    page_size: int
    total: int
    total_pages: int


# ──────────────────────────────────────────────
# Health
# ──────────────────────────────────────────────

class HealthComponent(BaseModel):
    status: str  # "ok" | "error"
    message: str | None = None
    latency_ms: float | None = None


class HealthResponse(BaseModel):
    status: str  # "healthy" | "unhealthy"
    version: str = "1.0.0"
    components: dict[str, HealthComponent]


# ──────────────────────────────────────────────
# Memory responses
# ──────────────────────────────────────────────

class EmbeddingInfo(BaseModel):
    text: list[float] | None = None
    visual: list[float] | None = None
    audio: list[float] | None = None
    fused: list[float] = Field(default_factory=list)


class MemoryResponse(BaseModel):
    """Single memory record response."""
    memory_id: UUID
    user_id: str
    created_at: datetime
    updated_at: datetime
    source_type: str
    modality_type: str
    content_text: str | None = None
    content_media: list[dict[str, Any]] = Field(default_factory=list)
    summary: str = ""
    embeddings: EmbeddingInfo | None = None
    cues: dict[str, Any] = Field(default_factory=dict)
    emotion: dict[str, Any] = Field(default_factory=dict)
    salience: float = 0.5
    memory_level: str = "medium_term"
    consolidation_level: float = 0.0
    access_count: int = 0
    last_accessed_at: datetime | None = None
    decay_factor: float = 1.0
    conversation_id: str | None = None
    turn_index: int | None = None
    is_encrypted: bool = False


class MemoryListResponse(BaseModel):
    """Paginated memory list."""
    items: list[MemoryResponse] = Field(default_factory=list)
    pagination: PaginationMeta


class CreateMemoryResponse(BaseModel):
    """POST /api/v1/memories — 201"""
    memory_id: UUID
    summary: str = ""
    salience: float = 0.5
    emotion: dict[str, Any] = Field(default_factory=dict)
    message: str = "Memory created successfully"


class UpdateMemoryResponse(BaseModel):
    """PATCH /api/v1/memories/{id} — 200"""
    memory: MemoryResponse
    message: str = "Memory updated successfully"


# ──────────────────────────────────────────────
# Retrieval responses
# ──────────────────────────────────────────────

class ScoredMemoryResponse(BaseModel):
    memory: MemoryResponse
    final_score: float = 0.0
    semantic_score: float = 0.0
    cue_score: float = 0.0
    emotion_score: float = 0.0
    salience_score: float = 0.0
    recency_score: float = 0.0
    access_score: float = 0.0
    retrieval_path: list[str] = Field(default_factory=list)


class RetrievalResponse(BaseModel):
    """POST /api/v1/memories/retrieve — 200"""
    query_id: UUID
    results: list[ScoredMemoryResponse] = Field(default_factory=list)
    total_candidates: int = 0
    retrieval_time_ms: float = 0.0
    channels_used: list[str] = Field(default_factory=list)


class AssociateResponse(BaseModel):
    """POST /api/v1/memories/associate — 200"""
    association_id: UUID
    message: str = "Association created successfully"


# ──────────────────────────────────────────────
# Association management responses
# ──────────────────────────────────────────────

class AssociationResponse(BaseModel):
    association_id: UUID
    source_memory_id: UUID
    target_memory_id: UUID
    association_type: str
    strength: float
    shared_cues: list[str] = Field(default_factory=list)
    description: str | None = None
    created_at: datetime | None = None
    last_reinforced_at: datetime | None = None
    reinforcement_count: int = 0


class AssociationListResponse(BaseModel):
    items: list[AssociationResponse] = Field(default_factory=list)
    pagination: PaginationMeta


class GraphNodeResponse(BaseModel):
    """A node in the memory graph."""
    memory_id: UUID
    summary: str = ""
    salience: float = 0.0
    emotion_primary: str = "neutral"
    depth: int = 0


class GraphEdgeResponse(BaseModel):
    """An edge in the memory graph."""
    source_memory_id: UUID
    target_memory_id: UUID
    association_type: str
    strength: float = 0.5
    description: str | None = None


class GraphNeighborhoodResponse(BaseModel):
    """Graph neighborhood around a memory."""
    center_memory_id: UUID
    nodes: list[GraphNodeResponse] = Field(default_factory=list)
    edges: list[GraphEdgeResponse] = Field(default_factory=list)




# ──────────────────────────────────────────────
# Admin responses
# ──────────────────────────────────────────────

class AdminStatsResponse(BaseModel):
    total_memories: int = 0
    total_associations: int = 0
    total_users: int = 0
    storage_stats: dict[str, Any] = Field(default_factory=dict)
    retrieval_stats: dict[str, Any] = Field(default_factory=dict)
