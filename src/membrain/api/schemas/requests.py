"""
MemBrain — API Request Schemas

Pydantic models for all incoming API request bodies.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field

from membrain.models.enums import (
    AssociationType,
    ModalityType,
    SourceType,
)


# ──────────────────────────────────────────────
# Memory CRUD requests
# ──────────────────────────────────────────────

class CreateMemoryRequest(BaseModel):
    """POST /api/v1/memories"""
    content_text: str | None = None
    content_media: list[dict[str, Any]] = Field(default_factory=list)
    summary: str = ""
    source_type: SourceType = SourceType.CONVERSATION
    modality_type: ModalityType = ModalityType.TEXT
    topics: list[str] = Field(default_factory=list)
    entities: list[dict[str, Any]] = Field(default_factory=list)
    scene: str | None = None
    emotion_tags: list[str] = Field(default_factory=list)
    cause: str | None = None
    consequence: str | None = None
    temporal_marker: str | None = None
    salience: float = Field(default=0.5, ge=0.0, le=1.0)
    user_id: str = "default"
    conversation_id: str | None = None
    turn_index: int | None = None


class UpdateMemoryRequest(BaseModel):
    """PATCH /api/v1/memories/{memory_id}"""
    content_text: str | None = None
    summary: str | None = None
    topics: list[str] | None = None
    entities: list[dict[str, Any]] | None = None
    scene: str | None = None
    emotion_tags: list[str] | None = None
    cause: str | None = None
    consequence: str | None = None
    temporal_marker: str | None = None
    salience: float | None = Field(default=None, ge=0.0, le=1.0)


# ──────────────────────────────────────────────
# Retrieval requests
# ──────────────────────────────────────────────

class RetrieveMemoriesRequest(BaseModel):
    """POST /api/v1/memories/retrieve"""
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
    user_id: str = "default"


class AssociateMemoriesRequest(BaseModel):
    """POST /api/v1/memories/associate"""
    source_memory_id: UUID
    target_memory_id: UUID
    association_type: AssociationType = AssociationType.THEMATIC
    strength: float = Field(default=0.5, ge=0.0, le=1.0)
    shared_cues: list[str] = Field(default_factory=list)
    description: str | None = None


# ──────────────────────────────────────────────
# Association management requests
# ──────────────────────────────────────────────

class UpdateAssociationRequest(BaseModel):
    """PATCH /api/v1/associations/{association_id}"""
    strength: float | None = Field(default=None, ge=0.0, le=1.0)
    description: str | None = None
    shared_cues: list[str] | None = None


class ListAssociationsRequest(BaseModel):
    """GET /api/v1/associations — query params modeled here"""
    memory_id: UUID | None = None
    association_type: AssociationType | None = None
    min_strength: float = Field(default=0.0, ge=0.0, le=1.0)
    page: int = Field(default=1, ge=1)
    page_size: int = Field(default=20, ge=1, le=100)
