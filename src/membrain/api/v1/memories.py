"""
MemBrain — Memory CRUD Endpoints

POST   /api/v1/memories          — Create a new memory
GET    /api/v1/memories/{id}     — Get a single memory
GET    /api/v1/memories          — List memories (paginated)
PATCH  /api/v1/memories/{id}     — Update a memory
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile

from membrain.api.schemas.requests import CreateMemoryRequest, UpdateMemoryRequest
from membrain.api.schemas.responses import (
    CreateMemoryResponse,
    MemoryListResponse,
    MemoryResponse,
    PaginationMeta,
    UpdateMemoryResponse,
)
from membrain.core.association.builder import AssociationBuilder
from membrain.core.pipeline import MemoryPipeline
from membrain.dependencies import (
    EmbeddingAdapterDep,
    GraphStoreDep,
    LLMAdapterDep,
    MetadataStoreDep,
    VectorStoreDep,
)
from membrain.models.enums import SourceType
from membrain.models.memory import MemoryRecord

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["memories"])

# Shared pipeline and association builder singletons
_pipeline = MemoryPipeline()
_association_builder = AssociationBuilder()


# ──────────────────────────────────────────────
# POST /api/v1/memories — Create a memory
# ──────────────────────────────────────────────

@router.post("", status_code=201, response_model=CreateMemoryResponse)
async def create_memory(
    text: str = Form(..., description="The memory text content"),
    source_type: str = Form(default="conversation", description="Source type"),
    user_id: str = Form(default="default", description="User ID"),
    conversation_id: str | None = Form(default=None, description="Conversation ID"),
    turn_index: int | None = Form(default=None, description="Turn index"),
    metadata_store: MetadataStoreDep = None,
    vector_store: VectorStoreDep = None,
    graph_store: GraphStoreDep = None,
    llm_adapter: LLMAdapterDep = None,
    embedding_adapter: EmbeddingAdapterDep = None,
) -> CreateMemoryResponse:
    """Create a new memory.

    Accepts multipart/form-data with text and source_type.
    Runs the full pipeline: embedding generation, LLM enrichment,
    storage persistence (postgres + qdrant + neo4j), and association building.
    """
    logger.info(
        "create_memory_start",
        user_id=user_id,
        source_type=source_type,
        text_length=len(text) if text else 0,
    )

    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="text field is required and cannot be empty")

    # Parse source type
    try:
        st = SourceType(source_type)
    except ValueError:
        st = SourceType.CONVERSATION

    # Run the pipeline — handles embedding, LLM enrichment, and all store writes
    memory: MemoryRecord
    try:
        memory = await _pipeline.process(
            text=text.strip(),
            source_type=st,
            user_id=user_id,
            conversation_id=conversation_id,
            turn_index=turn_index,
            metadata_store=metadata_store,
            vector_store=vector_store,
            graph_store=graph_store,
            llm_adapter=llm_adapter,
            embedding_adapter=embedding_adapter,
        )
    except Exception as exc:
        logger.error("pipeline_failed", error=str(exc))
        raise HTTPException(
            status_code=500,
            detail=f"Memory creation pipeline failed: {exc}",
        )

    # --- Build associations ---
    if metadata_store is not None and graph_store is not None:
        try:
            # Fetch existing memories for the same user to build associations against
            existing_records, _ = await metadata_store.list_memories(
                user_id=user_id,
                page=1,
                page_size=200,
                sort_by="created_at",
                order="desc",
            )
            # Convert dicts back to MemoryRecord for association builder
            existing_memories: list[MemoryRecord] = []
            for rec in existing_records:
                try:
                    mr = MemoryRecord(**rec)
                    existing_memories.append(mr)
                except Exception:
                    continue  # skip malformed records

            associations = await _association_builder.build_associations(
                new_memory=memory,
                existing_memories=existing_memories,
                graph_store=graph_store,
                metadata_store=metadata_store,
            )
            logger.info(
                "associations_created",
                memory_id=str(memory.memory_id),
                count=len(associations),
            )
        except Exception as exc:
            # Association building failure should not fail the memory creation
            logger.warning("association_building_failed", error=str(exc))

    # Serialize emotion for response
    emotion_dict: dict[str, Any] = {}
    try:
        emotion_dict = memory.emotion.model_dump(mode="json")
    except Exception:
        emotion_dict = {"primary": "neutral"}

    logger.info("create_memory_success", memory_id=str(memory.memory_id))

    return CreateMemoryResponse(
        memory_id=memory.memory_id,
        summary=memory.summary,
        salience=memory.salience,
        emotion=emotion_dict,
        message="Memory created successfully",
    )


# ──────────────────────────────────────────────
# GET /api/v1/memories/{memory_id} — Get a single memory
# ──────────────────────────────────────────────

@router.get("/{memory_id}", response_model=MemoryResponse)
async def get_memory(
    memory_id: UUID,
    metadata_store: MetadataStoreDep,
) -> MemoryResponse:
    """Get a single memory by ID."""
    logger.info("get_memory", memory_id=str(memory_id))

    if metadata_store is None:
        raise HTTPException(status_code=503, detail="Metadata store not available")

    record = await metadata_store.get_memory(str(memory_id))
    if record is None:
        raise HTTPException(status_code=404, detail=f"Memory {memory_id} not found")

    return _record_to_response(record)


# ──────────────────────────────────────────────
# GET /api/v1/memories — List memories (paginated)
# ──────────────────────────────────────────────

@router.get("", response_model=MemoryListResponse)
async def list_memories(
    metadata_store: MetadataStoreDep,
    user_id: str = Query(default="default"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    sort_by: str = Query(default="created_at"),
    order: str = Query(default="desc", pattern="^(asc|desc)$"),
) -> MemoryListResponse:
    """List memories with pagination."""
    logger.info("list_memories", user_id=user_id, page=page, page_size=page_size)

    if metadata_store is None:
        raise HTTPException(status_code=503, detail="Metadata store not available")

    records, total = await metadata_store.list_memories(
        user_id=user_id,
        page=page,
        page_size=page_size,
        sort_by=sort_by,
        order=order,
    )

    total_pages = max(1, (total + page_size - 1) // page_size)

    return MemoryListResponse(
        items=[_record_to_response(r) for r in records],
        pagination=PaginationMeta(
            page=page,
            page_size=page_size,
            total=total,
            total_pages=total_pages,
        ),
    )


# ──────────────────────────────────────────────
# PATCH /api/v1/memories/{memory_id} — Update a memory
# ──────────────────────────────────────────────

@router.patch("/{memory_id}", response_model=UpdateMemoryResponse)
async def update_memory(
    memory_id: UUID,
    body: UpdateMemoryRequest,
    metadata_store: MetadataStoreDep,
    vector_store: VectorStoreDep = None,
    embedding_adapter: EmbeddingAdapterDep = None,
) -> UpdateMemoryResponse:
    """Update an existing memory.

    If content_text changes, re-generate embeddings and update vector store.
    """
    logger.info("update_memory", memory_id=str(memory_id))

    if metadata_store is None:
        raise HTTPException(status_code=503, detail="Metadata store not available")

    # Check existence
    existing = await metadata_store.get_memory(str(memory_id))
    if existing is None:
        raise HTTPException(status_code=404, detail=f"Memory {memory_id} not found")

    # Build update dict from non-None fields
    updates: dict[str, Any] = {}
    update_data = body.model_dump(exclude_none=True)
    for key, value in update_data.items():
        updates[key] = value

    if not updates:
        raise HTTPException(status_code=400, detail="No fields to update")

    # Always update the updated_at timestamp
    updates["updated_at"] = datetime.now(timezone.utc).isoformat()

    # Persist update to metadata store
    try:
        await metadata_store.update_memory(str(memory_id), updates)
    except Exception as exc:
        logger.error("update_memory_postgres_failed", memory_id=str(memory_id), error=str(exc))
        raise HTTPException(status_code=500, detail=f"Failed to update memory: {exc}")

    # If content changed, re-embed and update vector store
    if "content_text" in updates and vector_store is not None and embedding_adapter is not None:
        try:
            vectors = await embedding_adapter.encode_text([updates["content_text"]])
            if vectors:
                vec = vectors[0]
                await vector_store.upsert(
                    point_id=str(memory_id),
                    vectors={"fused": vec, "text": vec},
                    payload={
                        "memory_id": str(memory_id),
                        "user_id": existing.get("user_id", "default"),
                    },
                )
                logger.debug("re-embedded_after_update", memory_id=str(memory_id))
        except Exception as exc:
            logger.warning(
                "re_embed_after_update_failed",
                memory_id=str(memory_id),
                error=str(exc),
            )

    # Fetch updated record
    updated_record = await metadata_store.get_memory(str(memory_id))
    if updated_record is None:
        raise HTTPException(status_code=500, detail="Failed to fetch updated memory")

    logger.info("update_memory_success", memory_id=str(memory_id))

    return UpdateMemoryResponse(
        memory=_record_to_response(updated_record),
        message="Memory updated successfully",
    )


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _record_to_response(record: dict[str, Any]) -> MemoryResponse:
    """Convert a raw metadata store dict to a MemoryResponse."""
    # Ensure UUID fields are proper UUIDs
    if "memory_id" in record and isinstance(record["memory_id"], str):
        record["memory_id"] = UUID(record["memory_id"])

    # Ensure enum fields are string values
    for field in ("source_type", "modality_type", "memory_level"):
        val = record.get(field)
        if val is not None and hasattr(val, "value"):
            record[field] = val.value

    # Ensure datetime fields are proper datetimes
    for field in ("created_at", "updated_at", "last_accessed_at"):
        val = record.get(field)
        if isinstance(val, str):
            try:
                record[field] = datetime.fromisoformat(val)
            except (ValueError, TypeError):
                pass

    # Convert nested dicts for cues, emotion
    cues = record.get("cues", {})
    if hasattr(cues, "model_dump"):
        cues = cues.model_dump(mode="json")
    record["cues"] = cues if isinstance(cues, dict) else {}

    emotion = record.get("emotion", {})
    if hasattr(emotion, "model_dump"):
        emotion = emotion.model_dump(mode="json")
    record["emotion"] = emotion if isinstance(emotion, dict) else {}

    # Strip embedding data from the response (too large for REST)
    record.pop("embeddings", None)

    return MemoryResponse(**record)
