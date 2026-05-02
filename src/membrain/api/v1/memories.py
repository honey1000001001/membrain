"""
MemBrain — Memory CRUD Endpoints

POST   /api/v1/memories          — Create a new memory
GET    /api/v1/memories/{id}     — Get a single memory
GET    /api/v1/memories          — List memories (paginated)
PATCH  /api/v1/memories/{id}     — Update a memory
"""

from __future__ import annotations

import structlog
from fastapi import APIRouter, HTTPException, Query
from uuid import UUID

from membrain.api.schemas.requests import CreateMemoryRequest, UpdateMemoryRequest
from membrain.api.schemas.responses import (
    CreateMemoryResponse,
    MemoryListResponse,
    MemoryResponse,
    PaginationMeta,
    UpdateMemoryResponse,
)
from membrain.dependencies import MetadataStoreDep

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["memories"])


@router.post("", status_code=201, response_model=CreateMemoryResponse)
async def create_memory(
    body: CreateMemoryRequest,
    metadata_store: MetadataStoreDep,
) -> CreateMemoryResponse:
    """Create a new memory record."""
    logger.info("create_memory", user_id=body.user_id, source_type=body.source_type)

    # Stub: in production this would:
    # 1. Build MemoryRecord from request
    # 2. Generate embeddings via embedding adapter
    # 3. Persist to metadata store (postgres)
    # 4. Upsert vectors to qdrant
    # 5. Create node in neo4j
    # 6. Cache in redis
    raise HTTPException(
        status_code=501,
        detail="Memory creation not yet implemented — stub endpoint",
    )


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

    return MemoryResponse(**record)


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
        items=[MemoryResponse(**r) for r in records],
        pagination=PaginationMeta(
            page=page,
            page_size=page_size,
            total=total,
            total_pages=total_pages,
        ),
    )


@router.patch("/{memory_id}", response_model=UpdateMemoryResponse)
async def update_memory(
    memory_id: UUID,
    body: UpdateMemoryRequest,
    metadata_store: MetadataStoreDep,
) -> UpdateMemoryResponse:
    """Update an existing memory."""
    logger.info("update_memory", memory_id=str(memory_id))

    # Stub: in production this would update postgres, re-embed if content changed,
    # update qdrant vectors, update neo4j node properties, invalidate cache.
    raise HTTPException(
        status_code=501,
        detail="Memory update not yet implemented — stub endpoint",
    )
