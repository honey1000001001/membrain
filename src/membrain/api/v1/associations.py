"""
MemBrain — Association Management Endpoints

GET    /api/v1/associations             — List associations
GET    /api/v1/associations/{id}        — Get a single association
PATCH  /api/v1/associations/{id}        — Update an association
DELETE /api/v1/associations/{id}        — Delete an association
"""

from __future__ import annotations

from uuid import UUID

import structlog
from fastapi import APIRouter, HTTPException, Query

from membrain.api.schemas.requests import UpdateAssociationRequest
from membrain.api.schemas.responses import (
    AssociationListResponse,
    AssociationResponse,
    PaginationMeta,
)
from membrain.dependencies import GraphStoreDep, MetadataStoreDep

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/associations", tags=["associations"])


@router.get("", response_model=AssociationListResponse)
async def list_associations(
    metadata_store: MetadataStoreDep,
    memory_id: UUID | None = Query(default=None),
    association_type: str | None = Query(default=None),
    min_strength: float = Query(default=0.0, ge=0.0, le=1.0),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
) -> AssociationListResponse:
    """List associations with optional filtering."""
    logger.info("list_associations", memory_id=memory_id, page=page)

    # Stub
    return AssociationListResponse(
        items=[],
        pagination=PaginationMeta(
            page=page,
            page_size=page_size,
            total=0,
            total_pages=0,
        ),
    )


@router.get("/{association_id}", response_model=AssociationResponse)
async def get_association(
    association_id: UUID,
    metadata_store: MetadataStoreDep,
) -> AssociationResponse:
    """Get a single association by ID."""
    logger.info("get_association", association_id=str(association_id))

    # Stub
    raise HTTPException(
        status_code=501,
        detail="Association retrieval not yet implemented — stub endpoint",
    )


@router.patch("/{association_id}", response_model=AssociationResponse)
async def update_association(
    association_id: UUID,
    body: UpdateAssociationRequest,
    metadata_store: MetadataStoreDep,
    graph_store: GraphStoreDep,
) -> AssociationResponse:
    """Update an association's properties."""
    logger.info("update_association", association_id=str(association_id))

    # Stub
    raise HTTPException(
        status_code=501,
        detail="Association update not yet implemented — stub endpoint",
    )


@router.delete("/{association_id}", status_code=204)
async def delete_association(
    association_id: UUID,
    metadata_store: MetadataStoreDep,
    graph_store: GraphStoreDep,
) -> None:
    """Delete an association."""
    logger.info("delete_association", association_id=str(association_id))

    # Stub
    raise HTTPException(
        status_code=501,
        detail="Association deletion not yet implemented — stub endpoint",
    )
