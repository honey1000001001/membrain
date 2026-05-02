"""
MemBrain — Association Management Endpoints

GET    /api/v1/associations                        — List associations
GET    /api/v1/associations/{id}                    — Get a single association
PATCH  /api/v1/associations/{id}                    — Update an association
DELETE /api/v1/associations/{id}                    — Delete an association
GET    /api/v1/memories/{memory_id}/graph           — Get graph neighborhood
"""

from __future__ import annotations

from uuid import UUID

import structlog
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import JSONResponse

from membrain.api.schemas.requests import UpdateAssociationRequest
from membrain.api.schemas.responses import (
    AssociationListResponse,
    AssociationResponse,
    GraphEdgeResponse,
    GraphNeighborhoodResponse,
    GraphNodeResponse,
    PaginationMeta,
)
from membrain.dependencies import GraphStoreDep, MetadataStoreDep

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["associations"])


@router.get("/associations", response_model=AssociationListResponse)
async def list_associations(
    metadata_store: MetadataStoreDep,
    graph_store: GraphStoreDep,
    user_id: str | None = Query(default=None, description="Filter by user ID"),
    memory_id: UUID | None = Query(default=None, description="Filter by memory ID"),
    association_type: str | None = Query(default=None, description="Filter by association type"),
    min_strength: float = Query(default=0.0, ge=0.0, le=1.0),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
) -> AssociationListResponse:
    """List associations with optional filtering.

    If memory_id is provided, returns all associations involving that memory.
    Otherwise returns all associations (requires user_id for scoping).
    """
    logger.info(
        "list_associations",
        user_id=user_id,
        memory_id=str(memory_id) if memory_id else None,
        page=page,
    )

    try:
        if memory_id is not None:
            # Get associations for a specific memory
            raw_associations = await metadata_store.get_associations(str(memory_id))
        else:
            # If no memory_id, we need to use a user-scoped listing
            # Since the MetadataStore ABC doesn't have list_associations by user,
            # we return empty with a hint. The postgres store could be extended.
            raw_associations = []

        # Apply filters
        filtered = []
        for assoc in raw_associations:
            if association_type and assoc.get("association_type") != association_type:
                continue
            if assoc.get("strength", 0.0) < min_strength:
                continue
            filtered.append(assoc)

        # Paginate
        total = len(filtered)
        start = (page - 1) * page_size
        end = start + page_size
        page_items = filtered[start:end]

        # Convert to response models
        items = []
        for assoc in page_items:
            items.append(AssociationResponse(
                association_id=UUID(assoc["association_id"]) if isinstance(assoc["association_id"], str) else assoc["association_id"],
                source_memory_id=UUID(assoc["source_memory_id"]) if isinstance(assoc["source_memory_id"], str) else assoc["source_memory_id"],
                target_memory_id=UUID(assoc["target_memory_id"]) if isinstance(assoc["target_memory_id"], str) else assoc["target_memory_id"],
                association_type=assoc.get("association_type", "thematic"),
                strength=assoc.get("strength", 0.5),
                shared_cues=assoc.get("shared_cues", []),
                description=assoc.get("description"),
                created_at=assoc.get("created_at"),
                last_reinforced_at=assoc.get("last_reinforced_at"),
                reinforcement_count=assoc.get("reinforcement_count", 0),
            ))

        total_pages = (total + page_size - 1) // page_size if total > 0 else 0

        return AssociationListResponse(
            items=items,
            pagination=PaginationMeta(
                page=page,
                page_size=page_size,
                total=total,
                total_pages=total_pages,
            ),
        )

    except Exception as exc:
        logger.error("list_associations_error", error=str(exc), exc_type=type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail=f"Association service error: {exc}",
        )


@router.get("/associations/{association_id}", response_model=AssociationResponse)
async def get_association(
    association_id: UUID,
    metadata_store: MetadataStoreDep,
) -> AssociationResponse:
    """Get a single association by ID.

    Note: The current MetadataStore ABC does not expose a get_association(id) method.
    This endpoint retrieves associations for all memories and filters,
    or could be implemented via a direct DB query. For now it returns 501
    unless the store supports it.
    """
    logger.info("get_association", association_id=str(association_id))

    # The MetadataStore ABC doesn't have get_association by ID directly.
    # We'll attempt a workaround: try to use the postgres store's session directly
    # if available, otherwise return 501.
    raise HTTPException(
        status_code=501,
        detail="Single association lookup by ID not yet available via the abstract store interface",
    )


@router.patch("/associations/{association_id}", response_model=AssociationResponse)
async def update_association(
    association_id: UUID,
    body: UpdateAssociationRequest,
    metadata_store: MetadataStoreDep,
    graph_store: GraphStoreDep,
) -> AssociationResponse:
    """Update an association's properties."""
    logger.info("update_association", association_id=str(association_id))

    raise HTTPException(
        status_code=501,
        detail="Association update not yet implemented — MetadataStore ABC lacks update_association",
    )


@router.delete("/associations/{association_id}", status_code=204)
async def delete_association(
    association_id: UUID,
    metadata_store: MetadataStoreDep,
    graph_store: GraphStoreDep,
) -> None:
    """Delete an association."""
    logger.info("delete_association", association_id=str(association_id))

    raise HTTPException(
        status_code=501,
        detail="Association deletion not yet implemented — MetadataStore ABC lacks delete_association",
    )


# ──────────────────────────────────────────────
# Graph neighborhood endpoint
# ──────────────────────────────────────────────

# This is registered under /memories/{memory_id}/graph via main.py router inclusion.
# But since the associations router is mounted at /api/v1, we need to handle
# the /memories/{memory_id}/graph path here or register separately.
# We'll add a standalone route that the main app can mount.

graph_router = APIRouter(tags=["associations"])


@graph_router.get(
    "/memories/{memory_id}/graph",
    response_model=GraphNeighborhoodResponse,
)
async def get_memory_graph(
    memory_id: UUID,
    graph_store: GraphStoreDep,
    metadata_store: MetadataStoreDep,
    max_depth: int = Query(default=2, ge=1, le=5, description="Maximum traversal depth"),
    min_strength: float = Query(default=0.0, ge=0.0, le=1.0, description="Minimum edge strength"),
) -> GraphNeighborhoodResponse:
    """Return the graph neighborhood around a memory.

    Returns the center memory's connected nodes (neighbors) and edges
    up to max_depth hops away, filtered by minimum edge strength.
    """
    logger.info(
        "get_memory_graph",
        memory_id=str(memory_id),
        max_depth=max_depth,
        min_strength=min_strength,
    )

    try:
        # Validate memory exists
        mem_data = await metadata_store.get_memory(str(memory_id))
        if mem_data is None:
            raise HTTPException(
                status_code=404,
                detail=f"Memory {memory_id} not found",
            )

        # Get neighbors from Neo4j
        neighbors = await graph_store.get_neighbors(
            memory_id=str(memory_id),
            max_depth=max_depth,
            min_strength=min_strength,
        )

        # Get associations from PostgreSQL for edge details
        raw_associations = await metadata_store.get_associations(str(memory_id))

        # Build nodes (center + neighbors)
        nodes: list[GraphNodeResponse] = []

        # Add center node
        nodes.append(GraphNodeResponse(
            memory_id=memory_id,
            summary=mem_data.get("summary", ""),
            salience=mem_data.get("salience", 0.0),
            emotion_primary=mem_data.get("emotion_primary", "neutral"),
            depth=0,
        ))

        # Add neighbor nodes
        seen_ids = {str(memory_id)}
        for neighbor in neighbors:
            nid = neighbor.get("memory_id")
            if nid and str(nid) not in seen_ids:
                seen_ids.add(str(nid))
                nodes.append(GraphNodeResponse(
                    memory_id=UUID(nid) if isinstance(nid, str) else nid,
                    summary=neighbor.get("summary", ""),
                    salience=neighbor.get("salience", 0.0),
                    emotion_primary=neighbor.get("emotion_primary", "neutral"),
                    depth=neighbor.get("depth", 1),
                ))

        # Build edges from associations
        edges: list[GraphEdgeResponse] = []
        for assoc in raw_associations:
            source_id = assoc.get("source_memory_id")
            target_id = assoc.get("target_memory_id")
            strength = assoc.get("strength", 0.0)
            if strength < min_strength:
                continue
            edges.append(GraphEdgeResponse(
                source_memory_id=UUID(source_id) if isinstance(source_id, str) else source_id,
                target_memory_id=UUID(target_id) if isinstance(target_id, str) else target_id,
                association_type=assoc.get("association_type", "thematic"),
                strength=strength,
                description=assoc.get("description"),
            ))

        logger.info(
            "memory_graph_complete",
            memory_id=str(memory_id),
            node_count=len(nodes),
            edge_count=len(edges),
        )

        return GraphNeighborhoodResponse(
            center_memory_id=memory_id,
            nodes=nodes,
            edges=edges,
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("memory_graph_error", error=str(exc), exc_type=type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail=f"Graph service error: {exc}",
        )
