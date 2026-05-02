"""
MemBrain — Admin Endpoints

GET /api/v1/admin/stats — System statistics and operational metrics.
"""

from __future__ import annotations

import structlog
from fastapi import APIRouter, HTTPException

from membrain.api.schemas.responses import AdminStatsResponse
from membrain.dependencies import (
    GraphStoreDep,
    KVCacheDep,
    MetadataStoreDep,
    VectorStoreDep,
)

logger = structlog.get_logger(__name__)

router = APIRouter(prefix="/admin", tags=["admin"])


@router.get("/stats", response_model=AdminStatsResponse)
async def get_stats(
    metadata_store: MetadataStoreDep,
    vector_store: VectorStoreDep,
    graph_store: GraphStoreDep,
    kv_cache: KVCacheDep,
) -> AdminStatsResponse:
    """Return system-wide statistics and metrics."""
    logger.info("admin_stats")

    # Stub: in production this would aggregate counts from all backends
    # and return real operational metrics.
    return AdminStatsResponse(
        total_memories=0,
        total_associations=0,
        total_users=0,
        storage_stats={
            "postgres": "not connected" if metadata_store is None else "connected",
            "redis": "not connected" if kv_cache is None else "connected",
            "qdrant": "not connected" if vector_store is None else "connected",
            "neo4j": "not connected" if graph_store is None else "connected",
        },
        retrieval_stats={
            "total_retrievals": 0,
            "avg_latency_ms": 0.0,
        },
    )
