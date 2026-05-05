"""
MemBrain — Health Check Endpoint

GET /api/v1/health — Returns status of all storage backends with graceful degradation.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import structlog
from fastapi import APIRouter, Request

from membrain.api.schemas.responses import HealthComponent, HealthResponse

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["health"])


async def _check_component(name: str, check_fn: Any) -> HealthComponent:
    """Run a health check with timeout and error handling."""
    start = time.monotonic()
    try:
        result = await asyncio.wait_for(check_fn(), timeout=3.0)
        latency = (time.monotonic() - start) * 1000
        if result:
            return HealthComponent(status="ok", latency_ms=round(latency, 2))
        return HealthComponent(
            status="error",
            message=f"{name} returned unhealthy",
            latency_ms=round(latency, 2),
        )
    except asyncio.TimeoutError:
        latency = (time.monotonic() - start) * 1000
        return HealthComponent(
            status="error",
            message=f"{name} timed out",
            latency_ms=round(latency, 2),
        )
    except Exception as exc:
        latency = (time.monotonic() - start) * 1000
        logger.warning("health_check_failed", component=name, error=str(exc))
        return HealthComponent(
            status="error",
            message=f"{name}: {exc.__class__.__name__}",
            latency_ms=round(latency, 2),
        )


@router.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    """
    Check the health of all storage backends.

    Graceful degradation: if a backend is not configured (None), it is
    reported as an error rather than crashing the endpoint.
    """
    checks: dict[str, Any] = {}

    # Postgres / metadata store
    metadata_store = getattr(request.app.state, "metadata_store", None)
    if metadata_store is not None:
        checks["postgres"] = metadata_store.health_check
    else:
        checks["postgres"] = None

    # Redis / KV cache
    kv_cache = getattr(request.app.state, "kv_cache", None)
    if kv_cache is not None:
        checks["redis"] = kv_cache.health_check
    else:
        checks["redis"] = None

    # Qdrant / vector store
    vector_store = getattr(request.app.state, "vector_store", None)
    if vector_store is not None:
        checks["qdrant"] = vector_store.health_check
    else:
        checks["qdrant"] = None

    # Neo4j / graph store
    graph_store = getattr(request.app.state, "graph_store", None)
    if graph_store is not None:
        checks["neo4j"] = graph_store.health_check
    else:
        checks["neo4j"] = None

    # Run checks concurrently (those that are available)
    async def _run(name: str, fn: Any) -> tuple[str, HealthComponent]:
        if fn is None:
            return name, HealthComponent(
                status="error",
                message=f"{name} not configured",
            )
        return name, await _check_component(name, fn)

    results = await asyncio.gather(*[_run(n, f) for n, f in checks.items()])
    components = {name: comp for name, comp in results}

    overall = "healthy" if all(c.status == "ok" for c in components.values()) else "unhealthy"

    if overall == "unhealthy":
        logger.warning("health_check_unhealthy", components={k: v.status for k, v in components.items()})

    return HealthResponse(
        status=overall,
        version="1.0.0",
        components=components,
    )
