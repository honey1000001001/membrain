"""
MemBrain — FastAPI Application Entry Point

Main application with lifespan management, CORS, error handlers,
request logging middleware, and OpenAPI documentation.

Importable as: membrain.main:app
"""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

import structlog
import uvicorn
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from membrain.api.schemas.responses import ErrorDetail, ErrorResponse
from membrain.config import Settings, load_settings

logger = structlog.get_logger(__name__)


# ──────────────────────────────────────────────
# Lifespan
# ──────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan handler.

    Startup: initialise storage backends and adapters (stored on app.state).
    Shutdown: gracefully close connections.
    """
    settings: Settings = load_settings()
    app.state.settings = settings

    _configure_structlog(settings)

    logger.info(
        "startup_begin",
        env=settings.app.env,
        host=settings.app.host,
        port=settings.app.port,
    )

    # ── Storage backends ──────────────────────
    # These will be wired up with real implementations as they are built.
    # For now they remain None — all endpoints gracefully degrade.
    app.state.metadata_store = None   # PostgreSQL
    app.state.vector_store = None     # Qdrant
    app.state.graph_store = None      # Neo4j
    app.state.kv_cache = None         # Redis
    app.state.archive_store = None    # Archive (SQLite)

    # ── LLM / Embedding adapters ─────────────
    app.state.llm_adapter = None
    app.state.embedding_adapter = None

    # TODO: attempt to connect each backend with retry / timeout
    # and set app.state.* accordingly.

    logger.info("startup_complete")

    yield  # ── application is running ─────────

    # ── Shutdown ──────────────────────────────
    logger.info("shutdown_begin")

    # Close any open connections
    for attr in ("metadata_store", "vector_store", "graph_store", "kv_cache", "archive_store"):
        store = getattr(app.state, attr, None)
        if store is not None and hasattr(store, "close"):
            try:
                await store.close()
                logger.info("store_closed", store=attr)
            except Exception as exc:
                logger.warning("store_close_error", store=attr, error=str(exc))

    logger.info("shutdown_complete")


# ──────────────────────────────────────────────
# Structlog configuration
# ──────────────────────────────────────────────

def _configure_structlog(settings: Settings) -> None:
    """Configure structlog processors and output format."""
    import logging

    log_level = settings.app.log_level.upper()
    numeric_level = getattr(logging, log_level, logging.INFO)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.StackInfoRenderer(),
            structlog.dev.set_exc_info,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.dev.ConsoleRenderer() if settings.app.env == "development"
            else structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(numeric_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


# ──────────────────────────────────────────────
# Application factory
# ──────────────────────────────────────────────

def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""

    application = FastAPI(
        title="MemBrain — Associative Memory Engine",
        description=(
            "MemBrain is a bio-inspired associative memory engine for AI agents. "
            "It provides multi-modal memory storage, retrieval, and association "
            "capabilities modeled after human memory processes."
        ),
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        openapi_tags=[
            {"name": "health", "description": "Health and readiness checks"},
            {"name": "memories", "description": "Memory CRUD operations"},
            {"name": "retrieval", "description": "Multi-channel memory retrieval"},
            {"name": "associations", "description": "Association management"},
            {"name": "admin", "description": "Administrative operations"},
        ],
    )

    # ── CORS ──────────────────────────────────
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # tighten in production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ── Request logging middleware ─────────────
    @application.middleware("http")
    async def request_logging_middleware(request: Request, call_next: Any) -> Any:
        """Log every request with timing and status."""
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id)

        start = time.monotonic()
        logger.info(
            "request_started",
            method=request.method,
            path=request.url.path,
            query=str(request.url.query) if request.url.query else None,
            client=request.client.host if request.client else None,
        )

        response = await call_next(request)

        elapsed = (time.monotonic() - start) * 1000
        logger.info(
            "request_finished",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            elapsed_ms=round(elapsed, 2),
        )

        response.headers["X-Request-ID"] = request_id
        response.headers["X-Response-Time"] = f"{elapsed:.2f}ms"
        return response

    # ── Global error handlers ─────────────────

    @application.exception_handler(ValueError)
    async def value_error_handler(request: Request, exc: ValueError) -> JSONResponse:
        logger.warning("validation_error", error=str(exc))
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=ErrorResponse(
                error=ErrorDetail(code="VALIDATION_ERROR", message=str(exc))
            ).model_dump(),
        )

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.error("unhandled_exception", error=str(exc), exc_type=type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=ErrorResponse(
                error=ErrorDetail(
                    code="INTERNAL_ERROR",
                    message="An unexpected error occurred",
                    details={"type": type(exc).__name__} if getattr(getattr(application.state, "settings", None), "app", None) and application.state.settings.app.env == "development" else None,
                )
            ).model_dump(),
        )

    # ── Register routers ──────────────────────
    _register_routers(application)

    return application


def _register_routers(app: FastAPI) -> None:
    """Register all v1 API routers under /api/v1."""
    from membrain.api.v1.health import router as health_router
    from membrain.api.v1.memories import router as memories_router
    from membrain.api.v1.retrieval import router as retrieval_router
    from membrain.api.v1.admin import router as admin_router
    from membrain.api.v1.associations import router as associations_router
    from membrain.api.v1.associations import graph_router

    prefix = "/api/v1"

    app.include_router(health_router, prefix=prefix)
    app.include_router(memories_router, prefix=f"{prefix}/memories")
    app.include_router(retrieval_router, prefix=f"{prefix}/memories")
    app.include_router(admin_router, prefix=prefix)
    app.include_router(associations_router, prefix=prefix)
    app.include_router(graph_router, prefix=prefix)


# ──────────────────────────────────────────────
# Module-level app instance (importable as membrain.main:app)
# ──────────────────────────────────────────────

app = create_app()


# ──────────────────────────────────────────────
# Direct execution
# ──────────────────────────────────────────────

if __name__ == "__main__":
    settings = load_settings()
    uvicorn.run(
        "membrain.main:app",
        host=settings.app.host,
        port=settings.app.port,
        reload=settings.app.env == "development",
        log_level=settings.app.log_level,
    )
