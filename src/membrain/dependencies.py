"""
MemBrain — FastAPI Dependency Injection

Provides dependency injection functions for all storage backends and LLM services.
Singletons are created lazily on first request and reused thereafter.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import AsyncGenerator

from fastapi import Depends, HTTPException

from .config import Settings, load_settings
from .security.auth import APIKeyAuth
from .security.encryption import MemoryEncryption
from .security.privacy import PrivacyManager
from .llm.base import EmbeddingAdapter, LLMAdapter
from .llm.factory import create_embedding_adapter, create_llm_adapter
from .storage.archive_store_impl import SQLiteArchiveStore
from .storage.base import (
    ArchiveStore,
    GraphStore,
    KeyValueCache,
    MetadataStore,
    VectorStore,
)
from .storage.file_store import FileStore
from .storage.neo4j_store import Neo4jGraphStore
from .storage.postgres_store import PostgresMetadataStore
from .storage.qdrant_store import QdrantVectorStore
from .storage.redis_cache import RedisCache

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Settings
# ──────────────────────────────────────────────

@lru_cache
def get_settings() -> Settings:
    """Get the application settings (cached singleton)."""
    return load_settings()


# ──────────────────────────────────────────────
# Storage singletons
# ──────────────────────────────────────────────

_postgres_store: PostgresMetadataStore | None = None
_redis_cache: RedisCache | None = None
_qdrant_store: QdrantVectorStore | None = None
_neo4j_store: Neo4jGraphStore | None = None
_file_store: FileStore | None = None
_archive_store: SQLiteArchiveStore | None = None

# LLM singletons
_llm_adapter: LLMAdapter | None = None
_embedding_adapter: EmbeddingAdapter | None = None

# Security singletons
_encryption: MemoryEncryption | None = None
_auth: APIKeyAuth | None = None
_privacy_manager: PrivacyManager | None = None


# ──────────────────────────────────────────────
# FastAPI dependency functions
# ──────────────────────────────────────────────

async def get_metadata_store() -> MetadataStore:
    """Dependency: PostgreSQL metadata store."""
    global _postgres_store
    if _postgres_store is None:
        settings = get_settings()
        _postgres_store = PostgresMetadataStore(settings.storage.postgres)
        try:
            await _postgres_store.initialize()
        except Exception as exc:
            logger.warning("Failed to initialize PostgreSQL: %s", exc)
            _postgres_store = None
            raise HTTPException(status_code=503, detail=f"PostgreSQL unavailable: {exc}")
    return _postgres_store


async def get_cache() -> KeyValueCache:
    """Dependency: Redis key-value cache."""
    global _redis_cache
    if _redis_cache is None:
        settings = get_settings()
        _redis_cache = RedisCache(settings.storage.redis)
        try:
            await _redis_cache.initialize()
        except Exception as exc:
            logger.warning("Failed to initialize Redis: %s", exc)
            _redis_cache = None
            raise HTTPException(status_code=503, detail=f"Redis unavailable: {exc}")
    return _redis_cache


async def get_vector_store() -> VectorStore:
    """Dependency: Qdrant vector store."""
    global _qdrant_store
    if _qdrant_store is None:
        settings = get_settings()
        _qdrant_store = QdrantVectorStore(settings.storage.qdrant)
        try:
            await _qdrant_store.initialize()
        except Exception as exc:
            logger.warning("Failed to initialize Qdrant: %s", exc)
            _qdrant_store = None
            raise HTTPException(status_code=503, detail=f"Qdrant unavailable: {exc}")
    return _qdrant_store


async def get_graph_store() -> GraphStore:
    """Dependency: Neo4j graph store."""
    global _neo4j_store
    if _neo4j_store is None:
        settings = get_settings()
        _neo4j_store = Neo4jGraphStore(settings.storage.neo4j)
        try:
            await _neo4j_store.initialize()
        except Exception as exc:
            logger.warning("Failed to initialize Neo4j: %s", exc)
            _neo4j_store = None
            raise HTTPException(status_code=503, detail=f"Neo4j unavailable: {exc}")
    return _neo4j_store


async def get_file_store() -> FileStore:
    """Dependency: local file storage for media."""
    global _file_store
    if _file_store is None:
        _file_store = FileStore()
    return _file_store


async def get_archive_store() -> ArchiveStore:
    """Dependency: SQLite archive store for cold storage."""
    global _archive_store
    if _archive_store is None:
        settings = get_settings()
        _archive_store = SQLiteArchiveStore()
        await _archive_store.initialize()
    return _archive_store


async def get_llm_adapter() -> LLMAdapter:
    """Dependency: LLM adapter."""
    global _llm_adapter
    if _llm_adapter is None:
        settings = get_settings()
        _llm_adapter = create_llm_adapter(settings.llm)
    return _llm_adapter


async def get_embedding_adapter() -> EmbeddingAdapter:
    """Dependency: Embedding adapter."""
    global _embedding_adapter
    if _embedding_adapter is None:
        settings = get_settings()
        _embedding_adapter = create_embedding_adapter(settings.embedding)
    return _embedding_adapter


def get_encryption() -> MemoryEncryption:
    """Dependency: Memory encryption (lazy singleton from master_key)."""
    global _encryption
    if _encryption is None:
        settings = get_settings()
        _encryption = MemoryEncryption(settings.app.master_key)
    return _encryption


def get_auth() -> APIKeyAuth:
    """Dependency: API key authentication (lazy singleton from api_key)."""
    global _auth
    if _auth is None:
        settings = get_settings()
        _auth = APIKeyAuth(settings.app.api_key)
    return _auth


def get_privacy_manager() -> PrivacyManager:
    """Dependency: Privacy manager."""
    global _privacy_manager
    if _privacy_manager is None:
        _privacy_manager = PrivacyManager()
    return _privacy_manager


# ──────────────────────────────────────────────
# Typed dependency aliases (used by route functions)
# ──────────────────────────────────────────────

from typing import Annotated

MetadataStoreDep = Annotated[MetadataStore, Depends(get_metadata_store)]
VectorStoreDep = Annotated[VectorStore, Depends(get_vector_store)]
GraphStoreDep = Annotated[GraphStore, Depends(get_graph_store)]
KVCacheDep = Annotated[KeyValueCache, Depends(get_cache)]
LLMAdapterDep = Annotated[LLMAdapter, Depends(get_llm_adapter)]
EmbeddingAdapterDep = Annotated[EmbeddingAdapter, Depends(get_embedding_adapter)]
EncryptionDep = Annotated[MemoryEncryption, Depends(get_encryption)]
AuthDep = Annotated[APIKeyAuth, Depends(get_auth)]
PrivacyManagerDep = Annotated[PrivacyManager, Depends(get_privacy_manager)]


# ──────────────────────────────────────────────
# Composite dependency for convenience
# ──────────────────────────────────────────────

class StorageServices:
    """Container for all storage services — convenient for routes that need multiple."""

    def __init__(
        self,
        metadata: MetadataStore,
        cache: KeyValueCache,
        vector: VectorStore,
        graph: GraphStore,
        files: FileStore,
        archive: ArchiveStore,
    ) -> None:
        self.metadata = metadata
        self.cache = cache
        self.vector = vector
        self.graph = graph
        self.files = files
        self.archive = archive


async def get_storage_services(
    metadata: MetadataStore = Depends(get_metadata_store),
    cache: KeyValueCache = Depends(get_cache),
    vector: VectorStore = Depends(get_vector_store),
    graph: GraphStore = Depends(get_graph_store),
    files: FileStore = Depends(get_file_store),
    archive: ArchiveStore = Depends(get_archive_store),
) -> StorageServices:
    """Dependency: all storage services bundled together."""
    return StorageServices(
        metadata=metadata,
        cache=cache,
        vector=vector,
        graph=graph,
        files=files,
        archive=archive,
    )


# ──────────────────────────────────────────────
# Lifecycle management (called from app startup/shutdown)
# ──────────────────────────────────────────────

async def initialize_all_services() -> None:
    """Initialize all storage backends. Call on application startup."""
    settings = get_settings()

    global _postgres_store, _redis_cache, _qdrant_store, _neo4j_store, _file_store, _archive_store

    _postgres_store = PostgresMetadataStore(settings.storage.postgres)
    await _postgres_store.initialize()

    _redis_cache = RedisCache(settings.storage.redis)
    await _redis_cache.initialize()

    _qdrant_store = QdrantVectorStore(settings.storage.qdrant)
    await _qdrant_store.initialize()

    _neo4j_store = Neo4jGraphStore(settings.storage.neo4j)
    await _neo4j_store.initialize()

    _file_store = FileStore()
    _archive_store = SQLiteArchiveStore()
    await _archive_store.initialize()

    logger.info("All storage services initialized successfully")


async def shutdown_all_services() -> None:
    """Close all storage backends. Call on application shutdown."""
    global _postgres_store, _redis_cache, _qdrant_store, _neo4j_store, _archive_store

    if _postgres_store:
        await _postgres_store.close()
        _postgres_store = None

    if _redis_cache:
        await _redis_cache.close()
        _redis_cache = None

    if _qdrant_store:
        await _qdrant_store.close()
        _qdrant_store = None

    if _neo4j_store:
        await _neo4j_store.close()
        _neo4j_store = None

    if _archive_store:
        await _archive_store.close()
        _archive_store = None

    logger.info("All storage services shut down")


async def health_check_all() -> dict[str, bool]:
    """Run health checks on all services. Returns service -> status map."""
    results: dict[str, bool] = {}

    for name, getter in [
        ("postgres", get_metadata_store),
        ("redis", get_cache),
        ("qdrant", get_vector_store),
        ("neo4j", get_graph_store),
        ("files", get_file_store),
        ("archive", get_archive_store),
    ]:
        try:
            service = await getter()
            results[name] = await service.health_check()
        except Exception as e:
            logger.error("Health check failed for %s: %s", name, e)
            results[name] = False

    return results
