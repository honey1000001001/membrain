"""
MemBrain — Qdrant Vector Store Implementation

Async vector store using the qdrant-client library.
"""

from __future__ import annotations

import logging
from typing import Any
from uuid import uuid4

from qdrant_client import AsyncQdrantClient, models

from ..config import QdrantConfig
from .base import VectorStore

logger = logging.getLogger(__name__)


class QdrantVectorStore(VectorStore):
    """Qdrant-backed async vector store."""

    def __init__(self, config: QdrantConfig) -> None:
        self._config = config
        self._client: AsyncQdrantClient | None = None

    async def initialize(self) -> None:
        """Create the Qdrant client and ensure the collection exists."""
        self._client = AsyncQdrantClient(
            host=self._config.host,
            port=self._config.port,
            grpc_port=self._config.grpc_port,
            prefer_grpc=False,
            timeout=10,
        )

        collection_name = self._config.collection_name

        # Check if collection already exists
        collections = await self._client.get_collections()
        existing = {c.name for c in collections.collections}

        if collection_name not in existing:
            # Create collection with named vectors for multimodal embeddings
            await self._client.create_collection(
                collection_name=collection_name,
                vectors_config={
                    "text": models.VectorParams(
                        size=1024,
                        distance=models.Distance.COSINE,
                    ),
                    "visual": models.VectorParams(
                        size=768,
                        distance=models.Distance.COSINE,
                    ),
                    "audio": models.VectorParams(
                        size=512,
                        distance=models.Distance.COSINE,
                    ),
                    "fused": models.VectorParams(
                        size=1024,
                        distance=models.Distance.COSINE,
                    ),
                },
                optimizers_config=models.OptimizersConfigDiff(
                    indexing_threshold=20000,
                ),
            )
            # Create payload index on user_id for fast filtering
            await self._client.create_payload_index(
                collection_name=collection_name,
                field_name="user_id",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
            await self._client.create_payload_index(
                collection_name=collection_name,
                field_name="memory_id",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
            await self._client.create_payload_index(
                collection_name=collection_name,
                field_name="memory_level",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
            logger.info("Created Qdrant collection '%s' with multimodal vectors", collection_name)
        else:
            logger.info("Qdrant collection '%s' already exists", collection_name)

    async def upsert(
        self,
        point_id: str,
        vectors: dict[str, list[float]],
        payload: dict[str, Any],
    ) -> None:
        """Insert or update a vector with metadata payload."""
        if self._client is None:
            raise RuntimeError("Store not initialized — call initialize() first")

        await self._client.upsert(
            collection_name=self._config.collection_name,
            points=[
                models.PointStruct(
                    id=point_id,
                    vector=vectors,
                    payload=payload,
                )
            ],
        )
        logger.debug("Upserted point %s with vectors: %s", point_id, list(vectors.keys()))

    async def search(
        self,
        vector: list[float],
        vector_name: str,
        user_id: str,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[str, float, dict[str, Any]]]:
        """Search for similar vectors. Returns (point_id, score, payload)."""
        if self._client is None:
            raise RuntimeError("Store not initialized — call initialize() first")

        # Build filter: always scope to user
        must_conditions = [
            models.FieldCondition(
                key="user_id",
                match=models.MatchValue(value=user_id),
            )
        ]

        if filters:
            if "memory_level" in filters:
                must_conditions.append(
                    models.FieldCondition(
                        key="memory_level",
                        match=models.MatchValue(value=filters["memory_level"]),
                    )
                )
            if "modality_type" in filters:
                must_conditions.append(
                    models.FieldCondition(
                        key="modality_type",
                        match=models.MatchValue(value=filters["modality_type"]),
                    )
                )
            if "min_salience" in filters:
                must_conditions.append(
                    models.FieldCondition(
                        key="salience",
                        range=models.Range(gte=filters["min_salience"]),
                    )
                )
            if "topics" in filters:
                for topic in filters["topics"]:
                    must_conditions.append(
                        models.FieldCondition(
                            key="topics",
                            match=models.MatchValue(value=topic),
                        )
                    )

        query_filter = models.Filter(must=must_conditions)

        results = await self._client.query_points(
            collection_name=self._config.collection_name,
            query=vector,
            using=vector_name,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )

        return [
            (str(point.id), point.score, point.payload or {})
            for point in results.points
        ]

    async def delete(self, point_id: str) -> None:
        """Delete a vector by point ID."""
        if self._client is None:
            raise RuntimeError("Store not initialized — call initialize() first")

        await self._client.delete(
            collection_name=self._config.collection_name,
            points_selector=models.PointIdsList(
                points=[point_id],
            ),
        )
        logger.debug("Deleted Qdrant point %s", point_id)

    async def delete_by_memory_id(self, memory_id: str) -> None:
        """Delete all vectors whose payload memory_id matches."""
        if self._client is None:
            raise RuntimeError("Store not initialized — call initialize() first")

        await self._client.delete(
            collection_name=self._config.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="memory_id",
                            match=models.MatchValue(value=memory_id),
                        )
                    ]
                )
            ),
        )
        logger.debug("Deleted all Qdrant points for memory_id=%s", memory_id)

    async def health_check(self) -> bool:
        """Verify Qdrant connectivity."""
        try:
            if self._client is None:
                return False
            collections = await self._client.get_collections()
            return True
        except Exception as e:
            logger.error("Qdrant health check failed: %s", e)
            return False

    async def close(self) -> None:
        """Close the Qdrant client."""
        if self._client:
            await self._client.close()
            logger.info("Qdrant client closed")
