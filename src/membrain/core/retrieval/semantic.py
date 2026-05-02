"""Semantic retrieval channel using vector similarity search."""

from __future__ import annotations

import structlog

logger = structlog.get_logger(__name__)


class SemanticChannel:
    """Retrieves memories by semantic similarity via dense vector search."""

    async def search(
        self,
        query_embedding: list[float],
        user_id: str,
        vector_store,
        top_k: int = 10,
        filters: dict | None = None,
    ) -> list[tuple[str, float]]:
        """Search for semantically similar memories.

        Args:
            query_embedding: The query vector (1024d fused embedding).
            user_id: Owner of the memories.
            vector_store: VectorStore instance backed by Qdrant.
            top_k: Maximum number of results.
            filters: Optional additional payload filters.

        Returns:
            List of (memory_id, similarity_score) tuples sorted descending by score.
        """
        payload_filter: dict = {"user_id": user_id}
        if filters:
            payload_filter.update(filters)

        log = logger.bind(user_id=user_id, top_k=top_k, vector_name="fused")
        log.debug("semantic_search_start")

        results = await vector_store.search(
            vector=query_embedding,
            vector_name="fused",
            user_id=user_id,
            top_k=top_k,
            filters=payload_filter if payload_filter else None,
        )

        hits: list[tuple[str, float]] = [
            (point_id, score) for point_id, score, _payload in results
        ]

        log.debug("semantic_search_complete", hit_count=len(hits))
        return hits
