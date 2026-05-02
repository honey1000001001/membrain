"""Emotion-based retrieval channel using valence/arousal proximity."""

from __future__ import annotations

import math

import structlog

from membrain.models import EmotionProfile

logger = structlog.get_logger(__name__)

_MAX_EUCLIDEAN = math.sqrt(8)  # max possible distance when coords in [-2, 2]


class EmotionChannel:
    """Retrieves memories with similar emotional profiles."""

    async def search(
        self,
        query_emotion: EmotionProfile,
        user_id: str,
        metadata_store,
        top_k: int = 5,
    ) -> list[tuple[str, float]]:
        """Search for memories with similar valence/arousal.

        Score = 1.0 - euclidean_distance(query, candidate) / sqrt(8)

        Args:
            query_emotion: The target emotion profile.
            user_id: Owner of the memories.
            metadata_store: MetadataStore instance backed by PostgreSQL.
            top_k: Maximum number of results.

        Returns:
            List of (memory_id, score) tuples sorted descending by score.
        """
        log = logger.bind(user_id=user_id, top_k=top_k)
        log.debug("emotion_search_start")

        q_valence = query_emotion.valence
        q_arousal = query_emotion.arousal

        # Fetch candidate memories ordered by raw distance in PostgreSQL
        candidates = await metadata_store.search_by_emotion(
            user_id=user_id,
            valence=q_valence,
            arousal=q_arousal,
            limit=top_k * 3,
        )

        scored: list[tuple[str, float]] = []
        for mem in candidates:
            mem_emotion: EmotionProfile = mem.get("emotion")
            if mem_emotion is None:
                continue

            distance = math.sqrt(
                (q_valence - mem_emotion.valence) ** 2
                + (q_arousal - mem_emotion.arousal) ** 2
            )
            score = max(0.0, 1.0 - distance / _MAX_EUCLIDEAN)

            memory_id = mem.get("memory_id") or mem.get("id")
            scored.append((str(memory_id), score))

        scored.sort(key=lambda x: x[1], reverse=True)
        results = scored[:top_k]

        log.debug("emotion_search_complete", hit_count=len(results))
        return results
