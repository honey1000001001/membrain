"""Spreading activation retrieval channel using the memory graph."""

from __future__ import annotations

import structlog

logger = structlog.get_logger(__name__)


class SpreadingActivation:
    """Activates related memories through graph connections."""

    async def spread(
        self,
        seed_memory_ids: list[str],
        user_id: str,
        graph_store,
        max_depth: int = 3,
        decay_rate: float = 0.6,
        threshold: float = 0.1,
    ) -> list[tuple[str, float]]:
        """Spread activation from seed memories through the graph.

        Args:
            seed_memory_ids: Starting memory IDs.
            user_id: Owner of the memories.
            graph_store: GraphStore instance backed by Neo4j.
            max_depth: Maximum traversal depth.
            decay_rate: Multiplicative decay per hop.
            threshold: Minimum activation to propagate.

        Returns:
            List of (memory_id, activation_level) sorted descending by activation.
        """
        log = logger.bind(
            user_id=user_id,
            seed_count=len(seed_memory_ids),
            max_depth=max_depth,
            decay_rate=decay_rate,
            threshold=threshold,
        )
        log.debug("spreading_activation_start")

        if not seed_memory_ids:
            log.debug("spreading_activation_no_seeds")
            return []

        results = await graph_store.spreading_activation(
            seed_ids=seed_memory_ids,
            max_depth=max_depth,
            decay_rate=decay_rate,
            threshold=threshold,
        )

        # graph_store returns list[tuple[str, float]] already sorted
        log.debug("spreading_activation_complete", hit_count=len(results))
        return results
