"""
MemBrain — Neo4j Graph Store Implementation

Async graph store using the neo4j Python async driver.
"""

from __future__ import annotations

import logging
from typing import Any

from neo4j import AsyncGraphDatabase, AsyncDriver, AsyncSession

from ..config import Neo4jConfig
from .base import GraphStore

logger = logging.getLogger(__name__)


class Neo4jGraphStore(GraphStore):
    """Neo4j-backed async graph store."""

    def __init__(self, config: Neo4jConfig) -> None:
        self._config = config
        self._driver: AsyncDriver | None = None

    async def initialize(self) -> None:
        """Create the Neo4j async driver and set up constraints/indexes."""
        self._driver = AsyncGraphDatabase.driver(
            self._config.uri,
            auth=(self._config.user, self._config.password),
            max_connection_lifetime=3600,
            max_connection_pool_size=50,
        )
        # Verify connectivity
        await self._driver.verify_connectivity()

        # Create constraints and indexes
        async with self._driver.session() as session:
            # Unique constraint on memory_id
            await session.run(
                "CREATE CONSTRAINT memory_id_unique IF NOT EXISTS "
                "FOR (m:Memory) REQUIRE m.memory_id IS UNIQUE"
            )
            # Index on user_id for fast lookups
            await session.run(
                "CREATE INDEX memory_user_idx IF NOT EXISTS "
                "FOR (m:Memory) ON (m.user_id)"
            )
            # Index on memory_level
            await session.run(
                "CREATE INDEX memory_level_idx IF NOT EXISTS "
                "FOR (m:Memory) ON (m.memory_level)"
            )
            # Fulltext index on content_text and summary for keyword search
            await session.run(
                "CREATE FULLTEXT INDEX memory_fulltext IF NOT EXISTS "
                "FOR (m:Memory) ON EACH [m.content_text, m.summary]"
            )

        logger.info("Neo4j graph store initialized — constraints and indexes created")

    async def create_memory_node(self, memory_id: str, properties: dict[str, Any]) -> None:
        """Create a Memory node in the graph."""
        if self._driver is None:
            raise RuntimeError("Store not initialized — call initialize() first")

        async with self._driver.session() as session:
            await session.run(
                "MERGE (m:Memory {memory_id: $memory_id}) "
                "SET m += $properties",
                memory_id=memory_id,
                properties=properties,
            )
        logger.debug("Created/updated Neo4j Memory node %s", memory_id)

    async def create_association(
        self,
        source_id: str,
        target_id: str,
        assoc_type: str,
        strength: float,
        shared_cues: list[str],
        description: str | None = None,
    ) -> None:
        """Create an ASSOCIATED edge between two memory nodes."""
        if self._driver is None:
            raise RuntimeError("Store not initialized — call initialize() first")

        async with self._driver.session() as session:
            await session.run(
                "MATCH (a:Memory {memory_id: $source_id}) "
                "MATCH (b:Memory {memory_id: $target_id}) "
                "MERGE (a)-[r:ASSOCIATED {assoc_type: $assoc_type}]->(b) "
                "SET r.strength = $strength, "
                "    r.shared_cues = $shared_cues, "
                "    r.description = $description, "
                "    r.last_reinforced_at = datetime()",
                source_id=source_id,
                target_id=target_id,
                assoc_type=assoc_type,
                strength=strength,
                shared_cues=shared_cues,
                description=description,
            )
        logger.debug(
            "Created association %s -> %s (type=%s, strength=%.2f)",
            source_id, target_id, assoc_type, strength,
        )

    async def get_neighbors(
        self,
        memory_id: str,
        max_depth: int = 1,
        min_strength: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Get neighboring memory nodes up to max_depth hops."""
        if self._driver is None:
            raise RuntimeError("Store not initialized — call initialize() first")

        async with self._driver.session() as session:
            result = await session.run(
                "MATCH (start:Memory {memory_id: $memory_id}) "
                "MATCH path = (start)-[r:ASSOCIATED*1.."
                + str(max_depth)
                + "]-(neighbor:Memory) "
                "WHERE ALL(rel IN relationships(path) WHERE rel.strength >= $min_strength) "
                "RETURN neighbor.memory_id AS memory_id, "
                "       neighbor.summary AS summary, "
                "       neighbor.salience AS salience, "
                "       neighbor.emotion_primary AS emotion_primary, "
                "       length(path) AS depth, "
                "       [rel IN relationships(path) | rel.strength] AS strengths, "
                "       [rel IN relationships(path) | rel.assoc_type] AS types",
                memory_id=memory_id,
                min_strength=min_strength,
            )

            neighbors = []
            async for record in result:
                strengths = record.get("strengths", [])
                # Aggregate strength as product of all hops
                agg_strength = 1.0
                for s in strengths:
                    agg_strength *= s

                neighbors.append({
                    "memory_id": record["memory_id"],
                    "summary": record.get("summary", ""),
                    "salience": record.get("salience", 0.0),
                    "emotion_primary": record.get("emotion_primary", "neutral"),
                    "depth": record["depth"],
                    "association_types": record.get("types", []),
                    "aggregate_strength": agg_strength,
                })

            return neighbors

    async def spreading_activation(
        self,
        seed_ids: list[str],
        max_depth: int = 3,
        decay_rate: float = 0.6,
        threshold: float = 0.1,
    ) -> list[tuple[str, float]]:
        """Run spreading activation from seed nodes. Returns (memory_id, activation).

        Uses BFS traversal with exponential decay.
        """
        if self._driver is None:
            raise RuntimeError("Store not initialized — call initialize() first")

        async with self._driver.session() as session:
            # Use Cypher to compute spreading activation
            result = await session.run(
                "UNWIND $seed_ids AS seed_id "
                "MATCH (seed:Memory {memory_id: seed_id}) "
                "CALL { "
                "  WITH seed "
                "  MATCH path = (seed)-[r:ASSOCIATED*1.." + str(max_depth) + "]-(target:Memory) "
                "  WITH target, path, "
                "       reduce(s = 1.0, rel IN relationships(path) | s * rel.strength) AS raw_activation, "
                "       length(path) AS depth "
                "  WITH target, raw_activation * (1.0 / ($decay ^ depth)) AS activation "
                "  WHERE activation >= $threshold "
                "  RETURN target.memory_id AS memory_id, activation "
                "} "
                "RETURN memory_id, max(activation) AS activation "
                "ORDER BY activation DESC",
                seed_ids=seed_ids,
                decay=decay_rate,
                threshold=threshold,
            )

            activations = []
            async for record in result:
                activations.append((record["memory_id"], record["activation"]))

            return activations

    async def delete_memory(self, memory_id: str) -> int:
        """Delete a memory node and all its edges. Returns number of edges removed."""
        if self._driver is None:
            raise RuntimeError("Store not initialized — call initialize() first")

        async with self._driver.session() as session:
            result = await session.run(
                "MATCH (m:Memory {memory_id: $memory_id}) "
                "DETACH DELETE m "
                "RETURN count(*) AS deleted",
                memory_id=memory_id,
            )
            record = await result.single()
            deleted = record["deleted"] if record else 0
            logger.debug("Deleted Neo4j Memory node %s (edges removed implicitly)", memory_id)
            return deleted

    async def update_node_properties(self, memory_id: str, properties: dict[str, Any]) -> None:
        """Update properties on a memory node."""
        if self._driver is None:
            raise RuntimeError("Store not initialized — call initialize() first")

        async with self._driver.session() as session:
            await session.run(
                "MATCH (m:Memory {memory_id: $memory_id}) "
                "SET m += $properties",
                memory_id=memory_id,
                properties=properties,
            )
        logger.debug("Updated Neo4j node %s properties: %s", memory_id, list(properties.keys()))

    async def health_check(self) -> bool:
        """Verify Neo4j connectivity."""
        try:
            if self._driver is None:
                return False
            await self._driver.verify_connectivity()
            return True
        except Exception as e:
            logger.error("Neo4j health check failed: %s", e)
            return False

    async def close(self) -> None:
        """Close the Neo4j driver."""
        if self._driver:
            await self._driver.close()
            logger.info("Neo4j driver closed")
