"""
MemBrain — Association Reinforcement

Strengthens existing associations based on co-retrieval patterns.
When two memories are frequently retrieved together, their association
gets stronger — mimicking how human memory strengthens neural pathways
through repeated co-activation.
"""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

import structlog

from membrain.models.enums import AssociationType
from membrain.storage.base import GraphStore, MetadataStore

logger = structlog.get_logger()

# Threshold for creating a new association from co-retrieval alone
# (when no existing association is found but co-retrieval count is very high)
_NEW_ASSOCIATION_CO_COUNT_THRESHOLD = 10


class AssociationReinforcement:
    """Reinforces associations based on co-retrieval patterns.

    When memories A and B are frequently retrieved together (same query_id),
    their association strength increases — simulating Hebbian learning:
    "memories that fire together, wire together."
    """

    async def reinforce_from_retrieval_logs(
        self,
        metadata_store: MetadataStore,
        graph_store: GraphStore,
        user_id: str = "default",
        min_co_count: int = 3,
    ) -> int:
        """Analyze retrieval logs and reinforce co-retrieved associations.

        Steps:
        1. Query co-retrieval counts from retrieval_logs
        2. For pairs co-retrieved >= min_co_count times:
           a. If association exists: strengthen it
           b. If not but co-retrieved many times: create new THEMATIC association
        3. Return count of reinforced/created associations

        Args:
            metadata_store: PostgreSQL metadata store
            graph_store: Neo4j graph store
            user_id: User to analyze
            min_co_count: Minimum co-retrieval count to trigger reinforcement

        Returns:
            Number of associations reinforced or created
        """
        log = logger.bind(user_id=user_id, component="reinforcement")
        log.info("Starting association reinforcement", min_co_count=min_co_count)

        # Step 1: Get co-retrieval counts
        co_retrieval_counts = await metadata_store.get_co_retrieval_counts(
            user_id=user_id,
            min_count=min_co_count,
        )

        if not co_retrieval_counts:
            log.info("No co-retrieved pairs found — skipping reinforcement")
            return 0

        log.info("Found co-retrieved pairs", count=len(co_retrieval_counts))

        reinforced_count = 0

        for memory_id_a, memory_id_b, co_count in co_retrieval_counts:
            # Normalize pair order
            pair = self._normalize_pair(memory_id_a, memory_id_b)
            src_id, tgt_id = pair

            # Step 2a: Check if an association already exists between these memories
            existing_assoc = await self._find_existing_association(
                metadata_store, src_id, tgt_id
            )

            if existing_assoc is not None:
                # Reinforce existing association
                old_strength = existing_assoc.get("strength", 0.5)
                new_strength = min(1.0, old_strength + 0.05 * co_count)
                old_reinforcement_count = existing_assoc.get("reinforcement_count", 0)
                now = datetime.now(timezone.utc)

                # Update in PostgreSQL
                await metadata_store.update_association(
                    existing_assoc["association_id"],
                    {
                        "strength": round(new_strength, 4),
                        "last_reinforced_at": now,
                        "reinforcement_count": old_reinforcement_count + 1,
                    },
                )

                # Update in Neo4j (recreate with updated strength)
                await graph_store.create_association(
                    source_id=src_id,
                    target_id=tgt_id,
                    assoc_type=existing_assoc.get("association_type", "thematic"),
                    strength=round(new_strength, 4),
                    shared_cues=existing_assoc.get("shared_cues", []),
                    description=existing_assoc.get("description"),
                )

                reinforced_count += 1
                log.debug(
                    "Reinforced existing association",
                    association_id=existing_assoc["association_id"],
                    old_strength=old_strength,
                    new_strength=new_strength,
                    co_count=co_count,
                )
            elif co_count >= _NEW_ASSOCIATION_CO_COUNT_THRESHOLD:
                # Step 2b: No existing association, but high co-retrieval
                # Create a new THEMATIC association
                now = datetime.now(timezone.utc)
                association_data = {
                    "association_id": str(uuid4()),
                    "source_memory_id": src_id,
                    "target_memory_id": tgt_id,
                    "association_type": AssociationType.THEMATIC.value,
                    "strength": round(min(1.0, 0.3 + 0.02 * co_count), 4),
                    "shared_cues": [],
                    "description": f"Auto-created from co-retrieval pattern (co-retrieved {co_count} times)",
                    "created_at": now.isoformat(),
                    "last_reinforced_at": now.isoformat(),
                    "reinforcement_count": 1,
                }

                await metadata_store.create_association(association_data)
                await graph_store.create_association(
                    source_id=src_id,
                    target_id=tgt_id,
                    assoc_type=AssociationType.THEMATIC.value,
                    strength=association_data["strength"],
                    shared_cues=[],
                    description=association_data["description"],
                )

                reinforced_count += 1
                log.info(
                    "Created new THEMATIC association from co-retrieval",
                    source=src_id,
                    target=tgt_id,
                    co_count=co_count,
                )
            else:
                log.debug(
                    "Pair below threshold for new association",
                    source=src_id,
                    target=tgt_id,
                    co_count=co_count,
                    min_co_count=min_co_count,
                    new_assoc_threshold=_NEW_ASSOCIATION_CO_COUNT_THRESHOLD,
                )

        log.info(
            "Reinforcement run complete",
            reinforced_count=reinforced_count,
            total_pairs_analyzed=len(co_retrieval_counts),
        )
        return reinforced_count

    async def _find_existing_association(
        self,
        metadata_store: MetadataStore,
        source_id: str,
        target_id: str,
    ) -> dict | None:
        """Find an existing association between two memories (in either direction)."""
        # Check associations from source
        source_assocs = await metadata_store.get_associations(source_id)
        for assoc in source_assocs:
            assoc_pair = self._normalize_pair(
                assoc["source_memory_id"], assoc["target_memory_id"]
            )
            if assoc_pair == self._normalize_pair(source_id, target_id):
                return assoc
        return None

    @staticmethod
    def _normalize_pair(id_a: str, id_b: str) -> tuple[str, str]:
        """Normalize a memory pair so order doesn't matter."""
        return (min(id_a, id_b), max(id_a, id_b))
