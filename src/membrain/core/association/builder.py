"""
MemBrain — Association Builder

Creates and manages associations (edges) between memories in the graph.
Supports temporal, semantic, entity-shared, and other association types.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import UUID

import structlog

from membrain.models.association import Association
from membrain.models.enums import AssociationType
from membrain.models.memory import MemoryRecord
from membrain.core.association.strength import cosine_similarity

logger = structlog.get_logger()


class AssociationBuilder:
    """Builds associations between memories."""

    def __init__(
        self,
        temporal_window_minutes: int = 60,
        semantic_similarity_threshold: float = 0.7,
    ) -> None:
        self._temporal_window = timedelta(minutes=temporal_window_minutes)
        self._semantic_threshold = semantic_similarity_threshold

    def build_temporal(
        self,
        source: MemoryRecord,
        target: MemoryRecord,
    ) -> Association | None:
        """Create a temporal association if memories are within the time window.

        Strength decays linearly with time distance.
        """
        time_diff = abs(
            (source.created_at - target.created_at).total_seconds()
        )
        window_seconds = self._temporal_window.total_seconds()

        if time_diff > window_seconds:
            return None

        # Strength decays linearly: 1.0 at t=0, 0.0 at t=window
        strength = max(0.0, 1.0 - (time_diff / window_seconds))

        return Association(
            source_memory_id=source.memory_id,
            target_memory_id=target.memory_id,
            association_type=AssociationType.TEMPORAL,
            strength=round(strength, 4),
            description="Temporal proximity",
        )

    def build_semantic(
        self,
        source: MemoryRecord,
        target: MemoryRecord,
    ) -> Association | None:
        """Create a semantic association if cosine similarity exceeds threshold."""
        if not source.embeddings.fused or not target.embeddings.fused:
            return None

        sim = cosine_similarity(source.embeddings.fused, target.embeddings.fused)

        if sim < self._semantic_threshold:
            return None

        return Association(
            source_memory_id=source.memory_id,
            target_memory_id=target.memory_id,
            association_type=AssociationType.THEMATIC,
            strength=round(sim, 4),
            description="Semantic similarity",
        )

    def build_entity_shared(
        self,
        source: MemoryRecord,
        target: MemoryRecord,
    ) -> Association | None:
        """Create an entity-shared association if memories share entities."""
        source_entities = {e.name for e in source.cues.entities}
        target_entities = {e.name for e in target.cues.entities}

        shared = source_entities & target_entities
        if not shared:
            return None

        # Strength proportional to Jaccard-like overlap
        union = source_entities | target_entities
        strength = len(shared) / len(union) if union else 0.0

        return Association(
            source_memory_id=source.memory_id,
            target_memory_id=target.memory_id,
            association_type=AssociationType.ENTITY_SHARED,
            strength=round(min(1.0, strength * 1.5), 4),  # Boost shared entities
            shared_cues=sorted(shared),
            description=f"Shared entities: {', '.join(sorted(shared))}",
        )

    def discover(
        self,
        source: MemoryRecord,
        candidates: list[MemoryRecord],
    ) -> list[Association]:
        """Discover all valid associations between source and candidate memories."""
        associations: list[Association] = []

        for candidate in candidates:
            if candidate.memory_id == source.memory_id:
                continue

            temporal = self.build_temporal(source, candidate)
            if temporal:
                associations.append(temporal)

            semantic = self.build_semantic(source, candidate)
            if semantic:
                associations.append(semantic)

            entity = self.build_entity_shared(source, candidate)
            if entity:
                associations.append(entity)

        return associations
