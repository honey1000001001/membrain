"""Cue-based retrieval channel using metadata matching in PostgreSQL."""

from __future__ import annotations

import structlog

from membrain.models import MemoryCues

logger = structlog.get_logger(__name__)


class CueChannel:
    """Retrieves memories by matching structured cues against metadata."""

    async def search(
        self,
        query_cues: MemoryCues,
        user_id: str,
        metadata_store,
        top_k: int = 10,
    ) -> list[tuple[str, float]]:
        """Search for memories matching query cues.

        Scoring formula (weights):
            topic_overlap  * 0.35
          + emotion_tag_overlap * 0.25
          + scene_similarity    * 0.20
          + entity_overlap      * 0.20

        Args:
            query_cues: The structured cues to match against.
            user_id: Owner of the memories.
            metadata_store: MetadataStore instance backed by PostgreSQL.
            top_k: Maximum number of results.

        Returns:
            List of (memory_id, score) tuples sorted descending by score.
        """
        log = logger.bind(user_id=user_id, top_k=top_k)
        log.debug("cue_search_start")

        # Build query components
        query_topics: list[str] = list(query_cues.topics) if query_cues.topics else []
        query_emotion_tags: list[str] = list(query_cues.emotion_tags) if query_cues.emotion_tags else []
        query_entity_names: list[str] = (
            [e.name for e in query_cues.entities] if query_cues.entities else []
        )
        query_scene: str | None = query_cues.scene

        # Fetch candidate memories from PostgreSQL with GIN index overlap on topics.
        candidates = await metadata_store.search_by_cues(
            user_id=user_id,
            topics=query_topics,
            emotion_tags=query_emotion_tags,
            entity_names=query_entity_names,
            scene=query_scene,
            limit=top_k * 5,  # over-fetch for re-ranking
        )

        scored: list[tuple[str, float]] = []
        for mem in candidates:
            mem_cues: MemoryCues = mem.get("cues")

            # --- topic overlap (Jaccard-like) ---
            mem_topics = set(mem_cues.topics) if mem_cues and mem_cues.topics else set()
            topic_score = 0.0
            if query_topics and mem_topics:
                topic_score = len(set(query_topics) & mem_topics) / max(
                    len(set(query_topics) | mem_topics), 1
                )

            # --- emotion tag overlap ---
            mem_tags = set(mem_cues.emotion_tags) if mem_cues and mem_cues.emotion_tags else set()
            tag_score = 0.0
            if query_emotion_tags and mem_tags:
                tag_score = len(set(query_emotion_tags) & mem_tags) / max(
                    len(set(query_emotion_tags) | mem_tags), 1
                )

            # --- scene similarity (simple substring / trigram placeholder) ---
            scene_score = 0.0
            if query_scene and mem_cues and mem_cues.scene:
                q_lower = query_scene.lower()
                m_lower = mem_cues.scene.lower()
                if q_lower == m_lower:
                    scene_score = 1.0
                elif q_lower in m_lower or m_lower in q_lower:
                    scene_score = 0.5
                # trigram-based similarity could be added here via pg_trgm

            # --- entity overlap ---
            mem_entities = set(
                e.name for e in mem_cues.entities
            ) if mem_cues and mem_cues.entities else set()
            entity_score = 0.0
            if query_entity_names and mem_entities:
                entity_score = len(set(query_entity_names) & mem_entities) / max(
                    len(set(query_entity_names) | mem_entities), 1
                )

            final = (
                topic_score * 0.35
                + tag_score * 0.25
                + scene_score * 0.20
                + entity_score * 0.20
            )

            if final > 0:
                memory_id = mem.get("memory_id") or mem.get("id")
                scored.append((str(memory_id), final))

        # Sort descending and truncate
        scored.sort(key=lambda x: x[1], reverse=True)
        results = scored[:top_k]

        log.debug("cue_search_complete", hit_count=len(results))
        return results
