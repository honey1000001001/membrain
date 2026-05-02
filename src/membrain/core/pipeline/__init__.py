"""
MemBrain — Memory Pipeline

Orchestrates memory creation, embedding generation, LLM enrichment,
storage persistence, and association building.
"""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

import structlog

from membrain.llm.base import EmbeddingAdapter, LLMAdapter
from membrain.models.cues import Entity, MemoryCues
from membrain.models.emotion import EmotionProfile
from membrain.models.enums import SourceType
from membrain.models.memory import EmbeddingSet, MemoryRecord
from membrain.storage.base import GraphStore, MetadataStore, VectorStore

logger = structlog.get_logger(__name__)


class MemoryPipeline:
    """End-to-end memory creation pipeline.

    1. Build a MemoryRecord from raw input
    2. Generate embeddings via the embedding adapter
    3. Enrich with LLM (summary, emotion, entities) — gracefully degrade on failure
    4. Persist to metadata store (PostgreSQL), vector store (Qdrant), graph store (Neo4j)
    5. Return the fully populated MemoryRecord
    """

    async def process(
        self,
        text: str,
        source_type: SourceType = SourceType.CONVERSATION,
        user_id: str = "default",
        conversation_id: str | None = None,
        turn_index: int | None = None,
        metadata_store: MetadataStore | None = None,
        vector_store: VectorStore | None = None,
        graph_store: GraphStore | None = None,
        llm_adapter: LLMAdapter | None = None,
        embedding_adapter: EmbeddingAdapter | None = None,
    ) -> MemoryRecord:
        """Run the full memory creation pipeline and return the MemoryRecord."""

        memory = MemoryRecord(
            content_text=text,
            source_type=source_type,
            user_id=user_id,
            conversation_id=conversation_id,
            turn_index=turn_index,
        )

        # --- Step 1: Generate embeddings ---
        embedding_vec: list[float] | None = None
        if embedding_adapter is not None:
            try:
                vectors = await embedding_adapter.encode_text([text])
                if vectors:
                    embedding_vec = vectors[0]
                    memory.embeddings = EmbeddingSet(text=embedding_vec, fused=embedding_vec)
                    logger.debug("embeddings_generated", dimension=len(embedding_vec))
            except Exception as exc:
                logger.warning("embedding_generation_failed", error=str(exc))

        # --- Step 2: LLM enrichment (summary, emotion, entities) ---
        if llm_adapter is not None:
            try:
                enrichment = await self._enrich_with_llm(text, llm_adapter)
                memory.summary = enrichment.get("summary", "")
                memory.salience = enrichment.get("salience", 0.5)

                # Emotion
                emotion_data = enrichment.get("emotion", {})
                if emotion_data:
                    memory.emotion = EmotionProfile(
                        primary=emotion_data.get("primary", "neutral"),
                        secondary=emotion_data.get("secondary"),
                        valence=emotion_data.get("valence", 0.0),
                        arousal=emotion_data.get("arousal", 0.0),
                        intensity=emotion_data.get("intensity", 0.0),
                    )

                # Entities
                entities_raw = enrichment.get("entities", [])
                if entities_raw:
                    memory.cues.entities = [
                        Entity(
                            name=e.get("name", ""),
                            entity_type=e.get("entity_type", "其他"),
                            confidence=e.get("confidence", 1.0),
                        )
                        for e in entities_raw
                        if e.get("name")
                    ]

                # Topics
                topics = enrichment.get("topics", [])
                if topics:
                    memory.cues.topics = topics

                logger.debug(
                    "llm_enrichment_done",
                    summary_len=len(memory.summary),
                    entity_count=len(memory.cues.entities),
                )
            except Exception as exc:
                logger.warning("llm_enrichment_failed", error=str(exc))
                # Graceful degradation: keep basic metadata
                memory.summary = text[:200] if text else ""

        # --- Step 3: Persist to metadata store (PostgreSQL) ---
        if metadata_store is not None:
            try:
                record_dict = memory.model_dump(mode="json")
                record_dict["memory_id"] = str(memory.memory_id)
                await metadata_store.create_memory(record_dict)
                logger.debug("memory_saved_postgres", memory_id=str(memory.memory_id))
            except Exception as exc:
                logger.error("memory_save_postgres_failed", error=str(exc))

        # --- Step 4: Upsert vectors to Qdrant ---
        if vector_store is not None and embedding_vec is not None:
            try:
                vectors: dict[str, list[float]] = {"fused": embedding_vec}
                if memory.embeddings.text:
                    vectors["text"] = memory.embeddings.text
                payload = {
                    "memory_id": str(memory.memory_id),
                    "user_id": memory.user_id,
                    "source_type": memory.source_type.value,
                }
                await vector_store.upsert(
                    point_id=str(memory.memory_id),
                    vectors=vectors,
                    payload=payload,
                )
                logger.debug("memory_upserted_qdrant", memory_id=str(memory.memory_id))
            except Exception as exc:
                logger.error("memory_upsert_qdrant_failed", error=str(exc))

        # --- Step 5: Create node in Neo4j ---
        if graph_store is not None:
            try:
                props = {
                    "memory_id": str(memory.memory_id),
                    "user_id": memory.user_id,
                    "source_type": memory.source_type.value,
                    "salience": memory.salience,
                    "created_at": memory.created_at.isoformat(),
                }
                await graph_store.create_memory_node(
                    memory_id=str(memory.memory_id),
                    properties=props,
                )
                logger.debug("memory_node_created_neo4j", memory_id=str(memory.memory_id))
            except Exception as exc:
                logger.error("memory_node_neo4j_failed", error=str(exc))

        return memory

    async def _enrich_with_llm(
        self, text: str, llm_adapter: LLMAdapter
    ) -> dict[str, Any]:
        """Use LLM to extract summary, emotion, entities, salience."""
        prompt = f"""Analyze the following memory text and extract structured metadata.
Return a JSON object with exactly these keys:
- "summary": a one-sentence summary (string)
- "emotion": {{"primary": str, "secondary": str|null, "valence": float(-1~1), "arousal": float(0~1), "intensity": float(0~1)}}
- "entities": [{{"name": str, "entity_type": str("人物"|"地点"|"组织"|"事件"|"作品"|"其他"), "confidence": float(0~1)}}]
- "topics": [str] (1-5 key topics)
- "salience": float(0~1) (how important/memorable)

Memory text:
{text}

Respond with ONLY the JSON object, no markdown fences or explanations."""

        try:
            result = await llm_adapter.generate(
                prompt=prompt,
                system_prompt="You are a memory analysis assistant. Extract structured metadata from text. Respond with valid JSON only.",
                temperature=0.1,
                max_tokens=1024,
            )
            # Strip markdown fences if present
            result = result.strip()
            if result.startswith("```"):
                lines = result.split("\n")
                result = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
                result = result.strip()

            return json.loads(result)
        except (json.JSONDecodeError, Exception) as exc:
            logger.warning("llm_enrichment_parse_failed", error=str(exc))
            return {}
