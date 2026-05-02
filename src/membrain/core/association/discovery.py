"""
MemBrain — Association Discovery Engine

Periodic batch job that discovers new associations between memories
by combining vector similarity search with LLM-based relation analysis.

Designed for daily execution (e.g. Celery beat at 00:00).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import UUID, uuid4

import structlog
from pydantic import BaseModel, Field

from membrain.config import AssociationConfig
from membrain.llm.base import EmbeddingAdapter, LLMAdapter
from membrain.models.enums import AssociationType
from membrain.storage.base import GraphStore, MetadataStore, VectorStore

logger = structlog.get_logger()


# ──────────────────────────────────────────────
# LLM output schema for relation analysis
# ──────────────────────────────────────────────

class RelationAnalysisResult(BaseModel):
    """LLM output schema for association analysis between two memories."""

    has_relation: bool = Field(
        default=False,
        description="Whether the two memories have a meaningful relation",
    )
    relation_type: str = Field(
        default="thematic",
        description=(
            "Type of relation: temporal, causal, emotional, thematic, "
            "entity_shared, scene_shared, sensory, contrastive"
        ),
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Confidence score 0-1 for the relation",
    )
    description: str = Field(
        default="",
        description="Brief description of the relation in Chinese",
    )
    shared_cues: list[str] = Field(
        default_factory=list,
        description="Shared cues (topics, entities, emotions) between memories",
    )


# ──────────────────────────────────────────────
# System prompt for relation analysis (Chinese, optimized for MiMo-V2.5)
# ──────────────────────────────────────────────

RELATION_ANALYSIS_SYSTEM_PROMPT = """你是一个记忆关联分析专家。你的任务是分析两条记忆之间是否存在有意义的关联关系。

关联类型说明：
- temporal（时间邻近）：两条记忆发生在相近的时间段
- causal（因果关系）：一条记忆是另一条记忆的原因或结果
- emotional（情绪相似）：两条记忆有相似的情绪体验
- thematic（主题相关）：两条记忆讨论相似的主题或话题
- entity_shared（共享实体）：两条记忆涉及相同的人物、地点或事物
- scene_shared（场景相似）：两条记忆发生在相似的场景或环境
- sensory（感官相似）：两条记忆有相似的感官体验（视觉、听觉等）
- contrastive（对比关系）：两条记忆形成有意义的对比或反差

请严格按照JSON格式输出分析结果。"""

RELATION_ANALYSIS_PROMPT_TEMPLATE = """请分析以下两条记忆之间的关联关系：

【记忆A】
内容：{memory_a_content}
摘要：{memory_a_summary}
主题：{memory_a_topics}
情绪：{memory_a_emotion}（效价: {memory_a_valence}, 唤醒度: {memory_a_arousal}）
实体：{memory_a_entities}
场景：{memory_a_scene}
时间：{memory_a_time}

【记忆B】
内容：{memory_b_content}
摘要：{memory_b_summary}
主题：{memory_b_topics}
情绪：{memory_b_emotion}（效价: {memory_b_valence}, 唤醒度: {memory_b_arousal}）
实体：{memory_b_entities}
场景：{memory_b_scene}
时间：{memory_b_time}

【向量相似度】：{similarity:.4f}

请分析这两条记忆是否存在有意义的关联。如果存在关联，请指出关联类型、置信度、描述以及共享的线索（如共同的主题、实体、情绪等）。
输出JSON格式：{{"has_relation": true/false, "relation_type": "类型", "confidence": 0.0-1.0, "description": "描述", "shared_cues": ["线索1", "线索2"]}}"""


# ──────────────────────────────────────────────
# Discovery Engine
# ──────────────────────────────────────────────

class AssociationDiscoveryEngine:
    """Discovers new associations between memories using vector similarity
    and LLM-based relation analysis.

    Designed as a periodic batch job (daily at 00:00) that:
    1. Scans memories from the last 7 days
    2. Finds similar memory pairs via vector search (cosine > 0.65)
    3. Calls LLM to analyze relation type for candidate pairs
    4. Creates associations in PostgreSQL + Neo4j for high-confidence pairs
    5. Limits to 1000 pairs per run
    """

    def __init__(
        self,
        llm_adapter: LLMAdapter,
        embedding_adapter: EmbeddingAdapter,
        config: AssociationConfig,
    ) -> None:
        self._llm = llm_adapter
        self._embedding = embedding_adapter
        self._config = config
        self._similarity_threshold = config.discovery_similarity_threshold
        self._confidence_threshold = config.discovery_confidence_threshold
        self._max_pairs = config.discovery_max_pairs

    async def discover(
        self,
        metadata_store: MetadataStore,
        vector_store: VectorStore,
        graph_store: GraphStore,
        user_id: str = "default",
    ) -> list[dict[str, Any]]:
        """Run the discovery pipeline for a user.

        Returns a list of created association dicts.
        """
        log = logger.bind(user_id=user_id, component="discovery")
        log.info("Starting association discovery run")

        # Step 1: Get memories from the last 7 days
        cutoff = datetime.now(timezone.utc) - timedelta(days=7)
        recent_memories, _ = await metadata_store.list_memories(
            user_id=user_id,
            page=1,
            page_size=10000,  # get all recent
            filters={"created_after": cutoff},
        )

        if not recent_memories:
            log.info("No recent memories found — skipping discovery")
            return []

        log.info("Found recent memories", count=len(recent_memories))

        # Step 2: Build a set of existing associations for fast lookup
        existing_pairs: set[tuple[str, str]] = set()
        for mem in recent_memories:
            assocs = await metadata_store.get_associations(mem["memory_id"])
            for a in assocs:
                # Normalize pair order so (a,b) == (b,a)
                pair = self._normalize_pair(
                    a["source_memory_id"], a["target_memory_id"]
                )
                existing_pairs.add(pair)

        log.debug("Loaded existing associations", pair_count=len(existing_pairs))

        # Step 3: For each recent memory, find similar candidates via vector search
        candidate_pairs: list[tuple[dict, dict, float]] = []
        processed_pairs: set[tuple[str, str]] = set()

        for memory in recent_memories:
            # Get the embedding for this memory
            memory_content = memory.get("content_text") or memory.get("summary", "")
            if not memory_content:
                continue

            # Encode the memory content to get a search vector
            embeddings = await self._embedding.encode_text([memory_content])
            if not embeddings or not embeddings[0]:
                continue
            query_vector = embeddings[0]

            # Search for similar memories
            similar = await vector_store.search(
                vector=query_vector,
                vector_name="fused",
                user_id=user_id,
                top_k=20,
            )

            for hit_id, score, payload in similar:
                # Skip self-pairs
                if hit_id == memory["memory_id"]:
                    continue

                # Filter by similarity threshold
                if score < self._similarity_threshold:
                    continue

                pair = self._normalize_pair(memory["memory_id"], hit_id)

                # Skip already processed or existing associations
                if pair in processed_pairs or pair in existing_pairs:
                    continue

                processed_pairs.add(pair)

                # Look up the target memory metadata
                target_memory = await metadata_store.get_memory(hit_id)
                if target_memory is None:
                    continue

                candidate_pairs.append((memory, target_memory, score))

                # Enforce max pairs limit
                if len(candidate_pairs) >= self._max_pairs:
                    break

            if len(candidate_pairs) >= self._max_pairs:
                break

        log.info(
            "Found candidate pairs for analysis",
            count=len(candidate_pairs),
        )

        # Step 4: Call LLM to analyze each candidate pair
        created_associations: list[dict[str, Any]] = []

        for source_mem, target_mem, similarity in candidate_pairs:
            try:
                result = await self._analyze_relation(
                    source_mem, target_mem, similarity
                )
            except Exception as e:
                log.warning(
                    "LLM analysis failed for pair",
                    source=source_mem["memory_id"],
                    target=target_mem["memory_id"],
                    error=str(e),
                )
                continue

            if not result.has_relation:
                continue

            if result.confidence < self._confidence_threshold:
                continue

            # Validate relation_type
            try:
                assoc_type = AssociationType(result.relation_type)
            except ValueError:
                assoc_type = AssociationType.THEMATIC
                log.warning(
                    "Unknown relation_type, defaulting to THEMATIC",
                    raw_type=result.relation_type,
                )

            # Step 5: Create association in PostgreSQL + Neo4j
            association_data = {
                "association_id": str(uuid4()),
                "source_memory_id": source_mem["memory_id"],
                "target_memory_id": target_mem["memory_id"],
                "association_type": assoc_type.value,
                "strength": round(result.confidence, 4),
                "shared_cues": result.shared_cues or [],
                "description": result.description or None,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "reinforcement_count": 0,
            }

            # Write to PostgreSQL
            assoc_id = await metadata_store.create_association(association_data)
            log.debug("Created association in PostgreSQL", association_id=assoc_id)

            # Write to Neo4j
            await graph_store.create_association(
                source_id=source_mem["memory_id"],
                target_id=target_mem["memory_id"],
                assoc_type=assoc_type.value,
                strength=association_data["strength"],
                shared_cues=result.shared_cues or [],
                description=result.description or None,
            )
            log.debug("Created association in Neo4j", association_id=assoc_id)

            created_associations.append(association_data)

        log.info(
            "Discovery run complete",
            created_count=len(created_associations),
            candidates_analyzed=len(candidate_pairs),
        )

        return created_associations

    async def _analyze_relation(
        self,
        source: dict[str, Any],
        target: dict[str, Any],
        similarity: float,
    ) -> RelationAnalysisResult:
        """Call the LLM to analyze the relation between two memories."""

        prompt = RELATION_ANALYSIS_PROMPT_TEMPLATE.format(
            memory_a_content=source.get("content_text", "")[:500],
            memory_a_summary=source.get("summary", "")[:200],
            memory_a_topics=", ".join(source.get("topics", [])),
            memory_a_emotion=source.get("emotion_primary", "neutral"),
            memory_a_valence=source.get("emotion_valence", 0.0),
            memory_a_arousal=source.get("emotion_arousal", 0.0),
            memory_a_entities=", ".join(source.get("entities", [])),
            memory_a_scene=source.get("scene", "未知"),
            memory_a_time=source.get("created_at", "未知"),
            memory_b_content=target.get("content_text", "")[:500],
            memory_b_summary=target.get("summary", "")[:200],
            memory_b_topics=", ".join(target.get("topics", [])),
            memory_b_emotion=target.get("emotion_primary", "neutral"),
            memory_b_valence=target.get("emotion_valence", 0.0),
            memory_b_arousal=target.get("emotion_arousal", 0.0),
            memory_b_entities=", ".join(target.get("entities", [])),
            memory_b_scene=target.get("scene", "未知"),
            memory_b_time=target.get("created_at", "未知"),
            similarity=similarity,
        )

        result = await self._llm.generate_structured(
            prompt=prompt,
            schema=RelationAnalysisResult,
            system_prompt=RELATION_ANALYSIS_SYSTEM_PROMPT,
            temperature=0.1,
        )

        # Ensure we get the right type back
        if isinstance(result, RelationAnalysisResult):
            return result
        # Fallback: try to parse dict-like result
        return RelationAnalysisResult(**result.model_dump())

    @staticmethod
    def _normalize_pair(id_a: str, id_b: str) -> tuple[str, str]:
        """Normalize a memory pair so order doesn't matter."""
        return (min(id_a, id_b), max(id_a, id_b))
