"""
MemBrain — Retrieval Engine

Orchestrates multi-channel memory retrieval: semantic, cue, emotion,
and spreading activation. Fuses results via FusionRanker.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from uuid import uuid4

import structlog

from membrain.config import RetrievalConfig
from membrain.core.pipeline.cue_extractor import extract_cues
from membrain.core.pipeline.emotion import analyze_emotion
from membrain.core.retrieval.cue_match import CueChannel
from membrain.core.retrieval.emotion import EmotionChannel
from membrain.core.retrieval.ranker import FusionRanker
from membrain.core.retrieval.semantic import SemanticChannel
from membrain.core.retrieval.spreading import SpreadingActivation
from membrain.llm.base import EmbeddingAdapter, LLMAdapter
from membrain.models.emotion import EmotionProfile
from membrain.models.memory import MemoryRecord
from membrain.models.retrieval import RetrievalQuery, RetrievalResult, ScoredMemory
from membrain.storage.base import GraphStore, MetadataStore, VectorStore

logger = structlog.get_logger(__name__)


def _dict_to_memory_record(data: dict) -> MemoryRecord:
    """Convert a metadata store dict to a MemoryRecord.

    Handles the shape returned by PostgresMetadataStore._row_to_dict().
    """
    from membrain.models.cues import MemoryCues, Entity, SensoryCues

    # Reconstruct nested models
    raw_cues = data.get("cues") or {}
    if isinstance(raw_cues, dict):
        # Build from flat columns if nested cues not present
        raw_entities = data.get("entities") or raw_cues.get("entities", [])
        entities = []
        for e in raw_entities:
            if isinstance(e, dict):
                entities.append(Entity(**e))
            elif isinstance(e, Entity):
                entities.append(e)
        raw_sensory = data.get("sensory_cues") or raw_cues.get("sensory", {})
        sensory = SensoryCues(**raw_sensory) if isinstance(raw_sensory, dict) else raw_sensory
        cues = MemoryCues(
            topics=data.get("topics") or raw_cues.get("topics", []),
            entities=entities,
            scene=data.get("scene") or raw_cues.get("scene"),
            sensory=sensory,
            emotion_tags=data.get("emotion_tags") or raw_cues.get("emotion_tags", []),
            cause=data.get("cause") or raw_cues.get("cause"),
            consequence=data.get("consequence") or raw_cues.get("consequence"),
            temporal_marker=data.get("temporal_marker") or raw_cues.get("temporal_marker"),
        )
    elif isinstance(raw_cues, MemoryCues):
        cues = raw_cues
    else:
        cues = MemoryCues()

    # Reconstruct emotion
    emotion_data = data.get("emotion") or {}
    if isinstance(emotion_data, dict):
        emotion = EmotionProfile(
            primary=emotion_data.get("primary", data.get("emotion_primary", "neutral")),
            secondary=emotion_data.get("secondary", data.get("emotion_secondary")),
            valence=emotion_data.get("valence", data.get("emotion_valence", 0.0)),
            arousal=emotion_data.get("arousal", data.get("emotion_arousal", 0.0)),
            intensity=emotion_data.get("intensity", data.get("emotion_intensity", 0.0)),
            emotion_vector=emotion_data.get("emotion_vector", data.get("emotion_vector", [])),
        )
    elif isinstance(emotion_data, EmotionProfile):
        emotion = emotion_data
    else:
        emotion = EmotionProfile(
            primary=data.get("emotion_primary", "neutral"),
            valence=data.get("emotion_valence", 0.0),
            arousal=data.get("emotion_arousal", 0.0),
            intensity=data.get("emotion_intensity", 0.0),
        )

    return MemoryRecord(
        memory_id=data.get("memory_id") or data.get("id"),
        user_id=data.get("user_id", "default"),
        created_at=data.get("created_at"),
        updated_at=data.get("updated_at"),
        source_type=data.get("source_type", "conversation"),
        modality_type=data.get("modality_type", "text"),
        content_text=data.get("content_text"),
        summary=data.get("summary", ""),
        cues=cues,
        emotion=emotion,
        salience=data.get("salience", 0.5),
        memory_level=data.get("memory_level", "medium_term"),
        consolidation_level=data.get("consolidation_level", 0.0),
        access_count=data.get("access_count", 0),
        last_accessed_at=data.get("last_accessed_at"),
        decay_factor=data.get("decay_factor", 1.0),
        conversation_id=data.get("conversation_id"),
        turn_index=data.get("turn_index"),
    )


class RetrievalEngine:
    """Orchestrates multi-channel memory retrieval and fusion ranking."""

    def __init__(self, config: RetrievalConfig) -> None:
        self._config = config
        self._ranker = FusionRanker()
        self._semantic_channel = SemanticChannel()
        self._cue_channel = CueChannel()
        self._emotion_channel = EmotionChannel()
        self._spreading = SpreadingActivation()

    async def retrieve(
        self,
        query: RetrievalQuery,
        user_id: str,
        vector_store: VectorStore,
        metadata_store: MetadataStore,
        graph_store: GraphStore,
        embedding_adapter: EmbeddingAdapter,
        llm_adapter: LLMAdapter,
    ) -> RetrievalResult:
        """Run multi-channel retrieval and return ranked results.

        Steps:
            1. Encode query text -> query_embedding
            2. Extract query cues via LLM
            3. Analyze query emotion via LLM
            4. Run 3 channels in parallel (semantic + cue + emotion)
            5. Run spreading activation from channel seeds
            6. Merge candidates with dedup
            7. Rank with FusionRanker
            8. Fetch full MemoryRecord for top-K from metadata_store
            9. Log retrieval events
            10. Return RetrievalResult

        Args:
            query: The retrieval query.
            user_id: Owner of the memories.
            vector_store: Qdrant vector store.
            metadata_store: PostgreSQL metadata store.
            graph_store: Neo4j graph store.
            embedding_adapter: For encoding query text.
            llm_adapter: For cue extraction and emotion analysis.

        Returns:
            RetrievalResult with ranked ScoredMemory list.
        """
        import asyncio

        start_time = time.monotonic()
        query_id = uuid4()
        top_k = query.top_k or self._config.default_top_k
        channels_used: list[str] = []

        log = logger.bind(
            query_id=str(query_id),
            user_id=user_id,
            top_k=top_k,
        )
        log.info("retrieval_start")

        # ── Step 1-3: Encode + Extract cues + Analyze emotion ──
        # Run in parallel where possible
        query_text = query.text or ""
        query_embedding: list[float] = []
        query_cues = None
        query_emotion: EmotionProfile = EmotionProfile()

        async def _encode():
            nonlocal query_embedding
            if query_text:
                embeddings = await embedding_adapter.encode_text([query_text])
                if embeddings:
                    query_embedding = embeddings[0]

        async def _extract_cues():
            nonlocal query_cues
            if query_text:
                query_cues = await extract_cues(query_text, llm_adapter)
            else:
                from membrain.models.cues import MemoryCues
                query_cues = MemoryCues()

        async def _analyze_emotion():
            nonlocal query_emotion
            if query_text:
                query_emotion = await analyze_emotion(
                    query_text, query.explicit_emotion and [query.explicit_emotion], llm_adapter
                )
            elif query.explicit_emotion:
                query_emotion = EmotionProfile(primary=query.explicit_emotion)

        await asyncio.gather(_encode(), _extract_cues(), _analyze_emotion())

        # ── Step 4: Run 3 channels in parallel ──
        candidates: dict[str, dict] = {}
        expanded_top_k = min(top_k * 3, self._config.max_top_k)

        async def _semantic_search():
            if not query_embedding:
                return []
            try:
                channels_used.append("semantic")
                return await self._semantic_channel.search(
                    query_embedding=query_embedding,
                    user_id=user_id,
                    vector_store=vector_store,
                    top_k=expanded_top_k,
                )
            except Exception as e:
                log.warning("semantic_channel_error", error=str(e))
                return []

        async def _cue_search():
            if not query_cues or not query_cues.topics and not query_cues.entities and not query_cues.emotion_tags:
                return []
            try:
                channels_used.append("cue")
                return await self._cue_channel.search(
                    query_cues=query_cues,
                    user_id=user_id,
                    metadata_store=metadata_store,
                    top_k=expanded_top_k,
                )
            except Exception as e:
                log.warning("cue_channel_error", error=str(e))
                return []

        async def _emotion_search():
            if query_emotion.primary == "neutral" and query_emotion.intensity == 0.0:
                return []
            try:
                channels_used.append("emotion")
                return await self._emotion_channel.search(
                    query_emotion=query_emotion,
                    user_id=user_id,
                    metadata_store=metadata_store,
                    top_k=expanded_top_k,
                )
            except Exception as e:
                log.warning("emotion_channel_error", error=str(e))
                return []

        semantic_hits, cue_hits, emotion_hits = await asyncio.gather(
            _semantic_search(), _cue_search(), _emotion_search()
        )

        # ── Step 5: Spreading activation from channel seeds ──
        seed_ids: list[str] = []
        for mid, _ in semantic_hits[:5]:
            seed_ids.append(mid)
        for mid, _ in cue_hits[:5]:
            if mid not in seed_ids:
                seed_ids.append(mid)
        for mid, _ in emotion_hits[:5]:
            if mid not in seed_ids:
                seed_ids.append(mid)

        activation_hits: list[tuple[str, float]] = []
        if seed_ids:
            try:
                channels_used.append("spreading_activation")
                activation_hits = await self._spreading.spread(
                    seed_memory_ids=seed_ids,
                    user_id=user_id,
                    graph_store=graph_store,
                    max_depth=self._config.spreading_max_depth,
                    decay_rate=self._config.spreading_decay_rate,
                    threshold=self._config.spreading_activation_threshold,
                )
            except Exception as e:
                log.warning("spreading_activation_error", error=str(e))

        # ── Step 6: Merge candidates with dedup ──
        # semantic_hits: list[tuple[str, float]]
        for mid, score in semantic_hits:
            if mid not in candidates:
                candidates[mid] = {"memory": None, "semantic_score": 0.0, "cue_score": 0.0, "emotion_score": 0.0, "activation": 0.0}
            candidates[mid]["semantic_score"] = max(candidates[mid]["semantic_score"], score)

        for mid, score in cue_hits:
            if mid not in candidates:
                candidates[mid] = {"memory": None, "semantic_score": 0.0, "cue_score": 0.0, "emotion_score": 0.0, "activation": 0.0}
            candidates[mid]["cue_score"] = max(candidates[mid]["cue_score"], score)

        for mid, score in emotion_hits:
            if mid not in candidates:
                candidates[mid] = {"memory": None, "semantic_score": 0.0, "cue_score": 0.0, "emotion_score": 0.0, "activation": 0.0}
            candidates[mid]["emotion_score"] = max(candidates[mid]["emotion_score"], score)

        for mid, activation in activation_hits:
            if mid not in candidates:
                candidates[mid] = {"memory": None, "semantic_score": 0.0, "cue_score": 0.0, "emotion_score": 0.0, "activation": 0.0}
            candidates[mid]["activation"] = max(candidates[mid]["activation"], activation)

        total_candidates = len(candidates)
        log.debug("candidates_merged", total=total_candidates)

        if not candidates:
            elapsed_ms = (time.monotonic() - start_time) * 1000
            log.info("retrieval_complete_no_candidates", elapsed_ms=round(elapsed_ms, 2))
            return RetrievalResult(
                query_id=query_id,
                results=[],
                total_candidates=0,
                retrieval_time_ms=round(elapsed_ms, 2),
                channels_used=channels_used,
            )

        # ── Step 7: Rank with FusionRanker ──
        # We need MemoryRecords for ranking — fetch partial data first via metadata
        # For ranking we need salience, decay_factor, access_count, created_at
        # Try to fetch metadata for all candidates
        for mid in list(candidates.keys()):
            try:
                mem_data = await metadata_store.get_memory(mid)
                if mem_data is not None:
                    candidates[mid]["memory"] = _dict_to_memory_record(mem_data)
                else:
                    # Remove candidate if we can't find the memory
                    del candidates[mid]
            except Exception as e:
                log.warning("memory_fetch_error", memory_id=mid, error=str(e))
                del candidates[mid]

        if not candidates:
            elapsed_ms = (time.monotonic() - start_time) * 1000
            log.info("retrieval_complete_no_valid_candidates", elapsed_ms=round(elapsed_ms, 2))
            return RetrievalResult(
                query_id=query_id,
                results=[],
                total_candidates=0,
                retrieval_time_ms=round(elapsed_ms, 2),
                channels_used=channels_used,
            )

        # Use query-provided weights or defaults from config
        weights = query.weights or {
            "semantic": self._config.weights.semantic,
            "cue": self._config.weights.cue,
            "emotion": self._config.weights.emotion,
            "salience": self._config.weights.salience,
            "recency": self._config.weights.recency,
            "access": self._config.weights.access,
        }

        now = datetime.now(timezone.utc)
        ranked = self._ranker.rank(
            candidates=candidates,
            weights=weights,
            current_emotion=query_emotion,
            current_time=now,
            top_k=top_k,
        )

        # ── Step 8: Full MemoryRecords already fetched in step 6 for ranking ──

        # ── Step 9: Log retrieval events ──
        for scored_mem in ranked:
            try:
                await metadata_store.log_retrieval(
                    user_id=user_id,
                    query_id=str(query_id),
                    memory_id=str(scored_mem.memory.memory_id),
                    score=scored_mem.final_score,
                    path=scored_mem.retrieval_path,
                )
            except Exception as e:
                log.warning(
                    "retrieval_log_error",
                    memory_id=str(scored_mem.memory.memory_id),
                    error=str(e),
                )

        # ── Step 10: Return result ──
        elapsed_ms = (time.monotonic() - start_time) * 1000

        log.info(
            "retrieval_complete",
            result_count=len(ranked),
            total_candidates=total_candidates,
            elapsed_ms=round(elapsed_ms, 2),
            channels=channels_used,
        )

        return RetrievalResult(
            query_id=query_id,
            results=ranked,
            total_candidates=total_candidates,
            retrieval_time_ms=round(elapsed_ms, 2),
            channels_used=channels_used,
        )
