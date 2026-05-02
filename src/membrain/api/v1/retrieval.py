"""
MemBrain — Retrieval Endpoints

POST /api/v1/memories/retrieve   — Multi-channel memory retrieval
POST /api/v1/memories/associate  — Create a new association between memories
"""

from __future__ import annotations

import time

import structlog
from fastapi import APIRouter, HTTPException

from membrain.api.schemas.requests import (
    AssociateMemoriesRequest,
    RetrieveMemoriesRequest,
)
from membrain.api.schemas.responses import (
    AssociateResponse,
    MemoryResponse,
    RetrievalResponse,
    ScoredMemoryResponse,
)
from membrain.config import load_settings
from membrain.core.retrieval.engine import RetrievalEngine
from membrain.dependencies import (
    EmbeddingAdapterDep,
    GraphStoreDep,
    LLMAdapterDep,
    MetadataStoreDep,
    VectorStoreDep,
)

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["retrieval"])


def _scored_memory_to_response(sm) -> ScoredMemoryResponse:
    """Convert a ScoredMemory model to the API response schema."""
    mem = sm.memory
    memory_resp = MemoryResponse(
        memory_id=mem.memory_id,
        user_id=mem.user_id,
        created_at=mem.created_at,
        updated_at=mem.updated_at,
        source_type=str(mem.source_type.value) if hasattr(mem.source_type, 'value') else str(mem.source_type),
        modality_type=str(mem.modality_type.value) if hasattr(mem.modality_type, 'value') else str(mem.modality_type),
        content_text=mem.content_text,
        summary=mem.summary,
        cues=mem.cues.model_dump() if mem.cues else {},
        emotion=mem.emotion.model_dump() if mem.emotion else {},
        salience=mem.salience,
        memory_level=str(mem.memory_level.value) if hasattr(mem.memory_level, 'value') else str(mem.memory_level),
        consolidation_level=mem.consolidation_level,
        access_count=mem.access_count,
        last_accessed_at=mem.last_accessed_at,
        decay_factor=mem.decay_factor,
        conversation_id=mem.conversation_id,
        turn_index=mem.turn_index,
        is_encrypted=mem.is_encrypted,
    )
    return ScoredMemoryResponse(
        memory=memory_resp,
        final_score=sm.final_score,
        semantic_score=sm.semantic_score,
        cue_score=sm.cue_score,
        emotion_score=sm.emotion_score,
        salience_score=sm.salience_score,
        recency_score=sm.recency_score,
        access_score=sm.access_score,
        retrieval_path=sm.retrieval_path,
    )


@router.post("/retrieve", response_model=RetrievalResponse)
async def retrieve_memories(
    body: RetrieveMemoriesRequest,
    metadata_store: MetadataStoreDep,
    vector_store: VectorStoreDep,
    graph_store: GraphStoreDep,
    llm_adapter: LLMAdapterDep,
    embedding_adapter: EmbeddingAdapterDep,
) -> RetrievalResponse:
    """
    Multi-channel memory retrieval.

    Combines semantic (vector), cue-based, emotion, salience, recency,
    and spreading-activation channels with configurable weights.
    """
    logger.info(
        "retrieve_memories",
        user_id=body.user_id,
        text_len=len(body.text) if body.text else 0,
        top_k=body.top_k,
    )

    try:
        settings = load_settings()
        engine = RetrievalEngine(config=settings.retrieval)

        from membrain.models.retrieval import RetrievalQuery

        query = RetrievalQuery(
            text=body.text,
            image_paths=body.image_paths,
            audio_path=body.audio_path,
            explicit_topics=body.explicit_topics,
            explicit_emotion=body.explicit_emotion,
            top_k=body.top_k,
            time_range_start=body.time_range_start,
            time_range_end=body.time_range_end,
            min_salience=body.min_salience,
            include_archived=body.include_archived,
            weights=body.weights,
        )

        result = await engine.retrieve(
            query=query,
            user_id=body.user_id,
            vector_store=vector_store,
            metadata_store=metadata_store,
            graph_store=graph_store,
            embedding_adapter=embedding_adapter,
            llm_adapter=llm_adapter,
        )

        response_results = [_scored_memory_to_response(sm) for sm in result.results]

        return RetrievalResponse(
            query_id=result.query_id,
            results=response_results,
            total_candidates=result.total_candidates,
            retrieval_time_ms=result.retrieval_time_ms,
            channels_used=result.channels_used,
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("retrieval_error", error=str(exc), exc_type=type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail=f"Retrieval service error: {exc}",
        )


@router.post("/associate", response_model=AssociateResponse)
async def associate_memories(
    body: AssociateMemoriesRequest,
    metadata_store: MetadataStoreDep,
    graph_store: GraphStoreDep,
) -> AssociateResponse:
    """Create an explicit association between two memories."""
    logger.info(
        "associate_memories",
        source=str(body.source_memory_id),
        target=str(body.target_memory_id),
        assoc_type=body.association_type.value if hasattr(body.association_type, 'value') else str(body.association_type),
    )

    try:
        # Validate both memories exist
        source_mem = await metadata_store.get_memory(str(body.source_memory_id))
        if source_mem is None:
            raise HTTPException(
                status_code=404,
                detail=f"Source memory {body.source_memory_id} not found",
            )

        target_mem = await metadata_store.get_memory(str(body.target_memory_id))
        if target_mem is None:
            raise HTTPException(
                status_code=404,
                detail=f"Target memory {body.target_memory_id} not found",
            )

        # Create association in PostgreSQL
        assoc_type_str = body.association_type.value if hasattr(body.association_type, 'value') else str(body.association_type)
        assoc_id = await metadata_store.create_association({
            "source_memory_id": str(body.source_memory_id),
            "target_memory_id": str(body.target_memory_id),
            "association_type": assoc_type_str,
            "strength": body.strength,
            "shared_cues": body.shared_cues,
            "description": body.description,
        })

        # Create edge in Neo4j
        await graph_store.create_association(
            source_id=str(body.source_memory_id),
            target_id=str(body.target_memory_id),
            assoc_type=assoc_type_str,
            strength=body.strength,
            shared_cues=body.shared_cues,
            description=body.description,
        )

        logger.info(
            "association_created",
            association_id=assoc_id,
            source=str(body.source_memory_id),
            target=str(body.target_memory_id),
        )

        from uuid import UUID
        return AssociateResponse(
            association_id=UUID(assoc_id) if isinstance(assoc_id, str) else assoc_id,
            message="Association created successfully",
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("association_error", error=str(exc), exc_type=type(exc).__name__)
        raise HTTPException(
            status_code=503,
            detail=f"Association service error: {exc}",
        )
