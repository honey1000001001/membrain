"""
MemBrain — Phase 4 Unit Tests: Association Discovery & Reinforcement

Tests for:
  - AssociationDiscoveryEngine: vector-similarity discovery + LLM relation analysis
  - AssociationReinforcement: co-retrieval strengthening

All storage backends are mocked. No running services required.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID, uuid4

import pytest

from membrain.models.association import Association
from membrain.models.cues import Entity, MemoryCues, SensoryCues
from membrain.models.emotion import EmotionProfile
from membrain.models.enums import AssociationType, MemoryLevel, ModalityType, SourceType
from membrain.models.memory import EmbeddingSet, MemoryRecord
from membrain.config import AssociationConfig


# ── Helpers ────────────────────────────────────────────────────────


def _make_memory(
    *,
    memory_id: UUID | None = None,
    fused: list[float] | None = None,
    summary: str = "test memory",
    entities: list[str] | None = None,
    salience: float = 0.5,
    emotion_intensity: float = 0.0,
) -> MemoryRecord:
    """Create a minimal MemoryRecord for testing."""
    if fused is None:
        fused = [0.1] * 1024
    ent_list = (
        [Entity(name=e, entity_type="地点", confidence=0.9) for e in entities]
        if entities
        else []
    )
    return MemoryRecord(
        memory_id=memory_id or uuid4(),
        user_id="test_user",
        source_type=SourceType.CONVERSATION,
        modality_type=ModalityType.TEXT,
        content_text="test content",
        summary=summary,
        embeddings=EmbeddingSet(fused=fused),
        cues=MemoryCues(entities=ent_list),
        emotion=EmotionProfile(
            primary="neutral", intensity=emotion_intensity, valence=0.0, arousal=0.0
        ),
        salience=salience,
        memory_level=MemoryLevel.MEDIUM_TERM,
        consolidation_level=0.0,
        access_count=0,
        decay_factor=1.0,
    )


def _make_memory_dict(
    memory_id: str | None = None,
    summary: str = "test memory",
    content_text: str = "test content",
) -> dict:
    """Create a memory dict as returned by metadata_store.list_memories()."""
    return {
        "memory_id": memory_id or str(uuid4()),
        "user_id": "default",
        "summary": summary,
        "content_text": content_text,
        "topics": ["test", "memory"],
        "emotion_primary": "neutral",
        "emotion_valence": 0.0,
        "emotion_arousal": 0.0,
        "entities": [],
        "scene": "test scene",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


# ════════════════════════════════════════════════════════════════════
# 1. TestAssociationDiscovery
# ════════════════════════════════════════════════════════════════════


@pytest.mark.unit
class TestAssociationDiscovery:
    """Tests for AssociationDiscoveryEngine from core/association/discovery.py.

    The engine's discover() method takes metadata_store, vector_store, graph_store
    and operates on dict data. We mock all three stores and the LLM/embedding adapters.
    """

    @pytest.fixture
    def config(self):
        return AssociationConfig(
            discovery_similarity_threshold=0.65,
            discovery_confidence_threshold=0.6,
            discovery_max_pairs=1000,
        )

    @pytest.fixture
    def mock_llm_adapter(self):
        adapter = AsyncMock()
        return adapter

    @pytest.fixture
    def mock_embedding_adapter(self):
        adapter = AsyncMock()
        adapter.encode_text = AsyncMock(return_value=[[0.1] * 1024])
        return adapter

    @pytest.fixture
    def mock_metadata_store(self):
        store = AsyncMock()
        store.list_memories = AsyncMock(return_value=([], 0))
        store.get_memory = AsyncMock(return_value=None)
        store.get_associations = AsyncMock(return_value=[])
        store.create_association = AsyncMock(return_value="assoc-id")
        return store

    @pytest.fixture
    def mock_vector_store(self):
        store = AsyncMock()
        store.search = AsyncMock(return_value=[])
        return store

    @pytest.fixture
    def mock_graph_store(self):
        store = AsyncMock()
        store.create_association = AsyncMock()
        return store

    def _make_engine(self, llm_adapter, embedding_adapter, config):
        from membrain.core.association.discovery import AssociationDiscoveryEngine

        return AssociationDiscoveryEngine(
            llm_adapter=llm_adapter,
            embedding_adapter=embedding_adapter,
            config=config,
        )

    async def test_discovers_similar_memories(
        self, mock_llm_adapter, mock_embedding_adapter, config,
        mock_metadata_store, mock_vector_store, mock_graph_store,
    ):
        """Two memories with high vector similarity and LLM confidence >= 0.6
        should produce a discovered association."""
        from membrain.core.association.discovery import RelationAnalysisResult

        mem_a = _make_memory_dict(memory_id=str(uuid4()), summary="Memory A about rain")
        mem_b = _make_memory_dict(memory_id=str(uuid4()), summary="Memory B about rain")

        # metadata_store returns two recent memories
        mock_metadata_store.list_memories = AsyncMock(
            return_value=([mem_a, mem_b], 2)
        )
        mock_metadata_store.get_associations = AsyncMock(return_value=[])
        mock_metadata_store.get_memory = AsyncMock(return_value=mem_b)

        # vector_store returns mem_b as similar to mem_a (score > 0.65)
        mock_vector_store.search = AsyncMock(
            return_value=[(mem_b["memory_id"], 0.95, {"summary": "Memory B"})]
        )

        # LLM returns high confidence relation
        mock_llm_adapter.generate_structured = AsyncMock(
            return_value=RelationAnalysisResult(
                has_relation=True,
                relation_type="thematic",
                confidence=0.85,
                description="Both about rain",
                shared_cues=["rain"],
            )
        )

        engine = self._make_engine(mock_llm_adapter, mock_embedding_adapter, config)
        results = await engine.discover(
            mock_metadata_store, mock_vector_store, mock_graph_store
        )

        assert len(results) == 1
        assoc = results[0]
        assert assoc["association_type"] == "thematic"
        assert assoc["strength"] == pytest.approx(0.85, abs=0.01)
        assert assoc["source_memory_id"] == mem_a["memory_id"]
        assert assoc["target_memory_id"] == mem_b["memory_id"]

        # PostgreSQL and Neo4j writes both called
        mock_metadata_store.create_association.assert_called_once()
        mock_graph_store.create_association.assert_called_once()

    async def test_skips_existing_associations(
        self, mock_llm_adapter, mock_embedding_adapter, config,
        mock_metadata_store, mock_vector_store, mock_graph_store,
    ):
        """Pairs that already have an association should be skipped."""
        mem_a = _make_memory_dict(memory_id=str(uuid4()))
        mem_b = _make_memory_dict(memory_id=str(uuid4()))

        mock_metadata_store.list_memories = AsyncMock(
            return_value=([mem_a, mem_b], 2)
        )
        # mem_a already has an association to mem_b
        mock_metadata_store.get_associations = AsyncMock(
            return_value=[
                {
                    "source_memory_id": mem_a["memory_id"],
                    "target_memory_id": mem_b["memory_id"],
                    "association_type": "temporal",
                }
            ]
        )
        mock_metadata_store.get_memory = AsyncMock(return_value=mem_b)

        mock_vector_store.search = AsyncMock(
            return_value=[(mem_b["memory_id"], 0.95, {"summary": "B"})]
        )

        engine = self._make_engine(mock_llm_adapter, mock_embedding_adapter, config)
        results = await engine.discover(
            mock_metadata_store, mock_vector_store, mock_graph_store
        )

        assert len(results) == 0
        mock_llm_adapter.generate_structured.assert_not_called()

    async def test_respects_similarity_threshold(
        self, mock_llm_adapter, mock_embedding_adapter, config,
        mock_metadata_store, mock_vector_store, mock_graph_store,
    ):
        """Memories with vector similarity < 0.65 should not be paired."""
        mem_a = _make_memory_dict(memory_id=str(uuid4()))
        mem_b = _make_memory_dict(memory_id=str(uuid4()))

        mock_metadata_store.list_memories = AsyncMock(
            return_value=([mem_a, mem_b], 2)
        )
        mock_metadata_store.get_associations = AsyncMock(return_value=[])
        mock_metadata_store.get_memory = AsyncMock(return_value=mem_b)

        # Low similarity score (below threshold 0.65)
        mock_vector_store.search = AsyncMock(
            return_value=[(mem_b["memory_id"], 0.3, {"summary": "B"})]
        )

        engine = self._make_engine(mock_llm_adapter, mock_embedding_adapter, config)
        results = await engine.discover(
            mock_metadata_store, mock_vector_store, mock_graph_store
        )

        assert len(results) == 0
        mock_llm_adapter.generate_structured.assert_not_called()

    async def test_respects_llm_confidence_threshold(
        self, mock_llm_adapter, mock_embedding_adapter, config,
        mock_metadata_store, mock_vector_store, mock_graph_store,
    ):
        """Pairs where LLM confidence < 0.6 should be rejected even if
        vector similarity is high."""
        from membrain.core.association.discovery import RelationAnalysisResult

        mem_a = _make_memory_dict(memory_id=str(uuid4()))
        mem_b = _make_memory_dict(memory_id=str(uuid4()))

        mock_metadata_store.list_memories = AsyncMock(
            return_value=([mem_a, mem_b], 2)
        )
        mock_metadata_store.get_associations = AsyncMock(return_value=[])
        mock_metadata_store.get_memory = AsyncMock(return_value=mem_b)

        mock_vector_store.search = AsyncMock(
            return_value=[(mem_b["memory_id"], 0.95, {"summary": "B"})]
        )

        # LLM returns low confidence
        mock_llm_adapter.generate_structured = AsyncMock(
            return_value=RelationAnalysisResult(
                has_relation=True,
                relation_type="thematic",
                confidence=0.3,  # below 0.6 threshold
                description="Weak connection",
            )
        )

        engine = self._make_engine(mock_llm_adapter, mock_embedding_adapter, config)
        results = await engine.discover(
            mock_metadata_store, mock_vector_store, mock_graph_store
        )

        assert len(results) == 0

    async def test_max_pairs_limit(
        self, mock_llm_adapter, mock_embedding_adapter,
        mock_metadata_store, mock_vector_store, mock_graph_store,
    ):
        """The number of candidate pairs should not exceed discovery_max_pairs."""
        from membrain.core.association.discovery import RelationAnalysisResult

        config = AssociationConfig(
            discovery_similarity_threshold=0.0,  # accept all
            discovery_confidence_threshold=0.0,  # accept all
            discovery_max_pairs=2,
        )

        # 10 memories → many possible pairs but limit is 2
        memories = [_make_memory_dict(memory_id=str(uuid4())) for _ in range(10)]

        mock_metadata_store.list_memories = AsyncMock(
            return_value=(memories, len(memories))
        )
        mock_metadata_store.get_associations = AsyncMock(return_value=[])
        mock_metadata_store.get_memory = AsyncMock(
            side_effect=lambda mid: next(
                (m for m in memories if m["memory_id"] == mid), None
            )
        )

        # Every query returns 5 similar memories
        def search_side_effect(*args, **kwargs):
            caller_id = kwargs.get("user_id", "")
            hits = []
            for m in memories[1:6]:
                hits.append((m["memory_id"], 0.9, {}))
            return hits

        mock_vector_store.search = AsyncMock(side_effect=search_side_effect)

        mock_llm_adapter.generate_structured = AsyncMock(
            return_value=RelationAnalysisResult(
                has_relation=True,
                relation_type="thematic",
                confidence=0.9,
            )
        )

        engine = self._make_engine(mock_llm_adapter, mock_embedding_adapter, config)
        results = await engine.discover(
            mock_metadata_store, mock_vector_store, mock_graph_store
        )

        assert len(results) <= 2

    async def test_llm_has_relation_false_skips(
        self, mock_llm_adapter, mock_embedding_adapter, config,
        mock_metadata_store, mock_vector_store, mock_graph_store,
    ):
        """When LLM says has_relation=False, no association should be created."""
        from membrain.core.association.discovery import RelationAnalysisResult

        mem_a = _make_memory_dict(memory_id=str(uuid4()))
        mem_b = _make_memory_dict(memory_id=str(uuid4()))

        mock_metadata_store.list_memories = AsyncMock(
            return_value=([mem_a, mem_b], 2)
        )
        mock_metadata_store.get_associations = AsyncMock(return_value=[])
        mock_metadata_store.get_memory = AsyncMock(return_value=mem_b)

        mock_vector_store.search = AsyncMock(
            return_value=[(mem_b["memory_id"], 0.95, {})]
        )

        mock_llm_adapter.generate_structured = AsyncMock(
            return_value=RelationAnalysisResult(
                has_relation=False,
                confidence=0.1,
            )
        )

        engine = self._make_engine(mock_llm_adapter, mock_embedding_adapter, config)
        results = await engine.discover(
            mock_metadata_store, mock_vector_store, mock_graph_store
        )

        assert len(results) == 0
        mock_metadata_store.create_association.assert_not_called()

    async def test_llm_exception_skips_pair(
        self, mock_llm_adapter, mock_embedding_adapter, config,
        mock_metadata_store, mock_vector_store, mock_graph_store,
    ):
        """When LLM call fails for a pair, it should be skipped gracefully."""
        mem_a = _make_memory_dict(memory_id=str(uuid4()))
        mem_b = _make_memory_dict(memory_id=str(uuid4()))

        mock_metadata_store.list_memories = AsyncMock(
            return_value=([mem_a, mem_b], 2)
        )
        mock_metadata_store.get_associations = AsyncMock(return_value=[])
        mock_metadata_store.get_memory = AsyncMock(return_value=mem_b)

        mock_vector_store.search = AsyncMock(
            return_value=[(mem_b["memory_id"], 0.95, {})]
        )

        mock_llm_adapter.generate_structured = AsyncMock(
            side_effect=Exception("LLM down")
        )

        engine = self._make_engine(mock_llm_adapter, mock_embedding_adapter, config)
        results = await engine.discover(
            mock_metadata_store, mock_vector_store, mock_graph_store
        )

        assert len(results) == 0

    async def test_empty_memories_returns_empty(
        self, mock_llm_adapter, mock_embedding_adapter, config,
        mock_metadata_store, mock_vector_store, mock_graph_store,
    ):
        """Empty memory list should return no associations."""
        mock_metadata_store.list_memories = AsyncMock(return_value=([], 0))

        engine = self._make_engine(mock_llm_adapter, mock_embedding_adapter, config)
        results = await engine.discover(
            mock_metadata_store, mock_vector_store, mock_graph_store
        )

        assert results == []


# ════════════════════════════════════════════════════════════════════
# 2. TestAssociationReinforcement
# ════════════════════════════════════════════════════════════════════


@pytest.mark.unit
class TestAssociationReinforcement:
    """Tests for AssociationReinforcement from core/association/reinforcement.py."""

    @pytest.fixture
    def mock_metadata_store(self):
        store = AsyncMock()
        store.get_co_retrieval_counts = AsyncMock(return_value=[])
        store.get_associations = AsyncMock(return_value=[])
        store.update_association = AsyncMock()
        store.create_association = AsyncMock()
        return store

    @pytest.fixture
    def mock_graph_store(self):
        store = AsyncMock()
        store.create_association = AsyncMock()
        return store

    async def test_reinforces_co_retrieved_associations(
        self, mock_metadata_store, mock_graph_store
    ):
        """An existing association between co-retrieved memories should be
        strengthened: new_strength = min(1.0, old + 0.05 * co_count)."""
        from membrain.core.association.reinforcement import AssociationReinforcement

        src_id = str(uuid4())
        tgt_id = str(uuid4())

        mock_metadata_store.get_co_retrieval_counts = AsyncMock(
            return_value=[(src_id, tgt_id, 5)]
        )
        mock_metadata_store.get_associations = AsyncMock(
            return_value=[
                {
                    "association_id": str(uuid4()),
                    "source_memory_id": src_id,
                    "target_memory_id": tgt_id,
                    "association_type": "thematic",
                    "strength": 0.5,
                    "shared_cues": [],
                    "description": "test",
                    "reinforcement_count": 0,
                }
            ]
        )

        reinforcer = AssociationReinforcement()
        count = await reinforcer.reinforce_from_retrieval_logs(
            metadata_store=mock_metadata_store,
            graph_store=mock_graph_store,
            user_id="test_user",
            min_co_count=3,
        )

        assert count == 1
        mock_metadata_store.update_association.assert_called_once()
        # Verify strength update: 0.5 + 0.05 * 5 = 0.75
        call_args = mock_metadata_store.update_association.call_args
        updates = call_args[0][1]  # positional args: (association_id, updates)
        assert updates["strength"] == pytest.approx(0.75, abs=0.01)

    async def test_creates_new_association_for_heavily_co_retrieved(
        self, mock_metadata_store, mock_graph_store
    ):
        """When no existing association exists but co_count >= 10 (threshold),
        a new THEMATIC association should be created."""
        from membrain.core.association.reinforcement import AssociationReinforcement

        src_id = str(uuid4())
        tgt_id = str(uuid4())

        mock_metadata_store.get_co_retrieval_counts = AsyncMock(
            return_value=[(src_id, tgt_id, 12)]
        )
        # No existing associations
        mock_metadata_store.get_associations = AsyncMock(return_value=[])

        reinforcer = AssociationReinforcement()
        count = await reinforcer.reinforce_from_retrieval_logs(
            metadata_store=mock_metadata_store,
            graph_store=mock_graph_store,
            user_id="test_user",
            min_co_count=3,
        )

        assert count == 1
        mock_metadata_store.create_association.assert_called_once()
        call_args = mock_metadata_store.create_association.call_args
        assoc_data = call_args[0][0]
        assert assoc_data["association_type"] == AssociationType.THEMATIC.value
        # strength = min(1.0, 0.3 + 0.02 * 12) = 0.54
        assert assoc_data["strength"] == pytest.approx(0.54, abs=0.01)

    async def test_respects_min_co_count_threshold(
        self, mock_metadata_store, mock_graph_store
    ):
        """When get_co_retrieval_counts returns empty (no pairs above threshold),
        no reinforcement should happen."""
        from membrain.core.association.reinforcement import AssociationReinforcement

        # Empty result = no pairs above min_co_count
        mock_metadata_store.get_co_retrieval_counts = AsyncMock(return_value=[])

        reinforcer = AssociationReinforcement()
        count = await reinforcer.reinforce_from_retrieval_logs(
            metadata_store=mock_metadata_store,
            graph_store=mock_graph_store,
            user_id="test_user",
            min_co_count=3,
        )

        assert count == 0
        mock_metadata_store.update_association.assert_not_called()
        mock_metadata_store.create_association.assert_not_called()

    async def test_strength_increment_formula(
        self, mock_metadata_store, mock_graph_store
    ):
        """Verify the strength increment formula: new = min(1.0, old + 0.05 * co_count)
        and that it saturates at 1.0."""
        from membrain.core.association.reinforcement import AssociationReinforcement

        src_id = str(uuid4())
        tgt_id = str(uuid4())

        mock_metadata_store.get_co_retrieval_counts = AsyncMock(
            return_value=[(src_id, tgt_id, 20)]
        )
        mock_metadata_store.get_associations = AsyncMock(
            return_value=[
                {
                    "association_id": str(uuid4()),
                    "source_memory_id": src_id,
                    "target_memory_id": tgt_id,
                    "association_type": "thematic",
                    "strength": 0.9,
                    "shared_cues": [],
                    "description": "test",
                    "reinforcement_count": 0,
                }
            ]
        )

        reinforcer = AssociationReinforcement()
        count = await reinforcer.reinforce_from_retrieval_logs(
            metadata_store=mock_metadata_store,
            graph_store=mock_graph_store,
            user_id="test_user",
            min_co_count=3,
        )

        assert count == 1
        call_args = mock_metadata_store.update_association.call_args
        updates = call_args[0][1]
        # 0.9 + 0.05 * 20 = 1.9, clamped to 1.0
        assert updates["strength"] == pytest.approx(1.0, abs=0.01)

    async def test_no_co_retrieval_counts_returns_zero(
        self, mock_metadata_store, mock_graph_store
    ):
        """When no co-retrieval data exists, return 0 reinforced."""
        from membrain.core.association.reinforcement import AssociationReinforcement

        mock_metadata_store.get_co_retrieval_counts = AsyncMock(return_value=[])

        reinforcer = AssociationReinforcement()
        count = await reinforcer.reinforce_from_retrieval_logs(
            metadata_store=mock_metadata_store,
            graph_store=mock_graph_store,
        )

        assert count == 0

    async def test_pair_below_new_association_threshold_not_created(
        self, mock_metadata_store, mock_graph_store
    ):
        """Pairs with no existing association but co_count < 10 should
        NOT create a new association (only reinforce existing)."""
        from membrain.core.association.reinforcement import AssociationReinforcement

        src_id = str(uuid4())
        tgt_id = str(uuid4())

        # co_count=5, min_co_count=3 → passes min filter, but < 10
        mock_metadata_store.get_co_retrieval_counts = AsyncMock(
            return_value=[(src_id, tgt_id, 5)]
        )
        # No existing association
        mock_metadata_store.get_associations = AsyncMock(return_value=[])

        reinforcer = AssociationReinforcement()
        count = await reinforcer.reinforce_from_retrieval_logs(
            metadata_store=mock_metadata_store,
            graph_store=mock_graph_store,
            user_id="test_user",
            min_co_count=3,
        )

        # Neither reinforced nor created
        assert count == 0
        mock_metadata_store.create_association.assert_not_called()
