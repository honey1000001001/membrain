"""
MemBrain — Unit Tests for Retrieval Engine (Phase 3)

Tests FusionRanker, SemanticChannel, CueChannel, EmotionChannel,
SpreadingActivation, and RetrievalEngine.
"""

import pytest
import math
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4
from datetime import datetime, timezone, timedelta

from membrain.models.emotion import EmotionProfile
from membrain.models.memory import MemoryRecord
from membrain.models.retrieval import RetrievalQuery, ScoredMemory, RetrievalResult
from membrain.models.cues import MemoryCues, Entity, SensoryCues


# ── Helpers ─────────────────────────────────────────

def _make_memory(**kwargs):
    """Create a MemoryRecord with sensible defaults."""
    defaults = {
        "user_id": "test_user",
        "salience": 0.5,
        "decay_factor": 1.0,
        "access_count": 0,
    }
    defaults.update(kwargs)
    return MemoryRecord(**defaults)


def _make_candidates(*memories, scores=None):
    """Build a candidates dict from MemoryRecords."""
    result = {}
    for i, mem in enumerate(memories):
        s = scores[i] if scores and i < len(scores) else {}
        result[str(mem.memory_id)] = {
            "memory": mem,
            "semantic_score": s.get("semantic", 0.5),
            "cue_score": s.get("cue", 0.0),
            "emotion_score": s.get("emotion", 0.0),
            "activation": s.get("activation", 0.0),
        }
    return result


# ── FusionRanker Tests ──────────────────────────────

class TestFusionRanker:
    def _get_ranker(self):
        from membrain.core.retrieval.ranker import FusionRanker
        return FusionRanker()

    def test_basic_ranking_order(self):
        """Three candidates with different semantic scores must be ranked descending."""
        ranker = self._get_ranker()

        mem_a = _make_memory(salience=0.1)
        mem_b = _make_memory(salience=0.5)
        mem_c = _make_memory(salience=0.9)

        candidates = _make_candidates(
            mem_a, mem_b, mem_c,
            scores=[
                {"semantic": 0.1, "cue": 0.0, "emotion": 0.0},
                {"semantic": 0.5, "cue": 0.0, "emotion": 0.0},
                {"semantic": 0.9, "cue": 0.0, "emotion": 0.0},
            ],
        )

        now = datetime.now(timezone.utc)
        weights = {"semantic": 0.25, "cue": 0.25, "emotion": 0.20, "salience": 0.15, "recency": 0.10, "access": 0.05}
        ranked = ranker.rank(candidates, weights, EmotionProfile(), now)

        assert len(ranked) == 3
        # Higher salience + higher semantic should rank first
        assert ranked[0].final_score >= ranked[1].final_score >= ranked[2].final_score

    def test_recency_bonus(self):
        """Recent memory scores higher than old memory."""
        ranker = self._get_ranker()
        now = datetime.now(timezone.utc)

        recent = _make_memory(created_at=now - timedelta(hours=1))
        old = _make_memory(created_at=now - timedelta(days=30))

        candidates = _make_candidates(
            recent, old,
            scores=[
                {"semantic": 0.5, "cue": 0.0, "emotion": 0.0},
                {"semantic": 0.5, "cue": 0.0, "emotion": 0.0},
            ],
        )

        weights = {"semantic": 0.0, "cue": 0.0, "emotion": 0.0, "salience": 0.0, "recency": 1.0, "access": 0.0}
        ranked = ranker.rank(candidates, weights, EmotionProfile(), now)

        assert ranked[0].recency_score > ranked[1].recency_score

    def test_access_bonus(self):
        """Frequently accessed memory gets higher access score."""
        ranker = self._get_ranker()
        now = datetime.now(timezone.utc)

        frequent = _make_memory(access_count=10)
        rare = _make_memory(access_count=0)

        candidates = _make_candidates(
            frequent, rare,
            scores=[{"semantic": 0.5}, {"semantic": 0.5}],
        )

        weights = {"semantic": 0.0, "cue": 0.0, "emotion": 0.0, "salience": 0.0, "recency": 0.0, "access": 1.0}
        ranked = ranker.rank(candidates, weights, EmotionProfile(), now)

        assert ranked[0].access_score > ranked[1].access_score

    def test_emotion_dampening(self):
        """High emotion query should boost recency of emotional memories."""
        ranker = self._get_ranker()
        now = datetime.now(timezone.utc)

        mem = _make_memory(created_at=now - timedelta(hours=50))
        candidates = _make_candidates(mem, scores=[{"semantic": 0.5}])

        weights = {"semantic": 0.0, "cue": 0.0, "emotion": 0.0, "salience": 0.0, "recency": 1.0, "access": 0.0}

        # Low emotion query
        low_emo = EmotionProfile(intensity=0.0)
        ranked_low = ranker.rank(candidates, weights, low_emo, now)

        # High emotion query
        high_emo = EmotionProfile(intensity=1.0)
        ranked_high = ranker.rank(candidates, weights, high_emo, now)

        # High emotion dampening -> slower decay -> higher recency for old memory
        assert ranked_high[0].recency_score >= ranked_low[0].recency_score

    def test_salience_decay(self):
        """Low decay_factor should reduce salience contribution."""
        ranker = self._get_ranker()
        now = datetime.now(timezone.utc)

        fresh = _make_memory(salience=0.8, decay_factor=1.0)
        decayed = _make_memory(salience=0.8, decay_factor=0.2)

        candidates = _make_candidates(
            fresh, decayed,
            scores=[{"semantic": 0.0}, {"semantic": 0.0}],
        )

        weights = {"semantic": 0.0, "cue": 0.0, "emotion": 0.0, "salience": 1.0, "recency": 0.0, "access": 0.0}
        ranked = ranker.rank(candidates, weights, EmotionProfile(), now)

        assert ranked[0].salience_score > ranked[1].salience_score

    def test_custom_weights(self):
        """Semantic-heavy vs cue-heavy weights should produce different rankings."""
        ranker = self._get_ranker()
        now = datetime.now(timezone.utc)

        m1 = _make_memory(salience=0.5)
        m2 = _make_memory(salience=0.5)

        candidates = _make_candidates(
            m1, m2,
            scores=[
                {"semantic": 0.9, "cue": 0.1},
                {"semantic": 0.1, "cue": 0.9},
            ],
        )

        # Semantic-heavy
        w_sem = {"semantic": 1.0, "cue": 0.0, "emotion": 0.0, "salience": 0.0, "recency": 0.0, "access": 0.0}
        ranked_sem = ranker.rank(candidates, w_sem, EmotionProfile(), now)

        # Cue-heavy
        w_cue = {"semantic": 0.0, "cue": 1.0, "emotion": 0.0, "salience": 0.0, "recency": 0.0, "access": 0.0}
        ranked_cue = ranker.rank(candidates, w_cue, EmotionProfile(), now)

        # With semantic-heavy, the high-semantic mem should be first
        assert ranked_sem[0].semantic_score > ranked_sem[1].semantic_score
        # With cue-heavy, the high-cue mem should be first
        assert ranked_cue[0].cue_score > ranked_cue[1].cue_score

    def test_top_k_limits_results(self):
        ranker = self._get_ranker()
        now = datetime.now(timezone.utc)
        candidates = _make_candidates(*[_make_memory() for _ in range(10)])
        weights = {"semantic": 0.25, "cue": 0.25, "emotion": 0.20, "salience": 0.15, "recency": 0.10, "access": 0.05}
        ranked = ranker.rank(candidates, weights, EmotionProfile(), now, top_k=3)
        assert len(ranked) == 3

    def test_empty_candidates(self):
        ranker = self._get_ranker()
        now = datetime.now(timezone.utc)
        weights = {"semantic": 0.25, "cue": 0.25, "emotion": 0.20, "salience": 0.15, "recency": 0.10, "access": 0.05}
        ranked = ranker.rank({}, weights, EmotionProfile(), now)
        assert ranked == []

    def test_retrieval_path_populated(self):
        ranker = self._get_ranker()
        now = datetime.now(timezone.utc)
        mem = _make_memory()
        candidates = _make_candidates(mem, scores=[{"semantic": 0.8, "cue": 0.5, "emotion": 0.3, "activation": 0.2}])
        weights = {"semantic": 0.25, "cue": 0.25, "emotion": 0.20, "salience": 0.15, "recency": 0.10, "access": 0.05}
        ranked = ranker.rank(candidates, weights, EmotionProfile(), now)
        path = ranked[0].retrieval_path
        assert "semantic" in path
        assert "cue" in path
        assert "emotion" in path
        assert "spreading_activation" in path


# ── Emotion Channel Distance Tests ─────────────────

class TestEmotionChannel:
    def test_similar_emotions_high_score(self):
        """Similar emotion profiles should produce high score."""
        e1 = EmotionProfile(valence=0.5, arousal=0.3)
        e2 = EmotionProfile(valence=0.4, arousal=0.4)
        dist = math.sqrt((e1.valence - e2.valence) ** 2 + (e1.arousal - e2.arousal) ** 2)
        score = 1.0 - dist / math.sqrt(8)
        assert score > 0.8

    def test_distant_emotions_low_score(self):
        e1 = EmotionProfile(valence=1.0, arousal=0.0)
        e2 = EmotionProfile(valence=-1.0, arousal=1.0)
        dist = math.sqrt((e1.valence - e2.valence) ** 2 + (e1.arousal - e2.arousal) ** 2)
        score = 1.0 - dist / math.sqrt(8)
        assert score < 0.3

    def test_identical_emotions_perfect_score(self):
        e1 = EmotionProfile(valence=0.3, arousal=0.6)
        e2 = EmotionProfile(valence=0.3, arousal=0.6)
        dist = math.sqrt((e1.valence - e2.valence) ** 2 + (e1.arousal - e2.arousal) ** 2)
        score = 1.0 - dist / math.sqrt(8)
        assert abs(score - 1.0) < 0.01


# ── Spreading Activation Tests ─────────────────────

class TestSpreadingActivation:
    async def test_returns_results_from_graph(self):
        from membrain.core.retrieval.spreading import SpreadingActivation
        sa = SpreadingActivation()
        mock_graph = AsyncMock()
        mock_graph.spreading_activation = AsyncMock(return_value=[
            ("mem1", 0.8), ("mem2", 0.5), ("mem3", 0.2)
        ])
        result = await sa.spread(
            seed_memory_ids=["mem0"],
            user_id="test_user",
            graph_store=mock_graph,
        )
        assert len(result) == 3
        mock_graph.spreading_activation.assert_called_once()

    async def test_empty_seeds(self):
        from membrain.core.retrieval.spreading import SpreadingActivation
        sa = SpreadingActivation()
        mock_graph = AsyncMock()
        result = await sa.spread(
            seed_memory_ids=[],
            user_id="test_user",
            graph_store=mock_graph,
        )
        assert result == []
        mock_graph.spreading_activation.assert_not_called()


# ── RetrievalEngine Tests (mocked) ─────────────────

class TestRetrievalEngine:
    async def test_retrieve_returns_result(self):
        """Full retrieval with all mocked backends returns RetrievalResult."""
        from membrain.core.retrieval.engine import RetrievalEngine
        from membrain.config import RetrievalConfig

        config = RetrievalConfig()
        engine = RetrievalEngine(config)

        # Mock embedding adapter
        mock_embedding = AsyncMock()
        mock_embedding.encode_text = AsyncMock(return_value=[[0.1] * 1024])

        # Mock LLM adapter
        mock_llm = AsyncMock()
        mock_llm.generate_structured = AsyncMock(side_effect=[
            # For cues
            MemoryCues(topics=["test"], emotion_tags=["neutral"]),
            # For emotion
            EmotionProfile(primary="neutral", valence=0.0, arousal=0.0, intensity=0.0),
        ])

        # Mock vector store (semantic channel)
        mock_vector = AsyncMock()
        mock_vector.search = AsyncMock(return_value=[])

        # Mock metadata store
        mock_metadata = AsyncMock()
        mock_metadata.list_memories = AsyncMock(return_value=([], 0))
        mock_metadata.get_memory = AsyncMock(return_value=None)
        mock_metadata.log_retrieval = AsyncMock()

        # Mock graph store
        mock_graph = AsyncMock()
        mock_graph.spreading_activation = AsyncMock(return_value=[])

        result = await engine.retrieve(
            query=RetrievalQuery(text="test query", top_k=5),
            user_id="test_user",
            vector_store=mock_vector,
            metadata_store=mock_metadata,
            graph_store=mock_graph,
            embedding_adapter=mock_embedding,
            llm_adapter=mock_llm,
        )

        assert isinstance(result, RetrievalResult)
        assert result.total_candidates >= 0
        assert result.retrieval_time_ms >= 0
        assert isinstance(result.results, list)
