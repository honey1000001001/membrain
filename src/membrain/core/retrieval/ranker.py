"""
MemBrain — Fusion Ranker

Ranks candidate memories using a weighted multi-factor fusion formula.
Combines semantic, cue, emotion, salience, recency, and access scores.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone

import structlog

from membrain.models.emotion import EmotionProfile
from membrain.models.retrieval import ScoredMemory

logger = structlog.get_logger(__name__)


class FusionRanker:
    """Multi-factor fusion ranker for memory retrieval."""

    def rank(
        self,
        candidates: dict[str, dict],
        weights: dict[str, float],
        current_emotion: EmotionProfile,
        current_time: datetime,
        top_k: int = 5,
    ) -> list[ScoredMemory]:
        """Rank candidate memories by weighted fusion score.

        Formula:
            final_score = w_semantic * semantic
                        + w_cue * cue
                        + w_emotion * emotion
                        + w_salience * salience * decay_factor
                        + w_recency * recency_bonus
                        + w_access * access_bonus

        Where:
            emotion_dampening = 1.0 + current_emotion.intensity * 2.0
            recency_bonus = exp(-hours_ago / (168 * emotion_dampening))
            access_bonus = min(access_count / 10.0, 1.0)

        Args:
            candidates: Dict mapping memory_id -> {
                'memory': MemoryRecord,
                'semantic_score': float,
                'cue_score': float,
                'emotion_score': float,
                'activation': float,
            }
            weights: Dict with keys semantic, cue, emotion, salience, recency, access.
            current_emotion: The query's emotional profile (affects recency dampening).
            current_time: Current timestamp for recency calculation.
            top_k: Number of top results to return.

        Returns:
            List of ScoredMemory sorted by final_score descending, truncated to top_k.
        """
        w_semantic = weights.get("semantic", 0.25)
        w_cue = weights.get("cue", 0.25)
        w_emotion = weights.get("emotion", 0.20)
        w_salience = weights.get("salience", 0.15)
        w_recency = weights.get("recency", 0.10)
        w_access = weights.get("access", 0.05)

        # Emotion dampening: higher intensity -> stronger recency bonus
        emotion_dampening = 1.0 + current_emotion.intensity * 2.0

        scored: list[ScoredMemory] = []

        for memory_id, data in candidates.items():
            memory = data["memory"]
            semantic_score = data.get("semantic_score", 0.0)
            cue_score = data.get("cue_score", 0.0)
            emotion_score = data.get("emotion_score", 0.0)

            # Salience with decay
            salience = memory.salience
            decay_factor = memory.decay_factor

            # Recency bonus
            created_at = memory.created_at
            if created_at is None:
                hours_ago = 0.0
            else:
                if created_at.tzinfo is None:
                    created_at = created_at.replace(tzinfo=timezone.utc)
                delta = current_time - created_at
                hours_ago = max(delta.total_seconds() / 3600.0, 0.0)

            recency_bonus = math.exp(-hours_ago / (168.0 * emotion_dampening))

            # Access bonus
            access_count = memory.access_count or 0
            access_bonus = min(access_count / 10.0, 1.0)

            # Final fusion score
            final_score = (
                w_semantic * semantic_score
                + w_cue * cue_score
                + w_emotion * emotion_score
                + w_salience * salience * decay_factor
                + w_recency * recency_bonus
                + w_access * access_bonus
            )

            # Build retrieval path from which channels found this memory
            retrieval_path: list[str] = []
            if semantic_score > 0:
                retrieval_path.append("semantic")
            if cue_score > 0:
                retrieval_path.append("cue")
            if emotion_score > 0:
                retrieval_path.append("emotion")
            if data.get("activation", 0.0) > 0:
                retrieval_path.append("spreading_activation")

            scored.append(
                ScoredMemory(
                    memory=memory,
                    final_score=round(final_score, 6),
                    semantic_score=round(semantic_score, 6),
                    cue_score=round(cue_score, 6),
                    emotion_score=round(emotion_score, 6),
                    salience_score=round(salience * decay_factor, 6),
                    recency_score=round(recency_bonus, 6),
                    access_score=round(access_bonus, 6),
                    retrieval_path=retrieval_path,
                )
            )

        # Sort by final_score descending
        scored.sort(key=lambda s: s.final_score, reverse=True)

        result = scored[:top_k]

        logger.debug(
            "fusion_rank_complete",
            candidate_count=len(candidates),
            ranked_count=len(scored),
            returned_count=len(result),
        )

        return result
