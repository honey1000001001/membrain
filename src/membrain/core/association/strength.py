"""
MemBrain — Association Strength Utilities

Provides cosine similarity and other distance/similarity functions
for computing association strengths between memories.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors.

    Returns 0.0 if either vector is zero-length or has zero magnitude.
    """
    if not a or not b or len(a) != len(b):
        return 0.0

    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot / (norm_a * norm_b)


def cosine_distance(a: list[float], b: list[float]) -> float:
    """Compute cosine distance (1 - cosine_similarity)."""
    return 1.0 - cosine_similarity(a, b)


def temporal_strength(
    time_a: datetime,
    time_b: datetime,
    window_minutes: int = 60,
) -> float:
    """Compute temporal association strength based on time proximity.

    Returns 1.0 - (time_diff_minutes / window_minutes) if within window,
    0.0 otherwise.
    """
    delta = abs((time_a - time_b).total_seconds() / 60.0)
    if delta > window_minutes:
        return 0.0
    return 1.0 - (delta / window_minutes)


def semantic_strength(
    embedding_a: list[float],
    embedding_b: list[float],
    threshold: float = 0.7,
) -> float:
    """Compute semantic association strength.

    Returns cosine similarity if >= threshold, else 0.0.
    """
    sim = cosine_similarity(embedding_a, embedding_b)
    return sim if sim >= threshold else 0.0


def entity_strength(
    entities_a: list[str],
    entities_b: list[str],
) -> float:
    """Compute entity-based association strength.

    Returns shared_count / total_unique_count.
    """
    set_a = set(e.lower() for e in entities_a)
    set_b = set(e.lower() for e in entities_b)

    if not set_a and not set_b:
        return 0.0

    shared = set_a & set_b
    total = set_a | set_b

    return len(shared) / len(total) if total else 0.0
