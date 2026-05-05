"""
MemBrain — Embedding Fusion Module

Fuses multi-modal embeddings (text, visual, audio) into a single vector
via weighted average with L2 normalization. Graceful degradation when
some modalities are absent.

Supports an API-based 'multimodal_enriched' mode where the text embedding
already contains concatenated descriptions from all modalities.
"""

from __future__ import annotations

import math

import structlog

logger = structlog.get_logger()

# Default fusion weights
DEFAULT_WEIGHTS: dict[str, float] = {
    "text": 0.5,
    "visual": 0.3,
    "audio": 0.2,
}

# Weights for API-based multimodal enriched mode (single unified embedding)
MULTIMODAL_ENRICHED_WEIGHTS: dict[str, float] = {
    "text": 1.0,
}


def _l2_normalize(vec: list[float]) -> list[float]:
    """L2-normalize a vector in-place semantics (returns new list)."""
    norm = math.sqrt(sum(x * x for x in vec))
    if norm < 1e-12:
        return vec
    return [x / norm for x in vec]


def _is_valid_embedding(vec: list[float] | None) -> bool:
    """Check if an embedding is non-None and non-trivial (not all zeros)."""
    if vec is None or len(vec) == 0:
        return False
    return any(v != 0.0 for v in vec)


def fuse_embeddings(
    embeddings: dict[str, list[float]],
    weights: dict[str, float] | None = None,
    mode: str = "standard",
) -> list[float]:
    """
    Fuse multi-modal embeddings into a single vector via weighted average + L2 norm.

    Parameters
    ----------
    embeddings : dict[str, list[float]]
        Mapping of modality name to embedding vector.
        Keys are typically: "text", "visual", "audio".
    weights : dict[str, float] | None
        Per-modality fusion weights. Defaults depend on mode.
    mode : str
        Fusion mode:
        - "standard": Traditional weighted average across modalities
          (default weights: text=0.5, visual=0.3, audio=0.2)
        - "multimodal_enriched": Text embedding already contains descriptions
          from all modalities (from API-based describe/transcribe pipeline).
          Uses weight text=1.0, ignoring visual/audio weights.

    Returns
    -------
    list[float]
        The fused embedding vector, L2-normalized.

    Degradation
    -----------
    - If only text embedding is present, returns it (L2-normalized).
    - If all embeddings are missing/zero, returns an empty list.
    - Weights are re-normalized among available modalities.
    """
    if mode == "multimodal_enriched":
        # In enriched mode, the text embedding already contains all modal info.
        # We use only the text embedding with weight 1.0.
        if weights is None:
            weights = MULTIMODAL_ENRICHED_WEIGHTS
        logger.debug(
            "Using multimodal_enriched fusion mode",
            available_keys=list(embeddings.keys()),
        )
    else:
        if weights is None:
            weights = DEFAULT_WEIGHTS

    # Filter to only valid (non-zero, non-None) embeddings
    available: dict[str, list[float]] = {}
    for key, vec in embeddings.items():
        if _is_valid_embedding(vec):
            available[key] = vec

    if not available:
        logger.warning("No valid embeddings to fuse")
        return []

    # Degradation: single modality — just return it normalized
    if len(available) == 1:
        key = next(iter(available))
        logger.debug("Single modality available, returning as fused", modality=key)
        return _l2_normalize(available[key])

    # Determine target dimension from the first available embedding
    target_dim = len(next(iter(available.values())))

    # Collect weights for available modalities, re-normalize
    avail_weights: dict[str, float] = {}
    for key in available:
        avail_weights[key] = weights.get(key, 0.0)

    total_weight = sum(avail_weights.values())
    if total_weight < 1e-12:
        # Equal weights fallback
        for key in avail_weights:
            avail_weights[key] = 1.0 / len(avail_weights)
        total_weight = 1.0

    # Weighted average
    fused = [0.0] * target_dim
    for key, vec in available.items():
        w = avail_weights[key] / total_weight
        # If dimension mismatch, pad or truncate
        for i in range(min(len(vec), target_dim)):
            fused[i] += w * vec[i]

    # L2 normalize
    fused = _l2_normalize(fused)

    logger.debug(
        "Embeddings fused",
        modalities=list(available.keys()),
        weights={k: round(v / total_weight, 3) for k, v in avail_weights.items()},
        dim=target_dim,
        mode=mode,
    )

    return fused
