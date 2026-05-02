"""
MemBrain — Decay Engine

Applies time-based decay to memory strength/freshness.
Memories fade over time, but emotionally intense, salient, consolidated,
or frequently-accessed memories decay more slowly.

Decay formula: new = old * exp(-days / half_life)
where half_life is adjusted by emotion, salience, consolidation, and access multipliers.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


class DecayEngine:
    """Applies time-based decay to memories."""

    def __init__(
        self,
        base_half_life_days: int = 365,
        high_emotion_multiplier: float = 3.0,
        high_salience_multiplier: float = 2.0,
        consolidated_multiplier: float = 2.0,
        frequent_access_multiplier: float = 1.5,
        archive_threshold: float = 0.05,
    ) -> None:
        self.base_half_life_days = base_half_life_days
        self.high_emotion_multiplier = high_emotion_multiplier
        self.high_salience_multiplier = high_salience_multiplier
        self.consolidated_multiplier = consolidated_multiplier
        self.frequent_access_multiplier = frequent_access_multiplier
        self.archive_threshold = archive_threshold

    def compute_decayed_value(
        self,
        current_value: float,
        days_elapsed: float,
        half_life: float,
    ) -> float:
        """Apply exponential decay formula: new = old * exp(-days / half_life)."""
        if half_life <= 0:
            return 0.0
        return current_value * math.exp(-days_elapsed / half_life)

    def compute_effective_half_life(
        self,
        emotion_intensity: float = 0.0,
        salience: float = 0.0,
        consolidation_level: float = 0.0,
        access_count: int = 0,
    ) -> float:
        """Compute effective half-life after adjusting for memory characteristics.

        High emotion: half_life *= 3.0
        High salience: half_life *= 2.0
        Consolidated: half_life *= 2.0
        Frequent access: half_life *= 1.5
        """
        half_life = float(self.base_half_life_days)

        if emotion_intensity > 0.7:
            half_life *= self.high_emotion_multiplier

        if salience > 0.7:
            half_life *= self.high_salience_multiplier

        if consolidation_level >= 0.5:
            half_life *= self.consolidated_multiplier

        if access_count >= 10:
            half_life *= self.frequent_access_multiplier

        return half_life

    async def run(self, metadata_store: Any) -> dict[str, Any]:
        """Run decay across all memories.

        Returns stats dict.
        """
        stats = {
            "decayed_count": 0,
            "archive_flagged_count": 0,
            "errors": 0,
        }

        now = datetime.now(timezone.utc)
        page = 1
        page_size = 200

        while True:
            try:
                records, total = await metadata_store.list_memories(
                    user_id="default",
                    page=page,
                    page_size=page_size,
                    sort_by="updated_at",
                    order="asc",
                )
            except Exception as exc:
                logger.error("decay_list_failed", error=str(exc))
                stats["errors"] += 1
                break

            if not records:
                break

            for record in records:
                try:
                    memory_id = record["memory_id"]
                    current_decay = record.get("decay_factor", 1.0)
                    updated_at_str = record.get("updated_at", record.get("created_at", ""))

                    if not updated_at_str:
                        continue

                    updated_at = datetime.fromisoformat(
                        str(updated_at_str).replace("Z", "+00:00")
                    )
                    if updated_at.tzinfo is None:
                        updated_at = updated_at.replace(tzinfo=timezone.utc)

                    days_elapsed = (now - updated_at).total_seconds() / 86400.0
                    if days_elapsed <= 0:
                        continue

                    half_life = self.compute_effective_half_life(
                        emotion_intensity=record.get("emotion_intensity", 0.0),
                        salience=record.get("salience", 0.0),
                        consolidation_level=record.get("consolidation_level", 0.0),
                        access_count=record.get("access_count", 0),
                    )

                    new_decay = self.compute_decayed_value(
                        current_decay, days_elapsed, half_life
                    )
                    new_decay = round(max(0.0, min(1.0, new_decay)), 6)

                    updates: dict[str, Any] = {"decay_factor": new_decay}

                    if new_decay < self.archive_threshold:
                        updates["memory_level"] = "archived"
                        stats["archive_flagged_count"] += 1

                    await metadata_store.update_memory(memory_id, updates)
                    stats["decayed_count"] += 1

                except Exception as exc:
                    stats["errors"] += 1
                    logger.warning(
                        "decay_update_failed",
                        memory_id=record.get("memory_id", "unknown"),
                        error=str(exc),
                    )

            if page * page_size >= total:
                break
            page += 1

        logger.info("decay_complete", **stats)
        return stats
