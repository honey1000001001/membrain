"""
MemBrain — Consolidation Engine (M4.1)

Daily task that promotes frequently-accessed memories toward long-term storage
and identifies low-value memories as archive candidates.

Schedule: daily at 02:00 UTC
"""

from __future__ import annotations

import asyncio
import traceback
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


class ConsolidationEngine:
    """Consolidation engine — promotes memories and discovers co-occurrence associations."""

    async def run(self, metadata_store, graph_store) -> dict[str, Any]:
        """
        Execute consolidation logic.

        Returns stats dict with counts of promoted, archived-candidate,
        and association-reinforced memories.
        """
        from ..config import load_settings

        stats = {
            "consolidation_boosted": 0,
            "promoted_to_long_term": 0,
            "archive_candidates": 0,
            "co_occurrence_pairs": 0,
            "errors": 0,
        }

        try:
            settings = load_settings()
            conf = settings.consolidation
        except Exception:
            # Fallback defaults matching ConsolidationConfig
            class _Conf:
                promotion_threshold: int = 5
                long_term_threshold: float = 0.8
                archive_candidate_days: int = 90
                archive_access_threshold: int = 2
            conf = _Conf()

        now = datetime.now(timezone.utc)
        cutoff_date = now - timedelta(days=conf.archive_candidate_days)

        # ── Phase 1: Consolidation boost ─────────────────────────────
        # Scan all memories in pages; filter in Python for robustness
        page = 1
        page_size = 200

        while True:
            try:
                records, total = await metadata_store.list_memories(
                    user_id="default",
                    page=page,
                    page_size=page_size,
                    sort_by="access_count",
                    order="desc",
                )
            except Exception as exc:
                logger.error("consolidation_list_failed", error=str(exc))
                stats["errors"] += 1
                break

            if not records:
                break

            for record in records:
                try:
                    memory_id = record["memory_id"]
                    access_count = record.get("access_count", 0)
                    current_level = record.get("consolidation_level", 0.0)

                    # Skip if not eligible
                    if access_count < conf.promotion_threshold or current_level >= 1.0:
                        continue

                    # Compute boost
                    boost = 0.1 * (1.0 - current_level)
                    new_level = min(current_level + boost, 1.0)

                    updates: dict[str, Any] = {
                        "consolidation_level": new_level,
                    }

                    # Promote to LONG_TERM if threshold reached
                    if new_level >= conf.long_term_threshold:
                        updates["memory_level"] = "long_term"
                        stats["promoted_to_long_term"] += 1

                    await metadata_store.update_memory(memory_id, updates)
                    stats["consolidation_boosted"] += 1

                    logger.debug(
                        "consolidation_boosted",
                        memory_id=memory_id,
                        old_level=current_level,
                        new_level=new_level,
                        access_count=access_count,
                    )

                except Exception as exc:
                    stats["errors"] += 1
                    logger.warning(
                        "consolidation_update_failed",
                        memory_id=record.get("memory_id", "unknown"),
                        error=str(exc),
                    )

            if page * page_size >= total:
                break
            page += 1

        # ── Phase 2: Identify archive candidates ─────────────────────
        # consolidation_level < 0.1 AND access_count < 2 AND created > 90 days ago
        page = 1
        while True:
            try:
                records, total = await metadata_store.list_memories(
                    user_id="default",
                    page=page,
                    page_size=page_size,
                    sort_by="created_at",
                    order="asc",
                )
            except Exception as exc:
                logger.error("consolidation_archive_scan_failed", error=str(exc))
                stats["errors"] += 1
                break

            if not records:
                break

            # If the oldest record is newer than cutoff, stop scanning
            try:
                oldest_str = records[0].get("created_at", "")
                if oldest_str:
                    oldest = datetime.fromisoformat(str(oldest_str).replace("Z", "+00:00"))
                    if oldest.tzinfo is None:
                        oldest = oldest.replace(tzinfo=timezone.utc)
                    if oldest > cutoff_date:
                        break  # All remaining records are too new
            except (ValueError, IndexError):
                pass

            for record in records:
                try:
                    created_at_str = record.get("created_at")
                    if not created_at_str:
                        continue

                    created_at = datetime.fromisoformat(
                        str(created_at_str).replace("Z", "+00:00")
                    )
                    if created_at.tzinfo is None:
                        created_at = created_at.replace(tzinfo=timezone.utc)

                    consolidation = record.get("consolidation_level", 0.0)
                    access = record.get("access_count", 0)

                    if (
                        consolidation < 0.1
                        and access < conf.archive_access_threshold
                        and created_at < cutoff_date
                    ):
                        memory_id = record["memory_id"]
                        await metadata_store.update_memory(
                            memory_id,
                            {"memory_level": "archived"},
                        )
                        stats["archive_candidates"] += 1
                        logger.info(
                            "archive_candidate_marked",
                            memory_id=memory_id,
                            consolidation_level=consolidation,
                            access_count=access,
                        )

                except Exception as exc:
                    stats["errors"] += 1
                    logger.warning(
                        "archive_candidate_check_failed",
                        memory_id=record.get("memory_id", "unknown"),
                        error=str(exc),
                    )

            if page * page_size >= total:
                break
            page += 1

        # ── Phase 3: Co-occurrence from retrieval logs ───────────────
        try:
            stats["co_occurrence_pairs"] = await self._analyze_co_occurrence(
                metadata_store, graph_store,
            )
        except Exception as exc:
            stats["errors"] += 1
            logger.warning("co_occurrence_analysis_failed", error=str(exc))

        logger.info("consolidation_complete", **stats)
        return stats

    async def _analyze_co_occurrence(
        self, metadata_store, graph_store,
    ) -> int:
        """
        Analyze retrieval logs for co-occurrence patterns and reinforce
        associations between memories that are frequently retrieved together.
        """
        pairs_reinforced = 0

        try:
            session = await metadata_store._get_session()
        except Exception:
            return 0

        try:
            from sqlalchemy import select
            from ..storage.postgres_store import RetrievalLogRow

            yesterday = datetime.now(timezone.utc) - timedelta(hours=24)
            result = await session.execute(
                select(RetrievalLogRow).filter(
                    RetrievalLogRow.created_at >= yesterday
                )
            )
            logs = result.scalars().all()

            # Group by query_id
            query_groups: dict[str, list[str]] = defaultdict(list)
            for log in logs:
                query_groups[log.query_id].append(str(log.memory_id))

            # Find co-occurring pairs
            co_occurring: dict[tuple[str, str], int] = defaultdict(int)
            for query_id, memory_ids in query_groups.items():
                unique_ids = list(set(memory_ids))
                for i in range(len(unique_ids)):
                    for j in range(i + 1, len(unique_ids)):
                        pair = tuple(sorted([unique_ids[i], unique_ids[j]]))
                        co_occurring[pair] += 1

            # Reinforce associations for pairs that co-occur >= 3 times
            for (mem_a, mem_b), count in co_occurring.items():
                if count >= 3:
                    try:
                        if graph_store is not None:
                            strength = min(0.3 * count, 1.0)
                            await graph_store.create_association(
                                source_id=mem_a,
                                target_id=mem_b,
                                assoc_type="temporal",
                                strength=strength,
                                shared_cues=[],
                                description=f"Co-occurred {count}x in retrieval",
                            )
                        pairs_reinforced += 1
                    except Exception as exc:
                        logger.debug(
                            "association_reinforce_failed",
                            mem_a=mem_a, mem_b=mem_b, error=str(exc),
                        )

        except Exception as exc:
            logger.debug("co_occurrence_query_failed", error=str(exc))
        finally:
            await session.close()

        return pairs_reinforced


# ── Celery task wrapper ─────────────────────────────────────────────

def _make_consolidation_task(celery_app):
    """Create the Celery task bound to the given app."""

    @celery_app.task(
        name="membrain.workers.consolidation.task_consolidate",
        bind=True,
        max_retries=1,
        default_retry_delay=300,
    )
    def task_consolidate(self):  # noqa: ANN001
        """Celery task: run the consolidation engine."""
        logger.info("task_consolidate_start")

        async def _run():
            from ..config import load_settings
            from ..storage import PostgresMetadataStore, Neo4jGraphStore

            settings = load_settings()

            metadata_store = PostgresMetadataStore(settings.storage.postgres)
            try:
                await metadata_store.initialize()
            except Exception as exc:
                logger.error("consolidation_postgres_init_failed", error=str(exc))
                return {"errors": 1, "message": "PostgreSQL connection failed"}

            graph_store = None
            try:
                graph_store = Neo4jGraphStore(settings.storage.neo4j)
                await graph_store.initialize()
            except Exception as exc:
                logger.warning("consolidation_neo4j_init_failed", error=str(exc))

            engine = ConsolidationEngine()
            try:
                result = await engine.run(metadata_store, graph_store)
            finally:
                await metadata_store.close()
                if graph_store is not None:
                    try:
                        await graph_store.close()
                    except Exception:
                        pass

            return result

        try:
            stats = asyncio.run(_run())
            logger.info("task_consolidate_complete", **stats)
            return stats
        except Exception as exc:
            logger.error(
                "task_consolidate_failed",
                error=str(exc),
                traceback=traceback.format_exc(),
            )
            raise

    return task_consolidate
