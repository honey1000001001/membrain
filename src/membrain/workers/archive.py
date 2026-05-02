"""
MemBrain — Archive Engine (M4.3)

Weekly task that archives memories with very low decay factors or
already marked as ARCHIVED.  Memories are serialized to SQLite
cold storage; PostgreSQL retains memory_id + summary as an index.

Schedule: weekly Sunday at 04:00 UTC
"""

from __future__ import annotations

import asyncio
import traceback
from typing import Any

import structlog

logger = structlog.get_logger(__name__)


class ArchiveEngine:
    """Archive engine — moves decayed/archived memories to cold storage."""

    async def run(self, metadata_store, archive_store) -> dict[str, Any]:
        """
        Archive memories with memory_level == ARCHIVED or decay_factor < 0.05.

        For each qualifying memory:
          1. Serialize full memory data -> archive to SQLite
          2. Remove from active stores (qdrant, neo4j) — delegated to store layer
          3. PostgreSQL retains memory_id + summary as a searchable index

        Returns stats dict.
        """
        from ..config import load_settings

        stats = {
            "archived": 0,
            "deleted_from_vectors": 0,
            "deleted_from_graph": 0,
            "skipped": 0,
            "errors": 0,
        }

        try:
            settings = load_settings()
            archive_threshold = settings.decay.archive_threshold
        except Exception:
            archive_threshold = 0.05

        # ── Ensure archive store is initialized ──────────────────────
        try:
            await archive_store.initialize()
        except Exception as exc:
            logger.error("archive_store_init_failed", error=str(exc))
            return {"errors": 1, "message": "Archive store initialization failed"}

        # ── Scan for archive-eligible memories ───────────────────────
        page = 1
        page_size = 200

        while True:
            try:
                records, total = await metadata_store.list_memories(
                    user_id="default",
                    page=page,
                    page_size=page_size,
                    sort_by="decay_factor",
                    order="asc",
                )
            except Exception as exc:
                logger.error("archive_list_failed", error=str(exc))
                stats["errors"] += 1
                break

            if not records:
                break

            # Process records in order of lowest decay_factor first.
            # Stop early once decay_factor > threshold and level != ARCHIVED,
            # since remaining records won't qualify (sorted asc).
            should_stop = False

            for record in records:
                try:
                    memory_level = record.get("memory_level", "medium_term")
                    decay_factor = record.get("decay_factor", 1.0)

                    is_archived_level = memory_level == "archived"
                    is_decayed = decay_factor < archive_threshold

                    if not is_archived_level and not is_decayed:
                        # Since we sorted by decay_factor asc, once we hit a
                        # record above threshold that isn't ARCHIVED, we can
                        # stop (unless there are scattered ARCHIVED records).
                        # We continue scanning to catch any ARCHIVED records.
                        continue

                    memory_id = record["memory_id"]
                    user_id = record.get("user_id", "default")

                    # 1. Archive to SQLite
                    try:
                        await archive_store.archive_memory(user_id, record)
                        stats["archived"] += 1
                        logger.info(
                            "memory_archived",
                            memory_id=memory_id,
                            decay_factor=decay_factor,
                            memory_level=memory_level,
                        )
                    except Exception as exc:
                        stats["errors"] += 1
                        logger.error(
                            "archive_write_failed",
                            memory_id=memory_id,
                            error=str(exc),
                        )
                        continue  # Skip deletion if archiving failed

                    # 2. Delete from vector store (Qdrant)
                    try:
                        qdrant_point_id = record.get("qdrant_point_id")
                        if qdrant_point_id:
                            from ..storage import QdrantVectorStore
                            vector_store = QdrantVectorStore(settings.storage.qdrant)
                            await vector_store.initialize()
                            await vector_store.delete_by_memory_id(memory_id)
                            stats["deleted_from_vectors"] += 1
                            await vector_store.close()
                    except Exception as exc:
                        logger.warning(
                            "archive_vector_delete_failed",
                            memory_id=memory_id,
                            error=str(exc),
                        )

                    # 3. Delete from graph store (Neo4j)
                    try:
                        from ..storage import Neo4jGraphStore
                        graph_store = Neo4jGraphStore(settings.storage.neo4j)
                        await graph_store.initialize()
                        edges_removed = await graph_store.delete_memory(memory_id)
                        stats["deleted_from_graph"] += 1
                        await graph_store.close()
                        logger.debug(
                            "archive_graph_deleted",
                            memory_id=memory_id,
                            edges_removed=edges_removed,
                        )
                    except Exception as exc:
                        logger.warning(
                            "archive_graph_delete_failed",
                            memory_id=memory_id,
                            error=str(exc),
                        )

                    # 4. Remove from PostgreSQL (the main metadata record)
                    # Per spec: keep memory_id + summary as index.
                    # So we update the record to minimal data rather than deleting.
                    try:
                        await metadata_store.update_memory(
                            memory_id,
                            {
                                "memory_level": "archived",
                                "content_text": None,  # Clear full text
                                "content_media": [],   # Clear media refs
                            },
                        )
                    except Exception as exc:
                        logger.warning(
                            "archive_postgres_update_failed",
                            memory_id=memory_id,
                            error=str(exc),
                        )

                except Exception as exc:
                    stats["errors"] += 1
                    logger.warning(
                        "archive_process_failed",
                        memory_id=record.get("memory_id", "unknown"),
                        error=str(exc),
                    )

            if page * page_size >= total:
                break
            page += 1

        logger.info("archive_complete", **stats)
        return stats


# ── Celery task wrapper ─────────────────────────────────────────────

def _make_archive_task(celery_app):
    """Create the Celery task bound to the given app."""

    @celery_app.task(
        name="membrain.workers.archive.task_archive",
        bind=True,
        max_retries=1,
        default_retry_delay=300,
    )
    def task_archive(self):  # noqa: ANN001
        """Celery task: run the archive engine."""
        logger.info("task_archive_start")

        async def _run():
            from ..config import load_settings
            from ..storage import PostgresMetadataStore, SQLiteArchiveStore

            settings = load_settings()

            metadata_store = PostgresMetadataStore(settings.storage.postgres)
            archive_store = SQLiteArchiveStore()

            try:
                await metadata_store.initialize()
            except Exception as exc:
                logger.error("archive_postgres_init_failed", error=str(exc))
                return {"errors": 1, "message": "PostgreSQL connection failed"}

            engine = ArchiveEngine()
            try:
                result = await engine.run(metadata_store, archive_store)
            finally:
                await metadata_store.close()
                try:
                    await archive_store.close()
                except Exception:
                    pass

            return result

        try:
            stats = asyncio.run(_run())
            logger.info("task_archive_complete", **stats)
            return stats
        except Exception as exc:
            logger.error(
                "task_archive_failed",
                error=str(exc),
                traceback=traceback.format_exc(),
            )
            raise

    return task_archive
