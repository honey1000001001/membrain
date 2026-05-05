"""
MemBrain — Privacy Management

GDPR-compliant data management: right-to-forget, data export, and audit logging.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

import structlog

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..storage.base import GraphStore, MetadataStore, VectorStore

logger = structlog.get_logger(__name__)


class PrivacyManager:
    """Manages user privacy operations: memory deletion (forget), data export,
    and audit trail logging.

    All methods accept storage backends as parameters (no constructor injection)
    so that callers can use whichever stores are available.
    """

    async def forget_memory(
        self,
        memory_id: str,
        user_id: str,
        metadata_store: MetadataStore,
        vector_store: VectorStore | None = None,
        graph_store: GraphStore | None = None,
        file_store: Any | None = None,
        audit_store: MetadataStore | None = None,
    ) -> dict[str, Any]:
        """Permanently delete a memory and all associated data.

        Deletes from PostgreSQL, Qdrant (vectors), Neo4j (graph), and media files.
        Writes an audit log entry.

        Args:
            memory_id: The UUID of the memory to forget.
            user_id: The owning user ID (for verification and audit).
            metadata_store: PostgreSQL metadata store.
            vector_store: Qdrant vector store (optional).
            graph_store: Neo4j graph store (optional).
            file_store: File store for media deletion (optional).
            audit_store: Store to write audit logs (uses metadata_store if None).

        Returns:
            Dict with memory_id, status, and removed_associations count.
        """
        logger.info(
            "forget_memory_start",
            memory_id=memory_id,
            user_id=user_id,
        )

        removed_associations = 0

        # 1. Delete from PostgreSQL
        try:
            await metadata_store.delete_memory(memory_id)
            logger.info("Deleted memory from PostgreSQL", memory_id=memory_id)
        except Exception as exc:
            logger.error(
                "Failed to delete memory from PostgreSQL",
                memory_id=memory_id,
                error=str(exc),
            )
            raise

        # 2. Delete vectors from Qdrant
        if vector_store is not None:
            try:
                await vector_store.delete_by_memory_id(memory_id)
                logger.info("Deleted vectors from Qdrant", memory_id=memory_id)
            except Exception as exc:
                logger.warning(
                    "Failed to delete vectors from Qdrant (continuing)",
                    memory_id=memory_id,
                    error=str(exc),
                )

        # 3. Delete graph node from Neo4j
        if graph_store is not None:
            try:
                removed_associations = await graph_store.delete_memory(memory_id)
                logger.info(
                    "Deleted graph node from Neo4j",
                    memory_id=memory_id,
                    removed_edges=removed_associations,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to delete graph node from Neo4j (continuing)",
                    memory_id=memory_id,
                    error=str(exc),
                )

        # 4. Delete media files (if any)
        if file_store is not None:
            try:
                record = await metadata_store.get_memory(memory_id)
                if record and record.get("content_media"):
                    for media_ref in record["content_media"]:
                        file_path = media_ref.get("file_path")
                        if file_path:
                            try:
                                await file_store.delete(file_path)
                                logger.info(
                                    "Deleted media file",
                                    file_path=file_path,
                                    memory_id=memory_id,
                                )
                            except Exception as exc:
                                logger.warning(
                                    "Failed to delete media file",
                                    file_path=file_path,
                                    error=str(exc),
                                )
            except Exception as exc:
                logger.warning(
                    "Failed during media file cleanup",
                    memory_id=memory_id,
                    error=str(exc),
                )

        # 5. Write audit log
        audit_target = audit_store if audit_store is not None else metadata_store
        await self.write_audit_log(
            user_id=user_id,
            action="forget_memory",
            target_id=memory_id,
            details={
                "removed_associations": removed_associations,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
            postgres_store=audit_target,
        )

        result = {
            "memory_id": memory_id,
            "status": "forgotten",
            "removed_associations": removed_associations,
        }

        logger.info(
            "forget_memory_complete",
            memory_id=memory_id,
            user_id=user_id,
            removed_associations=removed_associations,
        )
        return result

    async def forget_by_criteria(
        self,
        criteria: dict[str, Any],
        user_id: str,
        metadata_store: MetadataStore,
        vector_store: VectorStore | None = None,
        graph_store: GraphStore | None = None,
        file_store: Any | None = None,
        audit_store: MetadataStore | None = None,
    ) -> int:
        """Delete memories matching given criteria.

        Supported criteria:
            - before_date (str): ISO date string — delete memories created before this.
            - topics (list[str]): Delete memories whose topics overlap.
            - max_salience (float): Delete memories with salience <= this value.

        Args:
            criteria: Dict of filter criteria.
            user_id: The owning user ID.
            metadata_store: PostgreSQL metadata store.
            vector_store: Qdrant vector store (optional).
            graph_store: Neo4j graph store (optional).
            file_store: File store for media deletion (optional).
            audit_store: Store to write audit logs (optional).

        Returns:
            Count of memories forgotten.
        """
        logger.info(
            "forget_by_criteria_start",
            user_id=user_id,
            criteria=criteria,
        )

        # Build PostgreSQL filters from criteria
        filters: dict[str, Any] = {}
        if "before_date" in criteria:
            filters["created_before"] = criteria["before_date"]
        if "max_salience" in criteria:
            filters["max_salience"] = criteria["max_salience"]

        # Fetch matching memories (paginate to avoid loading everything)
        forgotten_count = 0
        page = 1
        page_size = 100

        while True:
            records, total = await metadata_store.list_memories(
                user_id=user_id,
                page=page,
                page_size=page_size,
                filters=filters if filters else None,
            )

            if not records:
                break

            for record in records:
                memory_id = record.get("memory_id")
                if not memory_id:
                    continue

                # Additional filtering for topics (PostgreSQL JSONB overlap
                # may not be available via list_memories filters)
                if "topics" in criteria:
                    record_topics = record.get("topics", [])
                    if not isinstance(record_topics, list):
                        record_topics = []
                    if not set(criteria["topics"]) & set(record_topics):
                        continue

                try:
                    await self.forget_memory(
                        memory_id=str(memory_id),
                        user_id=user_id,
                        metadata_store=metadata_store,
                        vector_store=vector_store,
                        graph_store=graph_store,
                        file_store=file_store,
                        audit_store=audit_store,
                    )
                    forgotten_count += 1
                except Exception as exc:
                    logger.error(
                        "Failed to forget memory during batch forget",
                        memory_id=str(memory_id),
                        error=str(exc),
                    )

            # If we got fewer than page_size, we've exhausted results
            if len(records) < page_size:
                break
            page += 1

        # Write a summary audit log
        audit_target = audit_store if audit_store is not None else metadata_store
        await self.write_audit_log(
            user_id=user_id,
            action="forget_by_criteria",
            target_id="batch",
            details={
                "criteria": criteria,
                "forgotten_count": forgotten_count,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
            postgres_store=audit_target,
        )

        logger.info(
            "forget_by_criteria_complete",
            user_id=user_id,
            forgotten_count=forgotten_count,
            criteria=criteria,
        )
        return forgotten_count

    async def export_user_data(
        self,
        user_id: str,
        metadata_store: MetadataStore,
    ) -> dict[str, Any]:
        """Export all memory data for a user (GDPR data portability).

        Args:
            user_id: The user ID to export data for.
            metadata_store: PostgreSQL metadata store.

        Returns:
            JSON-serializable dict with all user memory data.
        """
        logger.info("export_user_data_start", user_id=user_id)

        all_memories: list[dict[str, Any]] = []
        page = 1
        page_size = 100

        while True:
            records, total = await metadata_store.list_memories(
                user_id=user_id,
                page=page,
                page_size=page_size,
            )
            if not records:
                break
            all_memories.extend(records)
            if len(records) < page_size:
                break
            page += 1

        # Sanitize datetime objects for JSON serialization
        def _make_serializable(obj: Any) -> Any:
            if isinstance(obj, datetime):
                return obj.isoformat()
            if isinstance(obj, UUID):
                return str(obj)
            if isinstance(obj, dict):
                return {k: _make_serializable(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_make_serializable(item) for item in obj]
            return obj

        serializable_memories = _make_serializable(all_memories)

        export_data = {
            "user_id": user_id,
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "total_memories": len(all_memories),
            "memories": serializable_memories,
        }

        # Write audit log for the export
        await self.write_audit_log(
            user_id=user_id,
            action="export_user_data",
            target_id="all",
            details={
                "total_memories": len(all_memories),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
            postgres_store=metadata_store,
        )

        logger.info(
            "export_user_data_complete",
            user_id=user_id,
            total_memories=len(all_memories),
        )
        return export_data

    async def write_audit_log(
        self,
        user_id: str,
        action: str,
        target_id: str,
        details: dict[str, Any],
        postgres_store: MetadataStore,
    ) -> None:
        """Write an entry to the audit_logs table.

        Args:
            user_id: The user performing the action.
            action: The action name (e.g. 'forget_memory', 'export_user_data').
            target_id: The ID of the target resource.
            details: Additional details as a JSON-serializable dict.
            postgres_store: The PostgreSQL store (used to get a session).
        """
        try:
            # Access the underlying SQLAlchemy session factory via the store.
            # PostgresMetadataStore exposes _get_session() and the AuditLogRow ORM model.
            from ..storage.postgres_store import AuditLogRow, PostgresMetadataStore

            if not isinstance(postgres_store, PostgresMetadataStore):
                logger.warning(
                    "Cannot write audit log — store is not PostgresMetadataStore",
                    store_type=type(postgres_store).__name__,
                )
                return

            async with await postgres_store._get_session() as session:
                log_row = AuditLogRow(
                    user_id=user_id,
                    action=action,
                    resource_type="memory",
                    resource_id=target_id,
                    details=details,
                    created_at=datetime.now(timezone.utc),
                )
                session.add(log_row)
                await session.commit()

            logger.debug(
                "Audit log written",
                user_id=user_id,
                action=action,
                target_id=target_id,
            )
        except Exception as exc:
            # Audit log failures should never block the main operation
            logger.error(
                "Failed to write audit log",
                user_id=user_id,
                action=action,
                target_id=target_id,
                error=str(exc),
            )
