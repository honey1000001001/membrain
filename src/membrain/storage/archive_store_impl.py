"""
MemBrain — Archive Store (SQLite)

Cold-storage archive using aiosqlite for memories that have been
consolidated out of the active pipeline.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

import aiosqlite

from .base import ArchiveStore

logger = logging.getLogger(__name__)


class SQLiteArchiveStore(ArchiveStore):
    """SQLite-backed archive store for cold memory storage."""

    def __init__(self, db_path: str = "/data/membrain/archive.db") -> None:
        self._db_path = db_path
        self._db: aiosqlite.Connection | None = None

    async def initialize(self) -> None:
        """Open the database and create the archive table if needed."""
        self._db = await aiosqlite.connect(self._db_path)
        self._db.row_factory = aiosqlite.Row

        await self._db.execute("""
            CREATE TABLE IF NOT EXISTS archived_memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id TEXT NOT NULL UNIQUE,
                user_id TEXT NOT NULL,
                memory_data TEXT NOT NULL,
                archived_at TEXT NOT NULL,
                restored_at TEXT,
                created_at TEXT
            )
        """)

        await self._db.execute("""
            CREATE INDEX IF NOT EXISTS ix_archived_user
            ON archived_memories(user_id)
        """)

        await self._db.execute("""
            CREATE INDEX IF NOT EXISTS ix_archived_memory_id
            ON archived_memories(memory_id)
        """)

        await self._db.execute("""
            CREATE INDEX IF NOT EXISTS ix_archived_created
            ON archived_memories(created_at)
        """)

        await self._db.commit()
        logger.info("SQLite archive store initialized at %s", self._db_path)

    async def archive_memory(self, user_id: str, memory_data: dict[str, Any]) -> None:
        """Archive a memory to SQLite cold storage."""
        if self._db is None:
            raise RuntimeError("Archive store not initialized — call initialize() first")

        memory_id = memory_data.get("memory_id", "")
        created_at = memory_data.get("created_at", "")
        now = datetime.now(timezone.utc).isoformat()

        await self._db.execute(
            "INSERT OR REPLACE INTO archived_memories "
            "(memory_id, user_id, memory_data, archived_at, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (memory_id, user_id, json.dumps(memory_data, default=str, ensure_ascii=False), now, created_at),
        )
        await self._db.commit()
        logger.debug("Archived memory %s for user %s", memory_id, user_id)

    async def restore_memory(self, user_id: str, memory_id: str) -> dict[str, Any] | None:
        """Restore an archived memory. Returns the memory data or None if not found."""
        if self._db is None:
            raise RuntimeError("Archive store not initialized — call initialize() first")

        cursor = await self._db.execute(
            "SELECT memory_data FROM archived_memories "
            "WHERE memory_id = ? AND user_id = ?",
            (memory_id, user_id),
        )
        row = await cursor.fetchone()
        if row is None:
            return None

        # Update restored_at timestamp
        now = datetime.now(timezone.utc).isoformat()
        await self._db.execute(
            "UPDATE archived_memories SET restored_at = ? WHERE memory_id = ? AND user_id = ?",
            (now, memory_id, user_id),
        )
        await self._db.commit()

        memory_data = json.loads(row["memory_data"])
        logger.debug("Restored archived memory %s for user %s", memory_id, user_id)
        return memory_data

    async def list_archived(
        self,
        user_id: str,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List archived memories for a user."""
        if self._db is None:
            raise RuntimeError("Archive store not initialized — call initialize() first")

        cursor = await self._db.execute(
            "SELECT memory_id, archived_at, created_at, restored_at "
            "FROM archived_memories WHERE user_id = ? "
            "ORDER BY archived_at DESC LIMIT ? OFFSET ?",
            (user_id, limit, offset),
        )
        rows = await cursor.fetchall()
        return [
            {
                "memory_id": row["memory_id"],
                "archived_at": row["archived_at"],
                "created_at": row["created_at"],
                "restored_at": row["restored_at"],
            }
            for row in rows
        ]

    async def delete_archived(self, user_id: str, memory_id: str) -> bool:
        """Permanently delete an archived memory."""
        if self._db is None:
            raise RuntimeError("Archive store not initialized — call initialize() first")

        cursor = await self._db.execute(
            "DELETE FROM archived_memories WHERE memory_id = ? AND user_id = ?",
            (memory_id, user_id),
        )
        await self._db.commit()
        deleted = cursor.rowcount > 0
        if deleted:
            logger.debug("Permanently deleted archived memory %s", memory_id)
        return deleted

    async def get_archive_stats(self, user_id: str) -> dict[str, int]:
        """Get archive statistics for a user."""
        if self._db is None:
            raise RuntimeError("Archive store not initialized — call initialize() first")

        cursor = await self._db.execute(
            "SELECT COUNT(*) as count FROM archived_memories WHERE user_id = ?",
            (user_id,),
        )
        row = await cursor.fetchone()
        return {"archived_count": row["count"] if row else 0}

    async def health_check(self) -> bool:
        """Verify SQLite database connectivity."""
        try:
            if self._db is None:
                return False
            cursor = await self._db.execute("SELECT 1")
            row = await cursor.fetchone()
            return row is not None
        except Exception as e:
            logger.error("Archive store health check failed: %s", e)
            return False

    async def close(self) -> None:
        """Close the SQLite connection."""
        if self._db:
            await self._db.close()
            self._db = None
            logger.info("SQLite archive store connection closed")
