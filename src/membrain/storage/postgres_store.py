"""
MemBrain — PostgreSQL Metadata Store

SQLAlchemy async implementation of the MetadataStore ABC.
Uses asyncpg as the async PostgreSQL driver.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    String,
    Text,
    and_,
    create_engine,
    func,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID as PG_UUID
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from ..config import PostgreSQLConfig
from .base import MetadataStore

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# SQLAlchemy ORM Models
# ──────────────────────────────────────────────

class Base(DeclarativeBase):
    pass


class MemoryRow(Base):
    """SQLAlchemy model for the memories table."""
    __tablename__ = "memories"

    memory_id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    user_id = Column(String(255), nullable=False, index=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))
    source_type = Column(String(50), nullable=False, default="conversation")
    modality_type = Column(String(50), nullable=False, default="text")

    # Content
    content_text = Column(Text, nullable=True)
    content_media = Column(JSONB, nullable=True, default=list)
    summary = Column(Text, nullable=False, default="")

    # Embeddings (store Qdrant point reference)
    qdrant_point_id = Column(String(255), nullable=True)

    # Cues
    topics = Column(JSONB, nullable=True, default=list)
    entities = Column(JSONB, nullable=True, default=list)
    scene = Column(String(500), nullable=True)
    sensory_cues = Column(JSONB, nullable=True, default=dict)
    emotion_tags = Column(JSONB, nullable=True, default=list)
    cause = Column(Text, nullable=True)
    consequence = Column(Text, nullable=True)
    temporal_marker = Column(String(255), nullable=True)

    # Emotion
    emotion_primary = Column(String(100), nullable=False, default="neutral")
    emotion_secondary = Column(String(100), nullable=True)
    emotion_valence = Column(Float, nullable=False, default=0.0)
    emotion_arousal = Column(Float, nullable=False, default=0.0)
    emotion_intensity = Column(Float, nullable=False, default=0.0)
    emotion_vector = Column(JSONB, nullable=True, default=list)

    # Importance and lifecycle
    salience = Column(Float, nullable=False, default=0.5)
    memory_level = Column(String(50), nullable=False, default="medium_term")
    consolidation_level = Column(Float, nullable=False, default=0.0)

    # Access tracking
    access_count = Column(Integer, nullable=False, default=0)
    last_accessed_at = Column(DateTime(timezone=True), nullable=True)

    # Decay
    decay_factor = Column(Float, nullable=False, default=1.0)

    # Context
    conversation_id = Column(String(255), nullable=True)
    turn_index = Column(Integer, nullable=True)

    # Encryption
    is_encrypted = Column(Boolean, nullable=False, default=False)
    encryption_key_id = Column(String(255), nullable=True)

    __table_args__ = (
        Index("ix_memories_user_created", "user_id", "created_at"),
        Index("ix_memories_user_level", "user_id", "memory_level"),
        Index("ix_memories_salience", "salience"),
    )


class AssociationRow(Base):
    """SQLAlchemy model for the associations table."""
    __tablename__ = "associations"

    association_id = Column(PG_UUID(as_uuid=True), primary_key=True, default=uuid4)
    source_memory_id = Column(PG_UUID(as_uuid=True), nullable=False, index=True)
    target_memory_id = Column(PG_UUID(as_uuid=True), nullable=False, index=True)
    association_type = Column(String(50), nullable=False)
    strength = Column(Float, nullable=False, default=0.5)
    shared_cues = Column(JSONB, nullable=True, default=list)
    description = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))
    last_reinforced_at = Column(DateTime(timezone=True), nullable=True)
    reinforcement_count = Column(Integer, nullable=False, default=0)

    __table_args__ = (
        Index("ix_associations_source_target", "source_memory_id", "target_memory_id"),
    )


class RetrievalLogRow(Base):
    """SQLAlchemy model for the retrieval_logs table."""
    __tablename__ = "retrieval_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(255), nullable=False, index=True)
    query_id = Column(String(255), nullable=False)
    memory_id = Column(PG_UUID(as_uuid=True), nullable=False)
    score = Column(Float, nullable=False)
    retrieval_path = Column(JSONB, nullable=True, default=list)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))

    __table_args__ = (
        Index("ix_retrieval_logs_user_query", "user_id", "query_id"),
        Index("ix_retrieval_logs_memory", "memory_id"),
    )


class AuditLogRow(Base):
    """SQLAlchemy model for the audit_logs table."""
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    user_id = Column(String(255), nullable=False, index=True)
    action = Column(String(100), nullable=False)
    resource_type = Column(String(100), nullable=False)
    resource_id = Column(String(255), nullable=True)
    details = Column(JSONB, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))


# ──────────────────────────────────────────────
# Implementation
# ──────────────────────────────────────────────

class PostgresMetadataStore(MetadataStore):
    """PostgreSQL-backed metadata store using SQLAlchemy async."""

    def __init__(self, config: PostgreSQLConfig) -> None:
        self._config = config
        self._engine = None
        self._session_factory = None

    async def initialize(self) -> None:
        """Create the async engine, session factory, and all tables."""
        self._engine = create_async_engine(
            self._config.url,
            echo=False,
            pool_size=10,
            max_overflow=20,
            pool_pre_ping=True,
        )
        self._session_factory = sessionmaker(
            self._engine,
            class_=AsyncSession,
            expire_on_commit=False,
        )
        # Create tables if they don't exist
        async with self._engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        logger.info("PostgreSQL metadata store initialized — tables created/verified")

    async def _get_session(self) -> AsyncSession:
        """Get a new async session."""
        if self._session_factory is None:
            raise RuntimeError("Store not initialized — call initialize() first")
        return self._session_factory()

    # ── Memory CRUD ────────────────────────────

    async def create_memory(self, data: dict[str, Any]) -> str:
        """Insert a memory record. Returns memory_id as string."""
        async with await self._get_session() as session:
            row = MemoryRow(
                memory_id=data.get("memory_id", uuid4()),
                user_id=data.get("user_id", "default"),
                created_at=data.get("created_at", datetime.now(timezone.utc)),
                updated_at=data.get("updated_at", datetime.now(timezone.utc)),
                source_type=data.get("source_type", "conversation"),
                modality_type=data.get("modality_type", "text"),
                content_text=data.get("content_text"),
                content_media=data.get("content_media", []),
                summary=data.get("summary", ""),
                qdrant_point_id=data.get("qdrant_point_id"),
                topics=data.get("topics", []),
                entities=data.get("entities", []),
                scene=data.get("scene"),
                sensory_cues=data.get("sensory_cues", {}),
                emotion_tags=data.get("emotion_tags", []),
                cause=data.get("cause"),
                consequence=data.get("consequence"),
                temporal_marker=data.get("temporal_marker"),
                emotion_primary=data.get("emotion_primary", "neutral"),
                emotion_secondary=data.get("emotion_secondary"),
                emotion_valence=data.get("emotion_valence", 0.0),
                emotion_arousal=data.get("emotion_arousal", 0.0),
                emotion_intensity=data.get("emotion_intensity", 0.0),
                emotion_vector=data.get("emotion_vector", []),
                salience=data.get("salience", 0.5),
                memory_level=data.get("memory_level", "medium_term"),
                consolidation_level=data.get("consolidation_level", 0.0),
                access_count=data.get("access_count", 0),
                last_accessed_at=data.get("last_accessed_at"),
                decay_factor=data.get("decay_factor", 1.0),
                conversation_id=data.get("conversation_id"),
                turn_index=data.get("turn_index"),
                is_encrypted=data.get("is_encrypted", False),
                encryption_key_id=data.get("encryption_key_id"),
            )
            session.add(row)
            await session.commit()
            memory_id = str(row.memory_id)
            logger.debug("Created memory %s for user %s", memory_id, data.get("user_id"))
            return memory_id

    async def get_memory(self, memory_id: str) -> dict[str, Any] | None:
        """Get a memory by ID."""
        async with await self._get_session() as session:
            result = await session.get(MemoryRow, UUID(memory_id))
            if result is None:
                return None
            return self._row_to_dict(result)

    async def list_memories(
        self,
        user_id: str,
        page: int = 1,
        page_size: int = 20,
        sort_by: str = "created_at",
        order: str = "desc",
        filters: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """List memories with pagination. Returns (records, total_count)."""
        async with await self._get_session() as session:
            # Build base query
            query = session.query(MemoryRow).filter(MemoryRow.user_id == user_id)

            # Apply filters
            if filters:
                if "memory_level" in filters:
                    query = query.filter(MemoryRow.memory_level == filters["memory_level"])
                if "source_type" in filters:
                    query = query.filter(MemoryRow.source_type == filters["source_type"])
                if "modality_type" in filters:
                    query = query.filter(MemoryRow.modality_type == filters["modality_type"])
                if "min_salience" in filters:
                    query = query.filter(MemoryRow.salience >= filters["min_salience"])
                if "min_valence" in filters:
                    query = query.filter(MemoryRow.emotion_valence >= filters["min_valence"])
                if "max_valence" in filters:
                    query = query.filter(MemoryRow.emotion_valence <= filters["max_valence"])
                if "conversation_id" in filters:
                    query = query.filter(MemoryRow.conversation_id == filters["conversation_id"])
                if "created_after" in filters:
                    query = query.filter(MemoryRow.created_at >= filters["created_after"])
                if "created_before" in filters:
                    query = query.filter(MemoryRow.created_at <= filters["created_before"])

            # Count total
            count_query = session.query(func.count()).select_from(
                query.subquery()
            )
            total_result = await session.execute(count_query)
            total_count = total_result.scalar() or 0

            # Sort
            sort_column = getattr(MemoryRow, sort_by, MemoryRow.created_at)
            if order.lower() == "desc":
                query = query.order_by(sort_column.desc())
            else:
                query = query.order_by(sort_column.asc())

            # Paginate
            offset = (page - 1) * page_size
            query = query.offset(offset).limit(page_size)

            result = await session.execute(query)
            rows = result.scalars().all()
            records = [self._row_to_dict(row) for row in rows]

            return records, total_count

    async def update_memory(self, memory_id: str, updates: dict[str, Any]) -> None:
        """Update a memory record."""
        async with await self._get_session() as session:
            row = await session.get(MemoryRow, UUID(memory_id))
            if row is None:
                raise ValueError(f"Memory {memory_id} not found")

            # Always bump updated_at
            updates = {**updates, "updated_at": datetime.now(timezone.utc)}

            for key, value in updates.items():
                if hasattr(row, key):
                    setattr(row, key, value)

            await session.commit()
            logger.debug("Updated memory %s — fields: %s", memory_id, list(updates.keys()))

    async def delete_memory(self, memory_id: str) -> None:
        """Delete a memory record."""
        async with await self._get_session() as session:
            row = await session.get(MemoryRow, UUID(memory_id))
            if row is None:
                logger.warning("Attempted to delete non-existent memory %s", memory_id)
                return
            await session.delete(row)
            await session.commit()
            logger.debug("Deleted memory %s", memory_id)

    # ── Association CRUD ───────────────────────

    async def create_association(self, data: dict[str, Any]) -> str:
        """Insert an association record. Returns association_id."""
        async with await self._get_session() as session:
            row = AssociationRow(
                association_id=data.get("association_id", uuid4()),
                source_memory_id=UUID(data["source_memory_id"]) if isinstance(data["source_memory_id"], str) else data["source_memory_id"],
                target_memory_id=UUID(data["target_memory_id"]) if isinstance(data["target_memory_id"], str) else data["target_memory_id"],
                association_type=data.get("association_type", "thematic"),
                strength=data.get("strength", 0.5),
                shared_cues=data.get("shared_cues", []),
                description=data.get("description"),
                created_at=data.get("created_at", datetime.now(timezone.utc)),
                last_reinforced_at=data.get("last_reinforced_at"),
                reinforcement_count=data.get("reinforcement_count", 0),
            )
            session.add(row)
            await session.commit()
            assoc_id = str(row.association_id)
            logger.debug("Created association %s", assoc_id)
            return assoc_id

    async def get_associations(self, memory_id: str) -> list[dict[str, Any]]:
        """Get all associations where memory_id is source or target."""
        async with await self._get_session() as session:
            mem_uuid = UUID(memory_id)
            query = session.query(AssociationRow).filter(
                (AssociationRow.source_memory_id == mem_uuid)
                | (AssociationRow.target_memory_id == mem_uuid)
            )
            result = await session.execute(query)
            rows = result.scalars().all()
            return [
                {
                    "association_id": str(row.association_id),
                    "source_memory_id": str(row.source_memory_id),
                    "target_memory_id": str(row.target_memory_id),
                    "association_type": row.association_type,
                    "strength": row.strength,
                    "shared_cues": row.shared_cues or [],
                    "description": row.description,
                    "created_at": row.created_at.isoformat() if row.created_at else None,
                    "last_reinforced_at": row.last_reinforced_at.isoformat() if row.last_reinforced_at else None,
                    "reinforcement_count": row.reinforcement_count,
                }
                for row in rows
            ]

    # ── Retrieval Logging ──────────────────────

    async def log_retrieval(
        self, user_id: str, query_id: str, memory_id: str, score: float, path: list[str]
    ) -> None:
        """Log a retrieval event for consolidation analysis."""
        async with await self._get_session() as session:
            row = RetrievalLogRow(
                user_id=user_id,
                query_id=query_id,
                memory_id=UUID(memory_id),
                score=score,
                retrieval_path=path,
                created_at=datetime.now(timezone.utc),
            )
            session.add(row)

            # Also increment access_count on the memory
            mem_row = await session.get(MemoryRow, UUID(memory_id))
            if mem_row:
                mem_row.access_count = (mem_row.access_count or 0) + 1
                mem_row.last_accessed_at = datetime.now(timezone.utc)

            await session.commit()
            logger.debug("Logged retrieval: user=%s query=%s memory=%s score=%.3f", user_id, query_id, memory_id, score)

    # ── Health Check ───────────────────────────

    async def health_check(self) -> bool:
        """Verify PostgreSQL connectivity."""
        try:
            async with await self._get_session() as session:
                await session.execute(text("SELECT 1"))
            return True
        except Exception as e:
            logger.error("PostgreSQL health check failed: %s", e)
            return False

    # ── Association Update ─────────────────────

    async def update_association(
        self, association_id: str, updates: dict[str, Any]
    ) -> None:
        """Update an association record."""
        async with await self._get_session() as session:
            row = await session.get(AssociationRow, UUID(association_id))
            if row is None:
                raise ValueError(f"Association {association_id} not found")

            for key, value in updates.items():
                if hasattr(row, key):
                    setattr(row, key, value)

            await session.commit()
            logger.debug("Updated association %s — fields: %s", association_id, list(updates.keys()))

    # ── Cue-based Search ───────────────────────

    async def search_by_cues(
        self,
        topics: list[str] | None = None,
        emotion_tags: list[str] | None = None,
        entities: list[str] | None = None,
        user_id: str = "default",
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """Search memories by cue attributes using JSONB array overlap.

        Used by CueChannel for cue-based retrieval.
        """
        async with await self._get_session() as session:
            query = session.query(MemoryRow).filter(
                MemoryRow.user_id == user_id
            )

            if topics:
                query = query.filter(MemoryRow.topics.overlap(topics))
            if emotion_tags:
                query = query.filter(MemoryRow.emotion_tags.overlap(emotion_tags))
            if entities:
                query = query.filter(MemoryRow.entities.overlap(entities))

            query = query.order_by(MemoryRow.salience.desc()).limit(top_k)

            result = await session.execute(query)
            rows = result.scalars().all()
            return [self._row_to_dict(row) for row in rows]

    # ── Emotion-based Search ───────────────────

    async def search_by_emotion(
        self,
        valence: float | None = None,
        arousal: float | None = None,
        user_id: str = "default",
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """Search memories by emotion valence/arousal similarity.

        Returns memories ordered by emotional distance (closest first).
        Used by EmotionChannel for emotion-based retrieval.
        """
        async with await self._get_session() as session:
            # Compute Euclidean distance in valence-arousal space
            query = session.query(MemoryRow).filter(
                MemoryRow.user_id == user_id
            )

            if valence is not None and arousal is not None:
                # Order by distance in emotion space
                distance_expr = (
                    func.pow(MemoryRow.emotion_valence - valence, 2)
                    + func.pow(MemoryRow.emotion_arousal - arousal, 2)
                )
                query = query.order_by(distance_expr).limit(top_k)
            elif valence is not None:
                query = query.order_by(
                    func.abs(MemoryRow.emotion_valence - valence)
                ).limit(top_k)
            elif arousal is not None:
                query = query.order_by(
                    func.abs(MemoryRow.emotion_arousal - arousal)
                ).limit(top_k)
            else:
                query = query.order_by(MemoryRow.salience.desc()).limit(top_k)

            result = await session.execute(query)
            rows = result.scalars().all()
            return [self._row_to_dict(row) for row in rows]

    # ── Co-retrieval Counts ────────────────────

    async def get_co_retrieval_counts(
        self,
        user_id: str = "default",
        min_count: int = 3,
    ) -> list[tuple[str, str, int]]:
        """Get memory pairs co-retrieved together, with co-retrieval count.

        Finds pairs of memories that appeared in the same retrieval query
        at least min_count times.
        """
        async with await self._get_session() as session:
            # Self-join retrieval_logs on query_id to find co-retrieved pairs
            r1 = RetrievalLogRow.__table__.alias("r1")
            r2 = RetrievalLogRow.__table__.alias("r2")

            stmt = (
                select(
                    r1.c.memory_id,
                    r2.c.memory_id,
                    func.count().label("co_count"),
                )
                .join(
                    r2,
                    (r1.c.query_id == r2.c.query_id)
                    & (r1.c.user_id == r2.c.user_id)
                    & (r1.c.memory_id < r2.c.memory_id),  # avoid duplicates
                )
                .where(r1.c.user_id == user_id)
                .group_by(r1.c.memory_id, r2.c.memory_id)
                .having(func.count() >= min_count)
                .order_by(func.count().desc())
            )

            result = await session.execute(stmt)
            rows = result.all()

            return [
                (str(row[0]), str(row[1]), row[2])
                for row in rows
            ]

    # ── Helpers ────────────────────────────────

    @staticmethod
    def _row_to_dict(row: MemoryRow) -> dict[str, Any]:
        """Convert an ORM row to a dict matching the MemoryRecord shape."""
        return {
            "memory_id": str(row.memory_id),
            "user_id": row.user_id,
            "created_at": row.created_at.isoformat() if row.created_at else None,
            "updated_at": row.updated_at.isoformat() if row.updated_at else None,
            "source_type": row.source_type,
            "modality_type": row.modality_type,
            "content_text": row.content_text,
            "content_media": row.content_media or [],
            "summary": row.summary,
            "qdrant_point_id": row.qdrant_point_id,
            "topics": row.topics or [],
            "entities": row.entities or [],
            "scene": row.scene,
            "sensory_cues": row.sensory_cues or {},
            "emotion_tags": row.emotion_tags or [],
            "cause": row.cause,
            "consequence": row.consequence,
            "temporal_marker": row.temporal_marker,
            "emotion_primary": row.emotion_primary,
            "emotion_secondary": row.emotion_secondary,
            "emotion_valence": row.emotion_valence,
            "emotion_arousal": row.emotion_arousal,
            "emotion_intensity": row.emotion_intensity,
            "emotion_vector": row.emotion_vector or [],
            "salience": row.salience,
            "memory_level": row.memory_level,
            "consolidation_level": row.consolidation_level,
            "access_count": row.access_count,
            "last_accessed_at": row.last_accessed_at.isoformat() if row.last_accessed_at else None,
            "decay_factor": row.decay_factor,
            "conversation_id": row.conversation_id,
            "turn_index": row.turn_index,
            "is_encrypted": row.is_encrypted,
            "encryption_key_id": row.encryption_key_id,
        }

    async def close(self) -> None:
        """Dispose of the engine connection pool."""
        if self._engine:
            await self._engine.dispose()
            logger.info("PostgreSQL connection pool disposed")
