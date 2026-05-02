"""
MemBrain — Storage Abstract Base Classes

Defines the contract that all storage backends must implement.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any
from uuid import UUID


class VectorStore(ABC):
    """Abstract vector store (e.g. Qdrant)"""

    @abstractmethod
    async def initialize(self) -> None:
        """Create collections / indexes if they don't exist."""
        ...

    @abstractmethod
    async def upsert(
        self,
        point_id: str,
        vectors: dict[str, list[float]],
        payload: dict[str, Any],
    ) -> None:
        """Insert or update a vector with metadata payload."""
        ...

    @abstractmethod
    async def search(
        self,
        vector: list[float],
        vector_name: str,
        user_id: str,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[tuple[str, float, dict[str, Any]]]:
        """Search for similar vectors. Returns (point_id, score, payload)."""
        ...

    @abstractmethod
    async def delete(self, point_id: str) -> None:
        """Delete a vector by point ID."""
        ...

    @abstractmethod
    async def delete_by_memory_id(self, memory_id: str) -> None:
        """Delete all vectors associated with a memory ID."""
        ...

    @abstractmethod
    async def health_check(self) -> bool:
        ...


class GraphStore(ABC):
    """Abstract graph store (e.g. Neo4j)"""

    @abstractmethod
    async def initialize(self) -> None:
        """Create constraints / indexes."""
        ...

    @abstractmethod
    async def create_memory_node(self, memory_id: str, properties: dict[str, Any]) -> None:
        """Create a Memory node in the graph."""
        ...

    @abstractmethod
    async def create_association(
        self,
        source_id: str,
        target_id: str,
        assoc_type: str,
        strength: float,
        shared_cues: list[str],
        description: str | None = None,
    ) -> None:
        """Create an ASSOCIATED edge between two memory nodes."""
        ...

    @abstractmethod
    async def get_neighbors(
        self,
        memory_id: str,
        max_depth: int = 1,
        min_strength: float = 0.0,
    ) -> list[dict[str, Any]]:
        """Get neighboring memory nodes."""
        ...

    @abstractmethod
    async def spreading_activation(
        self,
        seed_ids: list[str],
        max_depth: int = 3,
        decay_rate: float = 0.6,
        threshold: float = 0.1,
    ) -> list[tuple[str, float]]:
        """Run spreading activation from seed nodes. Returns (memory_id, activation)."""
        ...

    @abstractmethod
    async def delete_memory(self, memory_id: str) -> int:
        """Delete a memory node and all its edges. Returns number of edges removed."""
        ...

    @abstractmethod
    async def update_node_properties(self, memory_id: str, properties: dict[str, Any]) -> None:
        """Update properties on a memory node."""
        ...

    @abstractmethod
    async def health_check(self) -> bool:
        ...


class MetadataStore(ABC):
    """Abstract metadata store (e.g. PostgreSQL)"""

    @abstractmethod
    async def initialize(self) -> None:
        """Create tables if they don't exist."""
        ...

    @abstractmethod
    async def create_memory(self, data: dict[str, Any]) -> str:
        """Insert a memory record. Returns memory_id."""
        ...

    @abstractmethod
    async def get_memory(self, memory_id: str) -> dict[str, Any] | None:
        """Get a memory by ID."""
        ...

    @abstractmethod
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
        ...

    @abstractmethod
    async def update_memory(self, memory_id: str, updates: dict[str, Any]) -> None:
        """Update a memory record."""
        ...

    @abstractmethod
    async def delete_memory(self, memory_id: str) -> None:
        """Delete a memory record."""
        ...

    @abstractmethod
    async def create_association(self, data: dict[str, Any]) -> str:
        """Insert an association record."""
        ...

    @abstractmethod
    async def get_associations(self, memory_id: str) -> list[dict[str, Any]]:
        """Get all associations for a memory."""
        ...

    @abstractmethod
    async def log_retrieval(
        self, user_id: str, query_id: str, memory_id: str, score: float, path: list[str]
    ) -> None:
        """Log a retrieval event for consolidation analysis."""
        ...

    @abstractmethod
    async def update_association(
        self, association_id: str, updates: dict[str, Any]
    ) -> None:
        """Update an association record."""
        ...

    @abstractmethod
    async def search_by_cues(
        self,
        topics: list[str] | None = None,
        emotion_tags: list[str] | None = None,
        entities: list[str] | None = None,
        user_id: str = "default",
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """Search memories by cue attributes (topics, emotion_tags, entities).

        Used by CueChannel for cue-based retrieval.
        """
        ...

    @abstractmethod
    async def search_by_emotion(
        self,
        valence: float | None = None,
        arousal: float | None = None,
        user_id: str = "default",
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """Search memories by emotion valence/arousal similarity.

        Used by EmotionChannel for emotion-based retrieval.
        """
        ...

    @abstractmethod
    async def get_co_retrieval_counts(
        self,
        user_id: str = "default",
        min_count: int = 3,
    ) -> list[tuple[str, str, int]]:
        """Get memory pairs co-retrieved together, with their co-retrieval count.

        Returns list of (memory_id_a, memory_id_b, co_count) for pairs
        that appeared in the same query at least min_count times.
        """
        ...

    @abstractmethod
    async def health_check(self) -> bool:
        ...


class KeyValueCache(ABC):
    """Abstract key-value cache (e.g. Redis)"""

    @abstractmethod
    async def initialize(self) -> None:
        ...

    @abstractmethod
    async def get(self, key: str) -> str | None:
        ...

    @abstractmethod
    async def set(self, key: str, value: str, ttl: int | None = None) -> None:
        ...

    @abstractmethod
    async def delete(self, key: str) -> None:
        ...

    @abstractmethod
    async def health_check(self) -> bool:
        ...


class ArchiveStore(ABC):
    """Abstract archive store (e.g. SQLite for cold storage)"""

    @abstractmethod
    async def archive_memory(self, user_id: str, memory_data: dict[str, Any]) -> None:
        ...

    @abstractmethod
    async def restore_memory(self, user_id: str, memory_id: str) -> dict[str, Any] | None:
        ...

    @abstractmethod
    async def health_check(self) -> bool:
        ...
