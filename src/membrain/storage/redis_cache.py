"""
MemBrain — Redis Cache Implementation

Async key-value cache using redis.asyncio (aioredis successor).
"""

from __future__ import annotations

import json
import logging
from typing import Any

import redis.asyncio as aioredis

from ..config import RedisConfig
from .base import KeyValueCache

logger = logging.getLogger(__name__)


class RedisCache(KeyValueCache):
    """Redis-backed async key-value cache."""

    def __init__(self, config: RedisConfig) -> None:
        self._config = config
        self._client: aioredis.Redis | None = None

    async def initialize(self) -> None:
        """Create the async Redis client and verify connectivity."""
        self._client = aioredis.from_url(
            self._config.url,
            encoding="utf-8",
            decode_responses=True,
            socket_connect_timeout=5,
            socket_timeout=5,
            retry_on_timeout=True,
        )
        # Verify connection
        await self._client.ping()
        logger.info("Redis cache initialized — connected to %s:%s", self._config.host, self._config.port)

    async def get(self, key: str) -> str | None:
        """Get a value by key. Returns None if not found."""
        if self._client is None:
            raise RuntimeError("Cache not initialized — call initialize() first")
        result = await self._client.get(key)
        if result is not None:
            logger.debug("Cache HIT for key=%s", key)
        else:
            logger.debug("Cache MISS for key=%s", key)
        return result

    async def set(self, key: str, value: str, ttl: int | None = None) -> None:
        """Set a key-value pair with optional TTL in seconds."""
        if self._client is None:
            raise RuntimeError("Cache not initialized — call initialize() first")
        if ttl is not None:
            await self._client.setex(key, ttl, value)
        else:
            await self._client.set(key, value)
        logger.debug("Cache SET key=%s ttl=%s", key, ttl)

    async def delete(self, key: str) -> None:
        """Delete a key."""
        if self._client is None:
            raise RuntimeError("Cache not initialized — call initialize() first")
        await self._client.delete(key)
        logger.debug("Cache DELETE key=%s", key)

    async def get_json(self, key: str) -> dict[str, Any] | None:
        """Get and deserialize a JSON value."""
        raw = await self.get(key)
        if raw is None:
            return None
        try:
            return json.loads(raw)
        except (json.JSONDecodeError, TypeError) as e:
            logger.warning("Failed to decode JSON for key=%s: %s", key, e)
            return None

    async def set_json(self, key: str, value: dict[str, Any], ttl: int | None = None) -> None:
        """Serialize and store a JSON value."""
        await self.set(key, json.dumps(value, default=str), ttl=ttl)

    async def delete_pattern(self, pattern: str) -> int:
        """Delete all keys matching a glob pattern. Returns count deleted."""
        if self._client is None:
            raise RuntimeError("Cache not initialized — call initialize() first")
        count = 0
        async for key in self._client.scan_iter(match=pattern, count=100):
            await self._client.delete(key)
            count += 1
        logger.debug("Cache DELETE pattern=%s — removed %d keys", pattern, count)
        return count

    async def health_check(self) -> bool:
        """Verify Redis connectivity."""
        try:
            if self._client is None:
                return False
            pong = await self._client.ping()
            return bool(pong)
        except Exception as e:
            logger.error("Redis health check failed: %s", e)
            return False

    async def close(self) -> None:
        """Close the Redis connection pool."""
        if self._client:
            await self._client.close()
            logger.info("Redis connection closed")
