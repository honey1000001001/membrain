"""MemBrain SDK client — async and sync wrappers."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import structlog

from .exceptions import MemBrainAPIError, MemBrainConnectionError

logger = structlog.get_logger(__name__)

_DEFAULT_BASE = "http://localhost:8000/api/v1"


class MemBrainClient:
    """Async MemBrain API client.

    Uses ``httpx.AsyncClient`` internally for non-blocking HTTP calls.

    Parameters
    ----------
    base_url : str
        Base URL of the MemBrain API (default ``http://localhost:8000``).
        ``/api/v1`` is appended automatically if not already present.
    api_key : str | None
        Optional API key sent as ``Authorization: Bearer <key>`` header.
    timeout : float
        Default request timeout in seconds.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        api_key: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        # Normalise base URL
        base = base_url.rstrip("/")
        if not base.endswith("/api/v1"):
            base = f"{base}/api/v1"
        self._base_url = base

        headers: dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            headers=headers,
            timeout=httpx.Timeout(timeout),
        )
        self._closed = False
        logger.info("membrain_client_init", base_url=self._base_url)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _request(
        self,
        method: str,
        path: str,
        *,
        json: dict | None = None,
        data: dict | None = None,
        files: dict | None = None,
        params: dict | None = None,
    ) -> dict:
        """Execute an HTTP request and return parsed JSON or raise."""
        try:
            resp = await self._client.request(
                method,
                path,
                json=json,
                data=data,
                files=files,
                params=params,
            )
        except httpx.ConnectError as exc:
            raise MemBrainConnectionError(
                f"Cannot connect to {self._base_url}", original_exception=exc
            ) from exc
        except httpx.TimeoutException as exc:
            raise MemBrainConnectionError(
                f"Request timed out: {exc}", original_exception=exc
            ) from exc

        if resp.status_code >= 400:
            try:
                detail = resp.json()
            except Exception:
                detail = {"raw": resp.text}
            message = detail.get("detail", detail.get("message", resp.text))
            raise MemBrainAPIError(
                status_code=resp.status_code, message=str(message), details=detail
            )

        return resp.json()

    # ------------------------------------------------------------------
    # Public API methods
    # ------------------------------------------------------------------

    async def health(self) -> dict:
        """GET /health"""
        return await self._request("GET", "/health")

    async def remember(
        self,
        text: str,
        source_type: str = "conversation",
        user_id: str = "default",
        conversation_id: str | None = None,
        images: list | None = None,
        audio: Any | None = None,
    ) -> dict:
        """POST /memories — multipart form upload."""
        form_data: dict[str, Any] = {
            "text": text,
            "source_type": source_type,
            "user_id": user_id,
        }
        if conversation_id is not None:
            form_data["conversation_id"] = conversation_id

        files: dict[str, Any] = {}
        if images:
            for i, img in enumerate(images):
                if isinstance(img, (bytes, bytearray)):
                    files[f"images"] = ("image.png", img, "image/png")
                elif isinstance(img, tuple):
                    files[f"images"] = img
                else:
                    # assume file path
                    files[f"images"] = open(img, "rb")
        if audio is not None:
            if isinstance(audio, (bytes, bytearray)):
                files["audio"] = ("audio.wav", audio, "audio/wav")
            elif isinstance(audio, tuple):
                files["audio"] = audio
            else:
                files["audio"] = open(audio, "rb")

        return await self._request("POST", "/memories", data=form_data, files=files or None)

    async def get_memory(self, memory_id: str) -> dict:
        """GET /memories/{memory_id}"""
        return await self._request("GET", f"/memories/{memory_id}")

    async def list_memories(
        self,
        user_id: str = "default",
        page: int = 1,
        page_size: int = 20,
        sort_by: str = "created_at",
        order: str = "desc",
    ) -> dict:
        """GET /memories with pagination."""
        params = {
            "user_id": user_id,
            "page": page,
            "page_size": page_size,
            "sort_by": sort_by,
            "order": order,
        }
        return await self._request("GET", "/memories", params=params)

    async def update_memory(self, memory_id: str, **fields: Any) -> dict:
        """PATCH /memories/{memory_id}"""
        return await self._request("PATCH", f"/memories/{memory_id}", json=fields)

    async def forget(self, memory_id: str) -> dict:
        """DELETE /memories/{memory_id}/forget"""
        return await self._request("DELETE", f"/memories/{memory_id}/forget")

    async def forget_by_criteria(
        self,
        user_id: str = "default",
        before_date: str | None = None,
        topics: str | None = None,
        max_salience: float | None = None,
    ) -> dict:
        """DELETE /memories/forget-by-criteria"""
        params: dict[str, Any] = {"user_id": user_id}
        if before_date is not None:
            params["before_date"] = before_date
        if topics is not None:
            params["topics"] = topics
        if max_salience is not None:
            params["max_salience"] = max_salience
        return await self._request("DELETE", "/memories/forget-by-criteria", params=params)

    async def export(self, user_id: str) -> dict:
        """GET /memories/export/{user_id}"""
        return await self._request("GET", f"/memories/export/{user_id}")

    async def recall(
        self,
        text: str,
        top_k: int = 5,
        user_id: str = "default",
        weights: dict | None = None,
    ) -> dict:
        """POST /memories/retrieve"""
        payload: dict[str, Any] = {
            "text": text,
            "top_k": top_k,
            "user_id": user_id,
        }
        if weights is not None:
            payload["weights"] = weights
        return await self._request("POST", "/memories/retrieve", json=payload)

    async def associate(
        self,
        source_memory_id: str,
        target_memory_id: str,
        association_type: str = "thematic",
        strength: float = 0.5,
    ) -> dict:
        """POST /memories/associate"""
        payload = {
            "source_memory_id": source_memory_id,
            "target_memory_id": target_memory_id,
            "association_type": association_type,
            "strength": strength,
        }
        return await self._request("POST", "/memories/associate", json=payload)

    async def list_associations(
        self,
        memory_id: str | None = None,
        association_type: str | None = None,
        min_strength: float | None = None,
    ) -> dict:
        """GET /associations"""
        params: dict[str, Any] = {}
        if memory_id is not None:
            params["memory_id"] = memory_id
        if association_type is not None:
            params["association_type"] = association_type
        if min_strength is not None:
            params["min_strength"] = min_strength
        return await self._request("GET", "/associations", params=params)

    async def stats(self) -> dict:
        """GET /stats"""
        return await self._request("GET", "/stats")

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        if not self._closed:
            await self._client.aclose()
            self._closed = True
            logger.info("membrain_client_closed")

    # Context manager support
    async def __aenter__(self) -> MemBrainClient:
        return self

    async def __aexit__(self, *args: Any) -> None:
        await self.close()


# ======================================================================
# Synchronous wrapper
# ======================================================================

class MemBrainClientSync:
    """Synchronous wrapper around :class:`MemBrainClient`.

    Each public method delegates to the async counterpart via
    ``asyncio.run()``, so it can be used from regular (non-async) code.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        api_key: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self._async_client = MemBrainClient(
            base_url=base_url, api_key=api_key, timeout=timeout
        )

    def _run(self, coro):  # type: ignore[no-untyped-def]
        """Run a coroutine synchronously."""
        return asyncio.run(coro)

    def health(self) -> dict:
        return self._run(self._async_client.health())

    def remember(
        self,
        text: str,
        source_type: str = "conversation",
        user_id: str = "default",
        conversation_id: str | None = None,
        images: list | None = None,
        audio: Any | None = None,
    ) -> dict:
        return self._run(
            self._async_client.remember(
                text=text,
                source_type=source_type,
                user_id=user_id,
                conversation_id=conversation_id,
                images=images,
                audio=audio,
            )
        )

    def get_memory(self, memory_id: str) -> dict:
        return self._run(self._async_client.get_memory(memory_id))

    def list_memories(
        self,
        user_id: str = "default",
        page: int = 1,
        page_size: int = 20,
        sort_by: str = "created_at",
        order: str = "desc",
    ) -> dict:
        return self._run(
            self._async_client.list_memories(
                user_id=user_id,
                page=page,
                page_size=page_size,
                sort_by=sort_by,
                order=order,
            )
        )

    def update_memory(self, memory_id: str, **fields: Any) -> dict:
        return self._run(self._async_client.update_memory(memory_id, **fields))

    def forget(self, memory_id: str) -> dict:
        return self._run(self._async_client.forget(memory_id))

    def forget_by_criteria(
        self,
        user_id: str = "default",
        before_date: str | None = None,
        topics: str | None = None,
        max_salience: float | None = None,
    ) -> dict:
        return self._run(
            self._async_client.forget_by_criteria(
                user_id=user_id,
                before_date=before_date,
                topics=topics,
                max_salience=max_salience,
            )
        )

    def export(self, user_id: str) -> dict:
        return self._run(self._async_client.export(user_id))

    def recall(
        self,
        text: str,
        top_k: int = 5,
        user_id: str = "default",
        weights: dict | None = None,
    ) -> dict:
        return self._run(
            self._async_client.recall(text=text, top_k=top_k, user_id=user_id, weights=weights)
        )

    def associate(
        self,
        source_memory_id: str,
        target_memory_id: str,
        association_type: str = "thematic",
        strength: float = 0.5,
    ) -> dict:
        return self._run(
            self._async_client.associate(
                source_memory_id=source_memory_id,
                target_memory_id=target_memory_id,
                association_type=association_type,
                strength=strength,
            )
        )

    def list_associations(
        self,
        memory_id: str | None = None,
        association_type: str | None = None,
        min_strength: float | None = None,
    ) -> dict:
        return self._run(
            self._async_client.list_associations(
                memory_id=memory_id,
                association_type=association_type,
                min_strength=min_strength,
            )
        )

    def stats(self) -> dict:
        return self._run(self._async_client.stats())

    def close(self) -> None:
        self._run(self._async_client.close())
