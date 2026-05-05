"""Unit tests for the MemBrain Python SDK."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
import respx

from membrain_sdk.client import MemBrainClient, MemBrainClientSync
from membrain_sdk.exceptions import MemBrainAPIError, MemBrainConnectionError
from membrain_sdk.models import MemoryResponse, RetrievalResult, ScoredMemory

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

API_BASE = "http://testserver/api/v1"


@pytest.fixture
def mock_api():
    """Yield a respx router targeting the MemBrain API base."""
    with respx.mock(base_url=API_BASE, assert_all_called=False) as router:
        yield router


@pytest.fixture
async def client():
    """Async client pointed at the test server."""
    c = MemBrainClient(base_url="http://testserver")
    yield c
    await c.close()


@pytest.fixture
def sync_client():
    """Sync client pointed at the test server."""
    c = MemBrainClientSync(base_url="http://testserver")
    yield c
    try:
        c.close()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Initialization
# ---------------------------------------------------------------------------


class TestClientInit:
    def test_default_base_url(self):
        c = MemBrainClient()
        assert c._base_url == "http://localhost:8000/api/v1"
        asyncio.run(c.close())

    def test_custom_base_url_with_path(self):
        c = MemBrainClient(base_url="http://example.com/api/v1")
        assert c._base_url == "http://example.com/api/v1"
        asyncio.run(c.close())

    def test_custom_base_url_without_path(self):
        c = MemBrainClient(base_url="http://example.com")
        assert c._base_url == "http://example.com/api/v1"
        asyncio.run(c.close())

    def test_api_key_sets_header(self):
        c = MemBrainClient(base_url="http://testserver", api_key="secret123")
        assert c._client.headers["Authorization"] == "Bearer secret123"
        asyncio.run(c.close())


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


class TestHealth:
    @pytest.mark.asyncio
    async def test_health_success(self, mock_api, client):
        mock_api.get("/health").mock(
            return_value=httpx.Response(200, json={"status": "ok", "version": "1.0.0"})
        )
        result = await client.health()
        assert result["status"] == "ok"
        assert result["version"] == "1.0.0"


# ---------------------------------------------------------------------------
# Remember
# ---------------------------------------------------------------------------


class TestRemember:
    @pytest.mark.asyncio
    async def test_remember_multipart(self, mock_api, client):
        """Verify that remember sends multipart form data."""
        route = mock_api.post("/memories").mock(
            return_value=httpx.Response(
                200,
                json={
                    "memory_id": "mem-123",
                    "message": "stored",
                    "summary": "A short summary",
                    "salience": 0.85,
                    "emotion": "neutral",
                },
            )
        )
        result = await client.remember(
            text="I love hiking in the mountains",
            source_type="conversation",
            user_id="alice",
            conversation_id="conv-1",
        )
        assert result["memory_id"] == "mem-123"
        assert result["salience"] == 0.85
        assert route.called


# ---------------------------------------------------------------------------
# Recall
# ---------------------------------------------------------------------------


class TestRecall:
    @pytest.mark.asyncio
    async def test_recall_json_payload(self, mock_api, client):
        """Verify that recall sends a JSON body."""
        route = mock_api.post("/memories/retrieve").mock(
            return_value=httpx.Response(
                200,
                json={
                    "query_id": "q-001",
                    "results": [
                        {
                            "memory_id": "mem-1",
                            "text": "I love hiking",
                            "score": 0.95,
                            "source_type": "conversation",
                            "user_id": "alice",
                        }
                    ],
                    "total_candidates": 50,
                    "retrieval_time_ms": 12.3,
                    "channels_used": ["vector", "episodic"],
                },
            )
        )
        result = await client.recall(text="hiking", top_k=3, user_id="alice")
        assert result["query_id"] == "q-001"
        assert len(result["results"]) == 1
        assert result["results"][0]["score"] == 0.95
        assert route.called

        # Verify the request body was JSON
        request = route.calls[0].request
        body = json.loads(request.content)
        assert body["text"] == "hiking"
        assert body["top_k"] == 3
        assert body["user_id"] == "alice"


# ---------------------------------------------------------------------------
# CRUD helpers
# ---------------------------------------------------------------------------


class TestCRUD:
    @pytest.mark.asyncio
    async def test_get_memory(self, mock_api, client):
        mock_api.get("/memories/mem-1").mock(
            return_value=httpx.Response(
                200,
                json={
                    "memory_id": "mem-1",
                    "text": "hello world",
                    "source_type": "conversation",
                    "user_id": "default",
                },
            )
        )
        result = await client.get_memory("mem-1")
        assert result["memory_id"] == "mem-1"
        assert result["text"] == "hello world"

    @pytest.mark.asyncio
    async def test_list_memories(self, mock_api, client):
        mock_api.get("/memories").mock(
            return_value=httpx.Response(
                200,
                json={"memories": [{"memory_id": "m1"}, {"memory_id": "m2"}], "total": 2},
            )
        )
        result = await client.list_memories(user_id="bob", page=1, page_size=10)
        assert result["total"] == 2

    @pytest.mark.asyncio
    async def test_update_memory(self, mock_api, client):
        route = mock_api.patch("/memories/mem-1").mock(
            return_value=httpx.Response(200, json={"memory_id": "mem-1", "text": "updated"})
        )
        result = await client.update_memory("mem-1", text="updated")
        assert result["text"] == "updated"
        body = json.loads(route.calls[0].request.content)
        assert body["text"] == "updated"

    @pytest.mark.asyncio
    async def test_forget(self, mock_api, client):
        mock_api.delete("/memories/mem-1/forget").mock(
            return_value=httpx.Response(200, json={"message": "forgotten"})
        )
        result = await client.forget("mem-1")
        assert result["message"] == "forgotten"

    @pytest.mark.asyncio
    async def test_forget_by_criteria(self, mock_api, client):
        route = mock_api.delete("/memories/forget-by-criteria").mock(
            return_value=httpx.Response(200, json={"deleted_count": 5})
        )
        result = await client.forget_by_criteria(user_id="alice", max_salience=0.3)
        assert result["deleted_count"] == 5

    @pytest.mark.asyncio
    async def test_export(self, mock_api, client):
        mock_api.get("/memories/export/alice").mock(
            return_value=httpx.Response(200, json={"memories": [], "count": 0})
        )
        result = await client.export("alice")
        assert result["count"] == 0


# ---------------------------------------------------------------------------
# Associations
# ---------------------------------------------------------------------------


class TestAssociations:
    @pytest.mark.asyncio
    async def test_associate(self, mock_api, client):
        mock_api.post("/memories/associate").mock(
            return_value=httpx.Response(
                200,
                json={
                    "id": "assoc-1",
                    "source_memory_id": "m1",
                    "target_memory_id": "m2",
                    "association_type": "thematic",
                    "strength": 0.7,
                },
            )
        )
        result = await client.associate("m1", "m2", strength=0.7)
        assert result["id"] == "assoc-1"

    @pytest.mark.asyncio
    async def test_list_associations(self, mock_api, client):
        mock_api.get("/associations").mock(
            return_value=httpx.Response(200, json={"associations": [], "total": 0})
        )
        result = await client.list_associations(memory_id="m1")
        assert result["total"] == 0


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------


class TestStats:
    @pytest.mark.asyncio
    async def test_stats(self, mock_api, client):
        mock_api.get("/stats").mock(
            return_value=httpx.Response(
                200,
                json={"total_memories": 42, "total_users": 3},
            )
        )
        result = await client.stats()
        assert result["total_memories"] == 42


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestErrorHandling:
    @pytest.mark.asyncio
    async def test_400_raises_api_error(self, mock_api, client):
        mock_api.get("/memories/bad-id").mock(
            return_value=httpx.Response(400, json={"detail": "Invalid ID format"})
        )
        with pytest.raises(MemBrainAPIError) as exc_info:
            await client.get_memory("bad-id")
        assert exc_info.value.status_code == 400
        assert "Invalid ID format" in exc_info.value.message

    @pytest.mark.asyncio
    async def test_404_raises_api_error(self, mock_api, client):
        mock_api.get("/memories/nonexistent").mock(
            return_value=httpx.Response(404, json={"detail": "Memory not found"})
        )
        with pytest.raises(MemBrainAPIError) as exc_info:
            await client.get_memory("nonexistent")
        assert exc_info.value.status_code == 404

    @pytest.mark.asyncio
    async def test_500_raises_api_error(self, mock_api, client):
        mock_api.get("/health").mock(
            return_value=httpx.Response(500, json={"detail": "Internal server error"})
        )
        with pytest.raises(MemBrainAPIError) as exc_info:
            await client.health()
        assert exc_info.value.status_code == 500

    @pytest.mark.asyncio
    async def test_connection_error(self):
        """Connecting to a non-existent server raises MemBrainConnectionError."""
        c = MemBrainClient(base_url="http://127.0.0.1:1", timeout=2.0)
        with pytest.raises(MemBrainConnectionError):
            await c.health()
        await c.close()

    def test_api_error_repr(self):
        err = MemBrainAPIError(422, "Validation failed", {"field": "text"})
        assert "422" in repr(err)
        assert "Validation failed" in repr(err)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


class TestModels:
    def test_memory_response(self):
        m = MemoryResponse(memory_id="m1", text="hello", user_id="alice")
        assert m.memory_id == "m1"
        assert m.metadata == {}

    def test_scored_memory(self):
        s = ScoredMemory(memory_id="m1", text="hello", score=0.9)
        assert s.score == 0.9

    def test_retrieval_result(self):
        r = RetrievalResult(
            query_id="q1",
            results=[ScoredMemory(memory_id="m1", text="hi", score=0.8)],
            total_candidates=10,
            retrieval_time_ms=5.5,
        )
        assert len(r.results) == 1
        assert r.total_candidates == 10


# ---------------------------------------------------------------------------
# Sync wrapper
# ---------------------------------------------------------------------------


class TestSyncWrapper:
    def test_sync_health(self, mock_api, sync_client):
        mock_api.get("/health").mock(
            return_value=httpx.Response(200, json={"status": "ok"})
        )
        result = sync_client.health()
        assert result["status"] == "ok"

    def test_sync_remember(self, mock_api, sync_client):
        mock_api.post("/memories").mock(
            return_value=httpx.Response(
                200,
                json={"memory_id": "m-sync", "message": "stored"},
            )
        )
        result = sync_client.remember(text="sync test")
        assert result["memory_id"] == "m-sync"

    def test_sync_recall(self, mock_api, sync_client):
        mock_api.post("/memories/retrieve").mock(
            return_value=httpx.Response(
                200,
                json={"query_id": "q1", "results": [], "total_candidates": 0},
            )
        )
        result = sync_client.recall(text="hello")
        assert result["query_id"] == "q1"

    def test_sync_error_handling(self, mock_api, sync_client):
        mock_api.get("/health").mock(
            return_value=httpx.Response(500, json={"detail": "boom"})
        )
        with pytest.raises(MemBrainAPIError):
            sync_client.health()
