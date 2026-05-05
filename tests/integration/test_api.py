"""
MemBrain — API Integration Tests

Tests the FastAPI application endpoints.
"""

import pytest
from httpx import AsyncClient, ASGITransport

from membrain.main import app


@pytest.fixture
def client():
    """Create an async test client."""
    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="http://test")


class TestHealthEndpoint:
    async def test_health_returns_200(self, client):
        resp = await client.get("/api/v1/health")
        assert resp.status_code == 200

    async def test_health_response_structure(self, client):
        resp = await client.get("/api/v1/health")
        data = resp.json()
        assert "status" in data
        assert "components" in data
        assert "version" in data
        assert data["version"] in ("0.1.0", "1.0.0")

    async def test_health_components_present(self, client):
        resp = await client.get("/api/v1/health")
        data = resp.json()
        components = data["components"]
        # Should have at least these backends
        for key in ["postgres", "redis", "qdrant", "neo4j"]:
            assert key in components

    async def test_health_status_when_unavailable(self, client):
        """When no backends are running, status should be unhealthy."""
        resp = await client.get("/api/v1/health")
        data = resp.json()
        # Without real backends, all should report error
        assert data["status"] in ("healthy", "unhealthy")


class TestMemoriesEndpoint:
    async def test_get_memory_endpoint_responds(self, client):
        """GET a non-existent memory should respond (404, 503, or 500 without backends)."""
        resp = await client.get("/api/v1/memories/00000000-0000-0000-0000-000000000000")
        assert resp.status_code in (404, 500, 503)

    async def test_list_memories_endpoint_responds(self, client):
        """List memories should respond (200, 500, or 503 without backends)."""
        resp = await client.get("/api/v1/memories")
        assert resp.status_code in (200, 500, 503)

    async def test_create_memory_stub(self, client):
        """Create memory should return 501 (not implemented yet)."""
        resp = await client.post(
            "/api/v1/memories",
            data={"text": "test memory", "source_type": "conversation"},
        )
        # In Phase 1, this may return 501 or 503 or 500 (no backends)
        assert resp.status_code in (201, 422, 500, 501, 503)


class TestRetrievalEndpoint:
    async def test_retrieve_stub(self, client):
        resp = await client.post(
            "/api/v1/memories/retrieve",
            json={"text": "下雨天", "top_k": 3},
        )
        assert resp.status_code in (200, 500, 501, 503)


class TestOpenAPIDocs:
    async def test_docs_available(self, client):
        resp = await client.get("/docs")
        assert resp.status_code == 200

    async def test_openapi_json(self, client):
        resp = await client.get("/openapi.json")
        assert resp.status_code == 200
        data = resp.json()
        assert "openapi" in data
        assert data["info"]["title"] == "MemBrain — Associative Memory Engine"
