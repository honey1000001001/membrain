"""
MemBrain CLI Tests

Tests for CLI commands using Typer CliRunner with mocked HTTP calls.
"""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from membrain.cli.main import app

runner = CliRunner()


# ── Fixtures / Helpers ────────────────────────

MOCK_HEALTH_RESPONSE = {
    "status": "healthy",
    "version": "0.1.0",
    "components": {
        "postgres": {"status": "ok", "latency_ms": 1.23},
        "redis": {"status": "ok", "latency_ms": 0.45},
        "qdrant": {"status": "ok", "latency_ms": 2.10},
        "neo4j": {"status": "error", "message": "not configured", "latency_ms": 0.0},
    },
}

MOCK_STATS_RESPONSE = {
    "total_memories": 42,
    "total_associations": 15,
    "total_users": 3,
    "storage_stats": {
        "postgres": "connected",
        "redis": "connected",
        "qdrant": "connected",
        "neo4j": "not connected",
    },
    "retrieval_stats": {
        "total_retrievals": 100,
        "avg_latency_ms": 23.5,
    },
}

MOCK_CREATE_MEMORY_RESPONSE = {
    "memory_id": "550e8400-e29b-41d4-a716-446655440000",
    "summary": "Test memory about hello world",
    "salience": 0.75,
    "emotion": {"primary": "joy", "valence": 0.8},
    "message": "Memory created successfully",
}

MOCK_LIST_MEMORIES_RESPONSE = {
    "items": [
        {
            "memory_id": "550e8400-e29b-41d4-a716-446655440000",
            "user_id": "test_user",
            "source_type": "conversation",
            "modality_type": "text",
            "content_text": "Hello world",
            "summary": "A greeting",
            "salience": 0.8,
            "memory_level": "medium_term",
            "access_count": 1,
            "created_at": "2025-01-15T10:30:00Z",
            "updated_at": "2025-01-15T10:30:00Z",
        },
    ],
    "pagination": {
        "page": 1,
        "page_size": 20,
        "total": 1,
        "total_pages": 1,
    },
}

MOCK_RETRIEVE_RESPONSE = {
    "query_id": "660e8400-e29b-41d4-a716-446655440000",
    "results": [
        {
            "memory": {
                "memory_id": "550e8400-e29b-41d4-a716-446655440000",
                "user_id": "test_user",
                "source_type": "conversation",
                "modality_type": "text",
                "content_text": "Hello world, this is a test",
                "summary": "A greeting",
                "salience": 0.8,
                "memory_level": "medium_term",
                "access_count": 1,
                "created_at": "2025-01-15T10:30:00Z",
                "updated_at": "2025-01-15T10:30:00Z",
            },
            "final_score": 0.92,
            "semantic_score": 0.89,
            "cue_score": 0.7,
            "emotion_score": 0.6,
            "salience_score": 0.8,
            "recency_score": 0.95,
            "access_score": 0.5,
            "retrieval_path": ["semantic", "cue"],
        },
    ],
    "total_candidates": 10,
    "retrieval_time_ms": 45.2,
    "channels_used": ["semantic", "cue", "emotion"],
}


def _mock_response(json_data: dict, status_code: int = 200) -> MagicMock:
    """Create a mock httpx.Response."""
    mock_resp = MagicMock()
    mock_resp.status_code = status_code
    mock_resp.json.return_value = json_data
    mock_resp.raise_for_status.return_value = None
    mock_resp.text = json.dumps(json_data)
    return mock_resp


# ── Tests ─────────────────────────────────────

class TestServiceHealth:
    """Test: membrain service health"""

    @patch("membrain.cli.utils.client.httpx.Client")
    def test_health_displays_component_table(self, mock_client_cls: MagicMock) -> None:
        """service health should call GET /health and display components."""
        mock_http = MagicMock()
        mock_http.get.return_value = _mock_response(MOCK_HEALTH_RESPONSE)
        mock_client_cls.return_value = mock_http

        result = runner.invoke(app, ["service", "health"])

        assert result.exit_code == 0
        # Should display health info
        assert "healthy" in result.output.lower() or "ok" in result.output.lower()


class TestMemoryAdd:
    """Test: membrain memory add 'test text'"""

    @patch("membrain.cli.utils.client.httpx.Client")
    def test_memory_add_creates_memory(self, mock_client_cls: MagicMock) -> None:
        """memory add should POST to /memories and show success."""
        mock_http = MagicMock()
        mock_http.post.return_value = _mock_response(MOCK_CREATE_MEMORY_RESPONSE, 201)
        mock_client_cls.return_value = mock_http

        result = runner.invoke(app, ["memory", "add", "test text"])

        assert result.exit_code == 0
        assert "created" in result.output.lower() or "550e8400" in result.output

    @patch("membrain.cli.utils.client.httpx.Client")
    def test_memory_add_with_options(self, mock_client_cls: MagicMock) -> None:
        """memory add should accept --source-type and --user-id."""
        mock_http = MagicMock()
        mock_http.post.return_value = _mock_response(MOCK_CREATE_MEMORY_RESPONSE, 201)
        mock_client_cls.return_value = mock_http

        result = runner.invoke(
            app,
            ["memory", "add", "test text", "--source-type", "document", "--user-id", "alice"],
        )

        assert result.exit_code == 0
        assert "created" in result.output.lower() or "550e8400" in result.output


class TestMemorySearch:
    """Test: membrain memory search 'query'"""

    @patch("membrain.cli.utils.client.httpx.Client")
    def test_memory_search_returns_results(self, mock_client_cls: MagicMock) -> None:
        """memory search should POST to /memories/retrieve and display results."""
        mock_http = MagicMock()
        mock_http.post.return_value = _mock_response(MOCK_RETRIEVE_RESPONSE)
        mock_client_cls.return_value = mock_http

        result = runner.invoke(app, ["memory", "search", "hello"])

        assert result.exit_code == 0
        assert "550e8400" in result.output or "search" in result.output.lower()

    @patch("membrain.cli.utils.client.httpx.Client")
    def test_memory_search_with_top_k(self, mock_client_cls: MagicMock) -> None:
        """memory search should accept --top-k option."""
        mock_http = MagicMock()
        mock_http.post.return_value = _mock_response(MOCK_RETRIEVE_RESPONSE)
        mock_client_cls.return_value = mock_http

        result = runner.invoke(app, ["memory", "search", "hello", "--top-k", "10"])

        assert result.exit_code == 0


class TestMemoryList:
    """Test: membrain memory list"""

    @patch("membrain.cli.utils.client.httpx.Client")
    def test_memory_list_displays_table(self, mock_client_cls: MagicMock) -> None:
        """memory list should GET /memories and display a table."""
        mock_http = MagicMock()
        mock_http.get.return_value = _mock_response(MOCK_LIST_MEMORIES_RESPONSE)
        mock_client_cls.return_value = mock_http

        result = runner.invoke(app, ["memory", "list"])

        assert result.exit_code == 0
        assert "550e8400" in result.output or "Memory" in result.output or "greeting" in result.output.lower()

    @patch("membrain.cli.utils.client.httpx.Client")
    def test_memory_list_with_user_id(self, mock_client_cls: MagicMock) -> None:
        """memory list should accept --user-id option."""
        mock_http = MagicMock()
        mock_http.get.return_value = _mock_response(MOCK_LIST_MEMORIES_RESPONSE)
        mock_client_cls.return_value = mock_http

        result = runner.invoke(app, ["memory", "list", "--user-id", "alice"])

        assert result.exit_code == 0
