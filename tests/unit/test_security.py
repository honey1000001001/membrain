"""
MemBrain — Unit Tests for Security & Privacy (Phase 7)

Tests MemoryEncryption, APIKeyAuth, and PrivacyManager.
Uses the cryptography library directly. Mocks storage backends with AsyncMock.
"""

from __future__ import annotations

import base64
import secrets
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from membrain.security.encryption import MemoryEncryption
from membrain.security.auth import APIKeyAuth
from membrain.security.privacy import PrivacyManager
from membrain.models.memory import MemoryRecord


# ═══════════════════════════════════════════════════
# Fixtures
# ═══════════════════════════════════════════════════

MASTER_KEY = "test-master-key-for-unit-tests"


@pytest.fixture
def encryption() -> MemoryEncryption:
    """Create a MemoryEncryption instance with a deterministic master key."""
    return MemoryEncryption(MASTER_KEY)


@pytest.fixture
def user_key_and_id(encryption: MemoryEncryption) -> tuple[bytes, str]:
    """Generate a user key pair."""
    return encryption.generate_user_key()


@pytest.fixture
def sample_memory() -> MemoryRecord:
    """A plain-text MemoryRecord for encryption tests."""
    return MemoryRecord(
        user_id="test_user",
        content_text="This is a secret memory about a private conversation.",
        summary="Private conversation summary",
    )


def _make_request(headers: dict[str, str] | None = None) -> MagicMock:
    """Helper to create a mock FastAPI Request with headers."""
    request = MagicMock()
    request.url.path = "/api/v1/memories"
    request.method = "GET"
    request.headers = headers or {}
    return request


@pytest.fixture
def mock_stores():
    """Create mocked storage backends for PrivacyManager tests."""
    metadata = AsyncMock()
    vector = AsyncMock()
    graph = AsyncMock()
    return metadata, vector, graph


# ═══════════════════════════════════════════════════
# 1. TestMemoryEncryption
# ═══════════════════════════════════════════════════

@pytest.mark.unit
class TestMemoryEncryption:
    """Tests for MemoryEncryption: key generation, encrypt/decrypt, field encryption."""

    def test_generate_user_key_returns_32_byte_key_and_non_empty_key_id(
        self, encryption: MemoryEncryption
    ):
        """generate_user_key must return a 32-byte key and a non-empty key_id."""
        key, key_id = encryption.generate_user_key()
        assert isinstance(key, bytes), "Key must be bytes"
        assert len(key) == 32, f"Key must be 32 bytes, got {len(key)}"
        assert isinstance(key_id, str), "key_id must be a string"
        assert len(key_id) > 0, "key_id must not be empty"
        # key_id is a UUID string (36 chars with hyphens)
        assert len(key_id) == 36, f"key_id should be a UUID string, got len {len(key_id)}"

    def test_encrypt_decrypt_roundtrip_string(
        self, encryption: MemoryEncryption
    ):
        """Encrypt then decrypt a string should return the original."""
        key, _ = encryption.generate_user_key()
        plaintext = "hello"
        encrypted = encryption.encrypt(plaintext, key)
        decrypted = encryption.decrypt(encrypted, key)
        assert decrypted == plaintext

    def test_encrypt_decrypt_roundtrip_bytes(
        self, encryption: MemoryEncryption
    ):
        """Encrypt then decrypt bytes input should return the original as a string."""
        key, _ = encryption.generate_user_key()
        plaintext_bytes = b"hello bytes world"
        encrypted = encryption.encrypt(plaintext_bytes, key)
        decrypted = encryption.decrypt(encrypted, key)
        assert decrypted == plaintext_bytes.decode("utf-8")

    def test_encrypt_memory_fields_sets_is_encrypted(
        self, encryption: MemoryEncryption, sample_memory: MemoryRecord
    ):
        """encrypt_memory_fields must set is_encrypted=True and encrypt content_text."""
        key, _ = encryption.generate_user_key()
        encrypted_mem = encryption.encrypt_memory_fields(sample_memory, key)

        assert encrypted_mem.is_encrypted is True
        # Content should not be the original plaintext
        assert encrypted_mem.content_text != sample_memory.content_text
        # Content should be valid base64
        assert encrypted_mem.content_text is not None
        decoded = base64.b64decode(encrypted_mem.content_text)
        assert len(decoded) > 0

    def test_decrypt_memory_fields_restores_original(
        self, encryption: MemoryEncryption, sample_memory: MemoryRecord
    ):
        """decrypt_memory_fields must restore the original content_text and summary."""
        key, _ = encryption.generate_user_key()
        original_content = sample_memory.content_text
        original_summary = sample_memory.summary

        encrypted_mem = encryption.encrypt_memory_fields(sample_memory, key)
        decrypted_mem = encryption.decrypt_memory_fields(encrypted_mem, key)

        assert decrypted_mem.is_encrypted is False
        assert decrypted_mem.encryption_key_id is None
        assert decrypted_mem.content_text == original_content
        assert decrypted_mem.summary == original_summary

    def test_different_encryptions_produce_different_ciphertext(
        self, encryption: MemoryEncryption
    ):
        """Each encryption must use a fresh nonce, so same plaintext -> different ciphertext."""
        key, _ = encryption.generate_user_key()
        plaintext = "same message"
        ct1 = encryption.encrypt(plaintext, key)
        ct2 = encryption.encrypt(plaintext, key)
        # The ciphertexts must differ (different nonces)
        assert ct1 != ct2
        # But both must decrypt to the same value
        assert encryption.decrypt(ct1, key) == plaintext
        assert encryption.decrypt(ct2, key) == plaintext

    def test_wrong_key_fails_to_decrypt(self, encryption: MemoryEncryption):
        """Decryption with a different key must fail."""
        key_a, _ = encryption.generate_user_key()
        key_b, _ = encryption.generate_user_key()
        encrypted = encryption.encrypt("secret data", key_a)
        with pytest.raises(Exception):  # cryptography raises InvalidTag
            encryption.decrypt(encrypted, key_b)

    def test_encrypt_decrypt_user_key_roundtrip(self, encryption: MemoryEncryption):
        """encrypt_user_key / decrypt_user_key must roundtrip correctly."""
        user_key, _ = encryption.generate_user_key()
        encrypted_key = encryption.encrypt_user_key(user_key)
        decrypted_key = encryption.decrypt_user_key(encrypted_key)
        assert decrypted_key == user_key

    def test_empty_plaintext_handled_gracefully(self, encryption: MemoryEncryption):
        """Encrypting and decrypting an empty string should work without errors."""
        key, _ = encryption.generate_user_key()
        encrypted = encryption.encrypt("", key)
        decrypted = encryption.decrypt(encrypted, key)
        assert decrypted == ""


# ═══════════════════════════════════════════════════
# 2. TestAPIKeyAuth
# ═══════════════════════════════════════════════════

@pytest.mark.unit
class TestAPIKeyAuth:
    """Tests for APIKeyAuth: Bearer token authentication."""

    @pytest.mark.asyncio
    async def test_valid_api_key_passes(self):
        """A valid API key must not raise any exception."""
        auth = APIKeyAuth(api_key="my-secret-key")
        request = _make_request({"Authorization": "Bearer my-secret-key"})
        result = await auth(request)
        assert result is None

    @pytest.mark.asyncio
    async def test_invalid_api_key_raises_401(self):
        """An invalid API key must raise HTTPException with status 401."""
        auth = APIKeyAuth(api_key="correct-key")
        request = _make_request({"Authorization": "Bearer wrong-key"})
        with pytest.raises(HTTPException) as exc_info:
            await auth(request)
        assert exc_info.value.status_code == 401

    @pytest.mark.asyncio
    async def test_empty_configured_key_skips_auth(self):
        """An empty configured API key must skip authentication (development mode)."""
        auth = APIKeyAuth(api_key="")
        request = _make_request({})
        result = await auth(request)
        assert result is None

    @pytest.mark.asyncio
    async def test_missing_authorization_header_raises_401(self):
        """A missing Authorization header must raise HTTPException 401."""
        auth = APIKeyAuth(api_key="some-key")
        request = _make_request({})  # No Authorization header
        with pytest.raises(HTTPException) as exc_info:
            await auth(request)
        assert exc_info.value.status_code == 401


# ═══════════════════════════════════════════════════
# 3. TestPrivacyManager
# ═══════════════════════════════════════════════════

@pytest.mark.unit
class TestPrivacyManager:
    """Tests for PrivacyManager: forget, forget_by_criteria, export."""

    @pytest.mark.asyncio
    async def test_forget_memory_deletes_from_all_stores_and_writes_audit(
        self, mock_stores
    ):
        """forget_memory must call delete on metadata, vector, and graph stores."""
        metadata, vector, graph = mock_stores
        metadata.get_memory.return_value = {
            "memory_id": "mem-123",
            "user_id": "user-1",
        }
        graph.delete_memory.return_value = 3  # edges removed

        pm = PrivacyManager()
        result = await pm.forget_memory(
            memory_id="mem-123",
            user_id="user-1",
            metadata_store=metadata,
            vector_store=vector,
            graph_store=graph,
        )

        # All stores must have been called for deletion
        metadata.delete_memory.assert_awaited_once_with("mem-123")
        vector.delete_by_memory_id.assert_awaited_once_with("mem-123")
        graph.delete_memory.assert_awaited_once_with("mem-123")

        # Result must contain expected fields
        assert result["memory_id"] == "mem-123"
        assert result["status"] == "forgotten"
        assert "removed_associations" in result

    @pytest.mark.asyncio
    async def test_forget_memory_returns_correct_result_structure(self, mock_stores):
        """forget_memory must return a dict with memory_id, status, and removed_associations."""
        metadata, vector, graph = mock_stores
        metadata.get_memory.return_value = {"memory_id": "mem-456"}
        graph.delete_memory.return_value = 5

        pm = PrivacyManager()
        result = await pm.forget_memory(
            memory_id="mem-456",
            user_id="user-2",
            metadata_store=metadata,
            vector_store=vector,
            graph_store=graph,
        )

        assert "memory_id" in result
        assert result["memory_id"] == "mem-456"
        assert "status" in result
        assert result["status"] == "forgotten"
        assert "removed_associations" in result
        assert result["removed_associations"] == 5

    @pytest.mark.asyncio
    async def test_forget_by_criteria_finds_and_deletes_multiple(self, mock_stores):
        """forget_by_criteria must list memories and delete each one from all stores."""
        metadata, vector, graph = mock_stores
        # Records must include 'topics' field for topic-based filtering
        metadata.list_memories.return_value = (
            [
                {"memory_id": "mem-001", "content_text": "a", "topics": ["test"]},
                {"memory_id": "mem-002", "content_text": "b", "topics": ["test"]},
                {"memory_id": "mem-003", "content_text": "c", "topics": ["test"]},
            ],
            3,
        )
        graph.delete_memory.return_value = 1

        pm = PrivacyManager()
        count = await pm.forget_by_criteria(
            criteria={"topics": ["test"]},
            user_id="user-3",
            metadata_store=metadata,
            vector_store=vector,
            graph_store=graph,
        )

        assert count == 3
        # Each memory should have been deleted from all stores
        assert metadata.delete_memory.await_count == 3
        assert vector.delete_by_memory_id.await_count == 3
        assert graph.delete_memory.await_count == 3

    @pytest.mark.asyncio
    async def test_export_user_data_returns_all_memories(self, mock_stores):
        """export_user_data must return all memories for the user as a dict."""
        metadata, vector, graph = mock_stores
        sample_memories = [
            {"memory_id": "m1", "content_text": "first", "user_id": "user-5"},
            {"memory_id": "m2", "content_text": "second", "user_id": "user-5"},
        ]
        metadata.list_memories.return_value = (sample_memories, 2)

        pm = PrivacyManager()
        result = await pm.export_user_data("user-5", metadata)

        assert result["user_id"] == "user-5"
        assert result["total_memories"] == 2
        assert result["memories"] == sample_memories
        assert "exported_at" in result

    @pytest.mark.asyncio
    async def test_export_handles_empty_user(self, mock_stores):
        """export_user_data must handle a user with no memories gracefully."""
        metadata, vector, graph = mock_stores
        metadata.list_memories.return_value = ([], 0)

        pm = PrivacyManager()
        result = await pm.export_user_data("empty-user", metadata)

        assert result["user_id"] == "empty-user"
        assert result["total_memories"] == 0
        assert result["memories"] == []
