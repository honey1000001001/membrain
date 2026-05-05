"""
MemBrain — AES-256-GCM Transparent Encryption

Provides field-level encryption for sensitive memory content (content_text, summary)
using AES-256-GCM with PBKDF2-derived keys.
"""

from __future__ import annotations

import base64
import os
import uuid

import structlog
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
from cryptography.hazmat.primitives import hashes

from ..models.memory import MemoryRecord

logger = structlog.get_logger(__name__)

# Constants
_SALT_SIZE = 16
_NONCE_SIZE = 12  # 96-bit nonce for AES-GCM
_KDF_ITERATIONS = 600_000  # OWASP recommended minimum for PBKDF2-SHA256
_KEY_SIZE = 32  # 256 bits


class MemoryEncryption:
    """AES-256-GCM transparent encryption for memory fields.

    Uses a master key (PBKDF2-derived) to encrypt/decrypt user-level keys.
    User keys are random 256-bit keys generated per-user.
    Actual field encryption uses the user key with AES-256-GCM.
    """

    def __init__(self, master_key: str) -> None:
        """Derive a 256-bit encryption key from the master key using PBKDF2.

        Args:
            master_key: The application master key string.
        """
        # Use a fixed salt derived for the root key derivation.
        # The master key is already a high-entropy secret loaded from environment;
        # the per-user keys add real isolation layer.
        self._root_salt = b"membrain-master-v1\x00\x00\x00\x00"[:_SALT_SIZE]
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=_KEY_SIZE,
            salt=self._root_salt,
            iterations=_KDF_ITERATIONS,
        )
        self._master_key_bytes = kdf.derive(master_key.encode("utf-8"))
        self._master_aesgcm = AESGCM(self._master_key_bytes)
        logger.info("MemoryEncryption initialized with PBKDF2-derived master key")

    def generate_user_key(self) -> tuple[bytes, str]:
        """Generate a random 256-bit user encryption key.

        Returns:
            Tuple of (key_bytes, key_id) where key_id is a UUID string.
        """
        key_bytes = os.urandom(_KEY_SIZE)
        key_id = str(uuid.uuid4())
        logger.debug("Generated user key", key_id=key_id)
        return key_bytes, key_id

    def encrypt_user_key(self, user_key: bytes) -> bytes:
        """Encrypt a user key with the master key (AES-GCM).

        Args:
            user_key: The raw user key bytes (32 bytes).

        Returns:
            Encrypted bytes: nonce (12) + ciphertext + tag (16).
        """
        nonce = os.urandom(_NONCE_SIZE)
        ciphertext = self._master_aesgcm.encrypt(nonce, user_key, None)
        return nonce + ciphertext

    def decrypt_user_key(self, encrypted_key: bytes) -> bytes:
        """Decrypt a user key with the master key.

        Args:
            encrypted_key: The encrypted bytes (nonce + ciphertext + tag).

        Returns:
            The original user key bytes (32 bytes).
        """
        nonce = encrypted_key[:_NONCE_SIZE]
        ciphertext = encrypted_key[_NONCE_SIZE:]
        return self._master_aesgcm.decrypt(nonce, ciphertext, None)

    def encrypt(self, plaintext: str | bytes, user_key: bytes) -> bytes:
        """Encrypt plaintext with AES-256-GCM.

        Args:
            plaintext: The data to encrypt (str or bytes).
            user_key: The 256-bit user encryption key.

        Returns:
            Encrypted bytes: nonce (12) + ciphertext + tag (16).
        """
        if isinstance(plaintext, str):
            plaintext = plaintext.encode("utf-8")
        nonce = os.urandom(_NONCE_SIZE)
        aesgcm = AESGCM(user_key)
        ciphertext = aesgcm.encrypt(nonce, plaintext, None)
        return nonce + ciphertext

    def decrypt(self, ciphertext: bytes, user_key: bytes) -> str:
        """Decrypt ciphertext with AES-256-GCM.

        Args:
            ciphertext: Encrypted bytes (nonce + ciphertext + tag).
            user_key: The 256-bit user encryption key.

        Returns:
            The decrypted plaintext as a UTF-8 string.
        """
        nonce = ciphertext[:_NONCE_SIZE]
        encrypted_data = ciphertext[_NONCE_SIZE:]
        aesgcm = AESGCM(user_key)
        plaintext = aesgcm.decrypt(nonce, encrypted_data, None)
        return plaintext.decode("utf-8")

    def encrypt_memory_fields(
        self, memory: MemoryRecord, user_key: bytes
    ) -> MemoryRecord:
        """Encrypt sensitive fields of a MemoryRecord (content_text, summary).

        Does NOT encrypt: embeddings, cues, emotion, metadata.

        Args:
            memory: The memory record to encrypt.
            user_key: The user's encryption key.

        Returns:
            A new MemoryRecord with encrypted content_text and summary,
            is_encrypted=True, and encryption_key_id set.
        """
        data = memory.model_dump()

        # Encrypt content_text
        if data.get("content_text"):
            data["content_text"] = base64.b64encode(
                self.encrypt(data["content_text"], user_key)
            ).decode("ascii")

        # Encrypt summary
        if data.get("summary"):
            data["summary"] = base64.b64encode(
                self.encrypt(data["summary"], user_key)
            ).decode("ascii")

        data["is_encrypted"] = True

        logger.debug(
            "Encrypted memory fields",
            memory_id=str(memory.memory_id),
        )
        return MemoryRecord(**data)

    def decrypt_memory_fields(
        self, memory: MemoryRecord, user_key: bytes
    ) -> MemoryRecord:
        """Decrypt sensitive fields of a MemoryRecord (content_text, summary).

        Args:
            memory: The memory record with encrypted fields.
            user_key: The user's encryption key.

        Returns:
            A new MemoryRecord with decrypted content_text and summary,
            is_encrypted=False.
        """
        data = memory.model_dump()

        # Decrypt content_text
        if data.get("content_text") and data.get("is_encrypted"):
            try:
                data["content_text"] = self.decrypt(
                    base64.b64decode(data["content_text"]), user_key
                )
            except Exception as exc:
                logger.error(
                    "Failed to decrypt content_text",
                    memory_id=str(memory.memory_id),
                    error=str(exc),
                )
                raise

        # Decrypt summary
        if data.get("summary") and data.get("is_encrypted"):
            try:
                data["summary"] = self.decrypt(
                    base64.b64decode(data["summary"]), user_key
                )
            except Exception as exc:
                logger.error(
                    "Failed to decrypt summary",
                    memory_id=str(memory.memory_id),
                    error=str(exc),
                )
                raise

        data["is_encrypted"] = False
        data["encryption_key_id"] = None

        logger.debug(
            "Decrypted memory fields",
            memory_id=str(memory.memory_id),
        )
        return MemoryRecord(**data)
