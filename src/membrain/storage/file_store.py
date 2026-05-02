"""
MemBrain — Local File Storage

Handles local file storage for media files (images, audio, video).
"""

from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path
from typing import BinaryIO
from uuid import uuid4

logger = logging.getLogger(__name__)


class FileStore:
    """Local filesystem storage for media files."""

    def __init__(self, base_path: str | Path = "/data/membrain/media") -> None:
        self._base_path = Path(base_path)
        self._base_path.mkdir(parents=True, exist_ok=True)
        logger.info("FileStore initialized at %s", self._base_path)

    async def save(
        self,
        file_data: bytes | BinaryIO,
        filename: str,
        user_id: str,
        subdir: str = "general",
    ) -> str:
        """Save a file and return its relative path.

        Args:
            file_data: The file content as bytes or a file-like object.
            filename: Original filename (used to extract extension).
            user_id: The owning user ID.
            subdir: Subdirectory category (e.g. images, audio, video).

        Returns:
            Relative path to the stored file.
        """
        ext = Path(filename).suffix.lower()
        unique_name = f"{uuid4().hex}{ext}"

        # Organize by user/subdir
        target_dir = self._base_path / user_id / subdir
        target_dir.mkdir(parents=True, exist_ok=True)

        target_path = target_dir / unique_name

        if isinstance(file_data, bytes):
            target_path.write_bytes(file_data)
        else:
            # file-like object
            with open(target_path, "wb") as f:
                shutil.copyfileobj(file_data, f)

        relative_path = str(target_path.relative_to(self._base_path))
        logger.debug("Saved file: %s (%s bytes)", relative_path, target_path.stat().st_size)
        return relative_path

    async def read(self, relative_path: str) -> bytes:
        """Read a file by its relative path."""
        full_path = self._base_path / relative_path
        if not full_path.exists():
            raise FileNotFoundError(f"File not found: {relative_path}")
        return full_path.read_bytes()

    async def delete(self, relative_path: str) -> bool:
        """Delete a file. Returns True if deleted, False if not found."""
        full_path = self._base_path / relative_path
        if full_path.exists():
            full_path.unlink()
            logger.debug("Deleted file: %s", relative_path)
            return True
        logger.warning("File not found for deletion: %s", relative_path)
        return False

    async def exists(self, relative_path: str) -> bool:
        """Check if a file exists."""
        return (self._base_path / relative_path).exists()

    async def get_absolute_path(self, relative_path: str) -> Path:
        """Get the absolute path for a relative file path."""
        return (self._base_path / relative_path).resolve()

    async def list_files(self, user_id: str, subdir: str | None = None) -> list[str]:
        """List all files for a user, optionally filtered by subdir."""
        user_dir = self._base_path / user_id
        if not user_dir.exists():
            return []

        search_dir = user_dir / subdir if subdir else user_dir
        if not search_dir.exists():
            return []

        files = []
        for p in search_dir.rglob("*"):
            if p.is_file():
                files.append(str(p.relative_to(self._base_path)))
        return sorted(files)

    async def health_check(self) -> bool:
        """Check if the base directory is writable."""
        try:
            test_file = self._base_path / ".health_check"
            test_file.write_text("ok")
            test_file.unlink()
            return True
        except Exception as e:
            logger.error("FileStore health check failed: %s", e)
            return False

    async def get_storage_stats(self, user_id: str | None = None) -> dict[str, int]:
        """Get storage statistics."""
        search_dir = self._base_path / user_id if user_id else self._base_path
        if not search_dir.exists():
            return {"file_count": 0, "total_bytes": 0}

        file_count = 0
        total_bytes = 0
        for p in search_dir.rglob("*"):
            if p.is_file():
                file_count += 1
                total_bytes += p.stat().st_size

        return {"file_count": file_count, "total_bytes": total_bytes}
