"""
MemBrain CLI — API Client Wrapper

Synchronous HTTP client for the MemBrain REST API.
Uses httpx with base URL from MEMBRAIN_API_URL env var (default: http://localhost:8000).
"""

from __future__ import annotations

import os
from typing import Any

import httpx
from rich.console import Console

console = Console(stderr=True)

DEFAULT_BASE_URL = "http://localhost:8000"


def _get_base_url() -> str:
    """Get API base URL from environment or default."""
    return os.environ.get("MEMBRAIN_API_URL", DEFAULT_BASE_URL).rstrip("/")


def _api_url(path: str) -> str:
    """Build full API URL, prepending /api/v1 if needed."""
    base = _get_base_url()
    if not path.startswith("/api/v"):
        path = f"/api/v1{path}"
    return f"{base}{path}"


class MemBrainClient:
    """Synchronous HTTP client for the MemBrain API."""

    def __init__(self, timeout: float = 30.0) -> None:
        self._client = httpx.Client(timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> MemBrainClient:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    # ── Low-level request helpers ──────────────

    def get(self, path: str, **kwargs: Any) -> httpx.Response:
        url = _api_url(path)
        try:
            resp = self._client.get(url, **kwargs)
            resp.raise_for_status()
            return resp
        except httpx.ConnectError:
            console.print(f"[red bold]Error:[/] Cannot connect to MemBrain API at {_get_base_url()}")
            console.print("[dim]Make sure the MemBrain server is running.\nSet MEMBRAIN_API_URL to use a different base URL.[/]")
            raise SystemExit(1)
        except httpx.HTTPStatusError as exc:
            _display_api_error(exc)
            raise SystemExit(1)

    def post(self, path: str, **kwargs: Any) -> httpx.Response:
        url = _api_url(path)
        try:
            resp = self._client.post(url, **kwargs)
            resp.raise_for_status()
            return resp
        except httpx.ConnectError:
            console.print(f"[red bold]Error:[/] Cannot connect to MemBrain API at {_get_base_url()}")
            console.print("[dim]Make sure the MemBrain server is running.\nSet MEMBRAIN_API_URL to use a different base URL.[/]")
            raise SystemExit(1)
        except httpx.HTTPStatusError as exc:
            _display_api_error(exc)
            raise SystemExit(1)

    def patch(self, path: str, **kwargs: Any) -> httpx.Response:
        url = _api_url(path)
        try:
            resp = self._client.patch(url, **kwargs)
            resp.raise_for_status()
            return resp
        except httpx.ConnectError:
            console.print(f"[red bold]Error:[/] Cannot connect to MemBrain API at {_get_base_url()}")
            console.print("[dim]Make sure the MemBrain server is running.\nSet MEMBRAIN_API_URL to use a different base URL.[/]")
            raise SystemExit(1)
        except httpx.HTTPStatusError as exc:
            _display_api_error(exc)
            raise SystemExit(1)

    def delete(self, path: str, **kwargs: Any) -> httpx.Response:
        url = _api_url(path)
        try:
            resp = self._client.delete(url, **kwargs)
            resp.raise_for_status()
            return resp
        except httpx.ConnectError:
            console.print(f"[red bold]Error:[/] Cannot connect to MemBrain API at {_get_base_url()}")
            console.print("[dim]Make sure the MemBrain server is running.\nSet MEMBRAIN_API_URL to use a different base URL.[/]")
            raise SystemExit(1)
        except httpx.HTTPStatusError as exc:
            _display_api_error(exc)
            raise SystemExit(1)


def _display_api_error(exc: httpx.HTTPStatusError) -> None:
    """Display an API error with Rich formatting."""
    status = exc.response.status_code
    try:
        body = exc.response.json()
        detail = body.get("detail", body.get("error", {}).get("message", str(body)))
    except Exception:
        detail = exc.response.text or f"HTTP {status}"

    console.print(f"[red bold]API Error ({status}):[/] {detail}")


def get_client() -> MemBrainClient:
    """Create and return a new MemBrainClient."""
    return MemBrainClient()
