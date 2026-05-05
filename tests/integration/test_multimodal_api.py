"""
Phase 6 integration tests — real MiMo multimodal API calls.

These tests call the live API and are skippable if no network.
Marked with @pytest.mark.integration so they are excluded from default runs.
"""

from __future__ import annotations

import base64
import struct
import zlib

import pytest
import httpx


def _make_tiny_png() -> bytes:
    """Create a minimal valid 1x1 red PNG in-memory."""
    sig = b"\x89PNG\r\n\x1a\n"

    def chunk(ctype: bytes, data: bytes) -> bytes:
        c = ctype + data
        return (
            struct.pack(">I", len(data))
            + c
            + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    raw = b"\x00\xff\x00\x00"  # filter byte + RGB red pixel
    idat = zlib.compress(raw)
    return sig + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


# ── Skip if no network / no API key ──────────────────────────

def _has_api_key() -> bool:
    """Check whether a usable API key is configured."""
    import os
    key = os.environ.get("MEMBRAIN_LLM_API_KEY", "")
    if key:
        return True
    # Also check the key from config or hardcoded dev key
    try:
        from membrain.config import load_settings
        settings = load_settings()
        return bool(settings.llm.openai_compatible.api_key)
    except Exception:
        return False


def _get_api_config() -> tuple[str, str, str]:
    """Return (base_url, api_key, model) from env or defaults."""
    import os

    base_url = os.environ.get(
        "MEMBRAIN_LLM_BASE_URL",
        "https://token-plan-cn.xiaomimimo.com/v1",
    )
    api_key = os.environ.get(
        "MEMBRAIN_LLM_API_KEY",
        "tp-cxlkijklzi0kpz4386dw6dlrnjjoqvncp7cxzxvtvnfzniq3",
    )
    model = os.environ.get("MEMBRAIN_LLM_MODEL", "mimo-v2.5")
    return base_url, api_key, model


@pytest.mark.integration
class TestRealMiMoMultimodal:
    """Integration tests hitting the real MiMo multimodal API.

    These are skippable when network is unavailable or the API is down.
    """

    @pytest.fixture(autouse=True)
    def _skip_if_no_network(self):
        """Skip integration tests if the API endpoint is unreachable."""
        base_url, _, _ = _get_api_config()
        try:
            r = httpx.get(f"{base_url}/models", timeout=5)
            if r.status_code not in (200, 401, 403):
                pytest.skip("API endpoint unreachable")
        except Exception:
            pytest.skip("No network access to API endpoint")

    async def test_real_image_understanding_tiny_png(self):
        """Call real MiMo API with a 1x1 red PNG and verify 200 response."""
        base_url, api_key, model = _get_api_config()

        img_bytes = _make_tiny_png()
        img_b64 = base64.b64encode(img_bytes).decode()

        resp = httpx.post(
            f"{base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{img_b64}",
                                },
                            },
                            {
                                "type": "text",
                                "text": "这张图片是什么颜色？简短回答。",
                            },
                        ],
                    }
                ],
                "max_tokens": 256,
                "temperature": 0.1,
            },
            timeout=60,
        )

        assert resp.status_code == 200, f"Expected 200, got {resp.status_code}: {resp.text[:200]}"

        data = resp.json()
        assert "choices" in data, f"No 'choices' in response: {data}"
        msg = data["choices"][0]["message"]
        # The model should return some content (or reasoning_content)
        has_content = bool(msg.get("content", "").strip())
        has_reasoning = bool(msg.get("reasoning_content", "").strip())
        assert has_content or has_reasoning, "Message has neither content nor reasoning_content"

    async def test_real_text_call_backward_compat(self):
        """Call real MiMo API with text-only and verify backward compatibility."""
        base_url, api_key, model = _get_api_config()

        resp = httpx.post(
            f"{base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": "你好，请用一句话介绍自己。",
                    }
                ],
                "max_tokens": 128,
                "temperature": 0.1,
            },
            timeout=60,
        )

        assert resp.status_code == 200, f"Expected 200, got {resp.status_code}: {resp.text[:200]}"

        data = resp.json()
        assert "choices" in data
        msg = data["choices"][0]["message"]
        has_content = bool(msg.get("content", "").strip())
        has_reasoning = bool(msg.get("reasoning_content", "").strip())
        assert has_content or has_reasoning, "No content in response"
