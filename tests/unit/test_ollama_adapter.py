"""
Unit tests for OllamaAdapter.
"""
import json

import httpx
import pytest
import respx
from pydantic import BaseModel

from membrain.config import OllamaConfig
from membrain.llm.ollama import OllamaAdapter


# ── Helpers ───────────────────────────────────────────────────────

def _make_adapter(**overrides) -> OllamaAdapter:
    config = OllamaConfig(
        base_url=overrides.get("base_url", "http://test-ollama:11434"),
        model=overrides.get("model", "test-model:7b"),
        timeout=overrides.get("timeout", 30),
    )
    return OllamaAdapter(config)


def _ollama_response(text: str = "Hello from Ollama") -> dict:
    return {"model": "test-model:7b", "response": text, "done": True}


# ── Tests for generate() ─────────────────────────────────────────

@pytest.mark.unit
class TestOllamaGenerate:
    """Tests for OllamaAdapter.generate()."""

    @respx.mock
    async def test_generate_sends_correct_payload(self):
        adapter = _make_adapter()

        route = respx.post("http://test-ollama:11434/api/generate").respond(
            200, json=_ollama_response("test response")
        )

        result = await adapter.generate(
            prompt="Hello",
            system_prompt="You are a test bot",
            temperature=0.5,
            max_tokens=1024,
        )

        assert result == "test response"
        assert route.called

        sent = json.loads(route.calls.last.request.content)
        assert sent["model"] == "test-model:7b"
        assert sent["prompt"] == "Hello"
        assert sent["system"] == "You are a test bot"
        assert sent["stream"] is False
        assert sent["options"]["temperature"] == 0.5
        assert sent["options"]["num_predict"] == 1024

        await adapter.close()

    @respx.mock
    async def test_generate_without_system_prompt(self):
        adapter = _make_adapter()

        route = respx.post("http://test-ollama:11434/api/generate").respond(
            200, json=_ollama_response("ok")
        )

        result = await adapter.generate(prompt="Hello")
        assert result == "ok"

        sent = json.loads(route.calls.last.request.content)
        assert "system" not in sent
        assert sent["prompt"] == "Hello"

        await adapter.close()

    @respx.mock
    async def test_generate_json_response_format(self):
        adapter = _make_adapter()

        route = respx.post("http://test-ollama:11434/api/generate").respond(
            200, json=_ollama_response('{"key": "value"}')
        )

        result = await adapter.generate(prompt="give json", response_format="json")
        assert result == '{"key": "value"}'

        sent = json.loads(route.calls.last.request.content)
        assert sent["format"] == "json"

        await adapter.close()

    @respx.mock
    async def test_generate_raises_on_http_error(self):
        adapter = _make_adapter()

        respx.post("http://test-ollama:11434/api/generate").respond(
            500, text="Internal Server Error"
        )

        with pytest.raises(httpx.HTTPStatusError):
            await adapter.generate(prompt="fail")

        await adapter.close()

    @respx.mock
    async def test_generate_returns_empty_string_when_no_response_key(self):
        adapter = _make_adapter()

        respx.post("http://test-ollama:11434/api/generate").respond(
            200, json={"model": "test", "done": True}
        )

        result = await adapter.generate(prompt="test")
        assert result == ""

        await adapter.close()


# ── Tests for generate_structured() ───────────────────────────────

class OllamaTestSchema(BaseModel):
    name: str
    count: int


@pytest.mark.unit
class TestOllamaGenerateStructured:
    """Tests for OllamaAdapter.generate_structured()."""

    @respx.mock
    async def test_generate_structured_with_valid_json(self):
        adapter = _make_adapter()

        respx.post("http://test-ollama:11434/api/generate").respond(
            200, json=_ollama_response('{"name": "test", "count": 5}')
        )

        result = await adapter.generate_structured(
            prompt="structured data",
            schema=OllamaTestSchema,
        )

        assert isinstance(result, OllamaTestSchema)
        assert result.name == "test"
        assert result.count == 5

        await adapter.close()

    @respx.mock
    async def test_generate_structured_sends_json_format(self):
        adapter = _make_adapter()

        route = respx.post("http://test-ollama:11434/api/generate").respond(
            200, json=_ollama_response('{"name": "x", "count": 1}')
        )

        await adapter.generate_structured(
            prompt="data",
            schema=OllamaTestSchema,
        )

        sent = json.loads(route.calls.last.request.content)
        assert sent["format"] == "json"

        await adapter.close()

    @respx.mock
    async def test_generate_structured_retries_on_parse_failure(self):
        adapter = _make_adapter()

        respx.post("http://test-ollama:11434/api/generate").mock(
            side_effect=[
                httpx.Response(200, json=_ollama_response("not valid json")),
                httpx.Response(200, json=_ollama_response('{"name": "ok", "count": 3}')),
            ]
        )

        result = await adapter.generate_structured(
            prompt="try again",
            schema=OllamaTestSchema,
            max_retries=2,
        )

        assert result.name == "ok"
        assert result.count == 3

        await adapter.close()

    @respx.mock
    async def test_generate_structured_raises_after_exhausted_retries(self):
        adapter = _make_adapter()

        respx.post("http://test-ollama:11434/api/generate").respond(
            200, json=_ollama_response("garbage output")
        )

        with pytest.raises((ValueError, json.JSONDecodeError)):
            await adapter.generate_structured(
                prompt="nope",
                schema=OllamaTestSchema,
                max_retries=0,
            )

        await adapter.close()


# ── Tests for health_check() ─────────────────────────────────────

@pytest.mark.unit
class TestOllamaHealthCheck:
    """Tests for OllamaAdapter.health_check()."""

    @respx.mock
    async def test_health_check_success(self):
        adapter = _make_adapter()

        respx.get("http://test-ollama:11434/api/tags").respond(
            200, json={"models": [{"name": "test-model:7b"}]}
        )

        result = await adapter.health_check()
        assert result is True

        await adapter.close()

    @respx.mock
    async def test_health_check_returns_false_on_non_200(self):
        adapter = _make_adapter()

        respx.get("http://test-ollama:11434/api/tags").respond(
            503, text="Service Unavailable"
        )

        result = await adapter.health_check()
        assert result is False

        await adapter.close()

    @respx.mock
    async def test_health_check_returns_false_on_connection_error(self):
        adapter = _make_adapter()

        respx.get("http://test-ollama:11434/api/tags").mock(
            side_effect=httpx.ConnectError("connection refused")
        )

        result = await adapter.health_check()
        assert result is False

        await adapter.close()
