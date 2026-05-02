"""
MemBrain — Ollama LLM Adapter
"""

from __future__ import annotations

import json

import httpx
from pydantic import BaseModel, ValidationError

from ..config import OllamaConfig
from .base import LLMAdapter


class OllamaAdapter(LLMAdapter):
    """LLM adapter for Ollama (local inference server)."""

    def __init__(self, config: OllamaConfig) -> None:
        self._base_url = config.base_url.rstrip("/")
        self._model = config.model
        self._timeout = config.timeout
        self._client = httpx.AsyncClient(timeout=self._timeout)

    async def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.3,
        max_tokens: int = 2048,
        response_format: str | None = None,
    ) -> str:
        payload: dict = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        if system_prompt:
            payload["system"] = system_prompt
        if response_format == "json":
            payload["format"] = "json"

        resp = await self._client.post(f"{self._base_url}/api/generate", json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data.get("response", "")

    async def generate_structured(
        self,
        prompt: str,
        schema: type[BaseModel],
        system_prompt: str = "",
        temperature: float = 0.1,
        max_retries: int = 2,
    ) -> BaseModel:
        last_error: Exception | None = None
        for _ in range(max_retries + 1):
            raw = await self.generate(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                response_format="json",
            )
            try:
                data = json.loads(raw)
                return schema.model_validate(data)
            except (json.JSONDecodeError, ValidationError) as e:
                last_error = e
                continue
        raise last_error or ValueError("Failed to generate structured output")

    async def health_check(self) -> bool:
        try:
            resp = await self._client.get(f"{self._base_url}/api/tags")
            return resp.status_code == 200
        except Exception:
            return False

    async def close(self) -> None:
        await self._client.aclose()
