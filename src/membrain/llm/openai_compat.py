"""
MemBrain — OpenAI Compatible LLM Adapter

Works with any OpenAI-compatible API (vLLM, LMStudio, Together.ai, etc.)
"""

from __future__ import annotations

import json

import httpx
from pydantic import BaseModel, ValidationError

from ..config import OpenAICompatibleConfig
from .base import LLMAdapter


class OpenAICompatibleAdapter(LLMAdapter):
    """LLM adapter for OpenAI-compatible APIs."""

    def __init__(self, config: OpenAICompatibleConfig) -> None:
        self._base_url = config.base_url.rstrip("/")
        self._model = config.model
        self._api_key = config.api_key
        self._client = httpx.AsyncClient(
            timeout=60,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
        )

    async def generate(
        self,
        prompt: str,
        system_prompt: str = "",
        temperature: float = 0.3,
        max_tokens: int = 2048,
        response_format: str | None = None,
    ) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload: dict = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_format == "json":
            payload["response_format"] = {"type": "json_object"}

        resp = await self._client.post(f"{self._base_url}/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]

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
            resp = await self._client.get(f"{self._base_url}/models")
            return resp.status_code == 200
        except Exception:
            return False

    async def close(self) -> None:
        await self._client.aclose()
