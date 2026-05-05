"""
MemBrain — OpenAI Compatible LLM Adapter

Works with any OpenAI-compatible API (vLLM, LMStudio, MiMo, Together.ai, etc.)
Handles reasoning models (MiMo) that return reasoning_content alongside content.
"""

from __future__ import annotations

import base64
import json
import mimetypes
from pathlib import Path
import re

import httpx
import structlog
from pydantic import BaseModel, ValidationError

from ..config import OpenAICompatibleConfig
from .base import LLMAdapter

logger = structlog.get_logger()


class OpenAICompatibleAdapter(LLMAdapter):
    """LLM adapter for OpenAI-compatible APIs."""

    def __init__(self, config: OpenAICompatibleConfig) -> None:
        self._base_url = config.base_url.rstrip("/")
        self._model = config.model
        self._api_key = config.api_key
        self._timeout = 120  # reasoning models need more time
        self._client = httpx.AsyncClient(
            timeout=self._timeout,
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
        max_tokens: int = 8192,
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
        # Note: some models (MiMo reasoning) don't support response_format.
        # We rely on prompt instructions + post-processing for JSON extraction.
        if response_format == "json":
            payload["response_format"] = {"type": "json_object"}

        resp = await self._client.post(f"{self._base_url}/chat/completions", json=payload)
        resp.raise_for_status()
        data = resp.json()

        msg = data["choices"][0]["message"]
        content = msg.get("content") or ""

        # Some reasoning models (MiMo, o1) put the actual answer in content
        # and reasoning in reasoning_content. If content is empty, try reasoning_content.
        if not content.strip() and msg.get("reasoning_content"):
            logger.warning("model_returned_empty_content", model=self._model)
            # Extract any JSON from reasoning as fallback
            reasoning = msg["reasoning_content"]
            content = self._extract_json_from_text(reasoning) or reasoning

        return content

    async def generate_structured(
        self,
        prompt: str,
        schema: type[BaseModel],
        system_prompt: str = "",
        temperature: float = 0.1,
        max_retries: int = 2,
    ) -> BaseModel:
        last_error: Exception | None = None
        for attempt in range(max_retries + 1):
            raw = await self.generate(
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=8192,
            )
            # Try to extract JSON from the response
            json_str = self._extract_json(raw)
            if json_str is None:
                logger.warning("no_json_found", attempt=attempt, raw_preview=raw[:200])
                last_error = ValueError(f"No JSON found in response: {raw[:200]}")
                continue

            try:
                data = json.loads(json_str)
                return schema.model_validate(data)
            except (json.JSONDecodeError, ValidationError) as e:
                logger.warning("structured_parse_failed", attempt=attempt, error=str(e))
                last_error = e
                continue
        raise last_error or ValueError("Failed to generate structured output")

    async def generate_multimodal(
        self,
        messages: list[dict],
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> str:
        """Generate a completion from multimodal messages.

        Messages should already contain properly formatted content blocks
        (image_url, input_audio, video_url). Use the helper methods
        _prepare_image_content, _prepare_audio_content, _prepare_video_content
        to construct these blocks from files.
        """
        payload: dict = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        logger.debug(
            "generate_multimodal request",
            model=self._model,
            num_messages=len(messages),
        )

        resp = await self._client.post(
            f"{self._base_url}/chat/completions", json=payload
        )
        resp.raise_for_status()
        data = resp.json()

        msg = data["choices"][0]["message"]
        content = msg.get("content") or ""

        # MiMo reasoning models may put the answer in reasoning_content
        if not content.strip() and msg.get("reasoning_content"):
            logger.warning(
                "model_returned_empty_content_multimodal", model=self._model
            )
            reasoning = msg["reasoning_content"]
            content = self._extract_json_from_text(reasoning) or reasoning

        logger.debug(
            "generate_multimodal response",
            content_length=len(content),
        )
        return content

    def _prepare_image_content(self, image_path_or_bytes: str | bytes) -> dict:
        """Read an image file and return a base64-encoded image_url content block.

        Parameters
        ----------
        image_path_or_bytes : str | bytes
            Either a file path string or raw image bytes.

        Returns
        -------
        dict
            OpenAI-compatible image_url content block:
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}
        """
        if isinstance(image_path_or_bytes, bytes):
            raw = image_path_or_bytes
            mime = "image/jpeg"  # default assumption for raw bytes
        else:
            path = Path(image_path_or_bytes)
            raw = path.read_bytes()
            mime = mimetypes.guess_type(str(path))[0] or "image/jpeg"

        b64 = base64.b64encode(raw).decode("ascii")
        data_url = f"data:{mime};base64,{b64}"

        return {
            "type": "image_url",
            "image_url": {"url": data_url},
        }

    def _prepare_audio_content(self, audio_path_or_bytes: str | bytes) -> dict:
        """Read an audio file and return a base64-encoded input_audio content block.

        Parameters
        ----------
        audio_path_or_bytes : str | bytes
            Either a file path string or raw audio bytes.

        Returns
        -------
        dict
            OpenAI-compatible input_audio content block:
            {"type": "input_audio", "input_audio": {"data": "data:audio/mp3;base64,..."}}
        """
        if isinstance(audio_path_or_bytes, bytes):
            raw = audio_path_or_bytes
            mime = "audio/mpeg"  # default assumption for raw bytes
        else:
            path = Path(audio_path_or_bytes)
            raw = path.read_bytes()
            mime = mimetypes.guess_type(str(path))[0] or "audio/mpeg"

        b64 = base64.b64encode(raw).decode("ascii")
        data_url = f"data:{mime};base64,{b64}"

        return {
            "type": "input_audio",
            "input_audio": {"data": data_url},
        }

    @staticmethod
    def _prepare_video_content(video_path_or_url: str) -> dict:
        """Return a video_url content block.

        If the input is a URL (http/https), it is passed directly.
        If it is a local file path, it is read and base64-encoded.

        Parameters
        ----------
        video_path_or_url : str
            Either a URL string or a local file path.

        Returns
        -------
        dict
            OpenAI-compatible video_url content block:
            {"type": "video_url", "video_url": {"url": "..."}, "fps": 2, "media_resolution": "default"}
        """
        if video_path_or_url.startswith(("http://", "https://")):
            url = video_path_or_url
        else:
            path = Path(video_path_or_url)
            raw = path.read_bytes()
            mime = mimetypes.guess_type(str(path))[0] or "video/mp4"
            b64 = base64.b64encode(raw).decode("ascii")
            url = f"data:{mime};base64,{b64}"

        return {
            "type": "video_url",
            "video_url": {"url": url},
            "fps": 2,
            "media_resolution": "default",
        }

    @staticmethod
    def _extract_json(text: str) -> str | None:
        """Extract JSON object or array from text (may contain markdown, reasoning, etc.)."""
        # Try direct parse first
        stripped = text.strip()
        if stripped.startswith("{") or stripped.startswith("["):
            return stripped

        # Try extracting from markdown code blocks
        code_block = re.search(r"```(?:json)?\s*\n?(\{.*?\})\s*\n?```", text, re.DOTALL)
        if code_block:
            return code_block.group(1)

        # Try finding first { ... } or [ ... ]
        brace_match = re.search(r"\{.*\}", text, re.DOTALL)
        if brace_match:
            return brace_match.group(0)

        bracket_match = re.search(r"\[.*\]", text, re.DOTALL)
        if bracket_match:
            return bracket_match.group(0)

        return None

    @staticmethod
    def _extract_json_from_text(text: str) -> str | None:
        """Try to find a final answer JSON in reasoning text."""
        return OpenAICompatibleAdapter._extract_json(text)

    async def health_check(self) -> bool:
        try:
            resp = await self._client.get(f"{self._base_url}/models")
            return resp.status_code == 200
        except Exception:
            return False

    async def close(self) -> None:
        await self._client.aclose()
