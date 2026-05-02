"""
MemBrain — Unit Tests for Configuration System
"""

import os
import pytest
import tempfile
from pathlib import Path

from membrain.config import (
    Settings,
    load_settings,
    load_yaml_config,
    _deep_merge,
    PostgreSQLConfig,
    RedisConfig,
    QdrantConfig,
    Neo4jConfig,
    LLMConfig,
    EmbeddingConfig,
)


class TestDeepMerge:
    def test_simple_merge(self):
        base = {"a": 1, "b": 2}
        override = {"b": 3, "c": 4}
        result = _deep_merge(base, override)
        assert result == {"a": 1, "b": 3, "c": 4}

    def test_nested_merge(self):
        base = {"a": {"x": 1, "y": 2}, "b": 3}
        override = {"a": {"y": 5, "z": 6}}
        result = _deep_merge(base, override)
        assert result == {"a": {"x": 1, "y": 5, "z": 6}, "b": 3}

    def test_empty_override(self):
        base = {"a": 1}
        result = _deep_merge(base, {})
        assert result == {"a": 1}

    def test_empty_base(self):
        override = {"a": 1}
        result = _deep_merge({}, override)
        assert result == {"a": 1}


class TestYAMLConfig:
    def test_load_nonexistent(self):
        result = load_yaml_config("/nonexistent/path.yaml")
        assert result == {}

    def test_load_existing(self, tmp_path):
        config_file = tmp_path / "test.yaml"
        config_file.write_text("llm:\n  provider: ollama\n")
        result = load_yaml_config(config_file)
        assert result["llm"]["provider"] == "ollama"


class TestSettings:
    def test_defaults(self):
        s = Settings()
        assert s.llm.provider == "ollama"
        assert s.llm.ollama.model == "qwen2.5:7b"
        assert s.embedding.text.model == "BAAI/bge-m3"
        assert s.embedding.text.dimension == 1024
        assert s.retrieval.default_top_k == 5
        assert s.decay.base_half_life_days == 365

    def test_postgres_url(self):
        cfg = PostgreSQLConfig(host="localhost", port=5432, db="membrain", user="test", password="pw")
        assert "postgresql+asyncpg://test:pw@localhost:5432/membrain" in cfg.url

    def test_redis_url_with_password(self):
        cfg = RedisConfig(host="localhost", port=6379, password="secret")
        assert ":secret@" in cfg.url
        assert "redis://" in cfg.url

    def test_redis_url_no_password(self):
        cfg = RedisConfig(host="localhost", port=6379, password="")
        assert ":secret@" not in cfg.url


class TestLoadSettings:
    def test_load_from_default_yaml(self):
        """Should load from config/default.yaml if it exists."""
        settings = load_settings(config_dir="/root/membrain/config")
        # Note: .env may override LLM_PROVIDER, so check ollama config separately
        assert settings.llm.ollama.model == "qwen2.5:7b"
        assert settings.embedding.text.model == "BAAI/bge-m3"
        assert settings.embedding.text.dimension == 1024

    def test_env_override(self, monkeypatch):
        """Environment variables should override YAML values."""
        monkeypatch.setenv("LLM_MODEL", "qwen2.5:14b")
        settings = load_settings(config_dir="/root/membrain/config")
        assert settings.llm.openai_compatible.model == "qwen2.5:14b"

    def test_load_with_cpu_profile(self):
        settings = load_settings(config_dir="/root/membrain/config", profile="cpu")
        assert settings.llm.ollama.timeout == 60

    def test_load_with_gpu_profile(self):
        settings = load_settings(config_dir="/root/membrain/config", profile="gpu")
        assert settings.llm.ollama.model == "qwen2.5:14b"
        assert settings.embedding.text.device == "cuda"
