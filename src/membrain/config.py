"""
MemBrain — Configuration System

Pydantic Settings based configuration management with YAML support.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings


# ──────────────────────────────────────────────
# Sub-config models
# ──────────────────────────────────────────────

class OllamaConfig(BaseModel):
    base_url: str = "http://localhost:11434"
    model: str = "qwen2.5:7b"
    timeout: int = 30


class LlamaCppConfig(BaseModel):
    model_path: str = "/models/qwen2.5-7b-instruct-q4_k_m.gguf"
    n_ctx: int = 8192
    n_gpu_layers: int = 0


class OpenAICompatibleConfig(BaseModel):
    base_url: str = "https://api.example.com/v1"
    api_key: str = ""
    model: str = "qwen2.5-7b-instruct"


class LLMConfig(BaseModel):
    provider: str = "ollama"
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    llamacpp: LlamaCppConfig = Field(default_factory=LlamaCppConfig)
    openai_compatible: OpenAICompatibleConfig = Field(default_factory=OpenAICompatibleConfig)


class EmbeddingModelConfig(BaseModel):
    provider: str = "local"
    model: str = ""
    device: str = "cpu"
    dimension: int = 1024


class EmbeddingConfig(BaseModel):
    text: EmbeddingModelConfig = Field(
        default_factory=lambda: EmbeddingModelConfig(
            model="BAAI/bge-m3", dimension=1024
        )
    )
    image: EmbeddingModelConfig = Field(
        default_factory=lambda: EmbeddingModelConfig(
            model="google/siglip-so400m-patch14-384", dimension=768
        )
    )
    audio: EmbeddingModelConfig = Field(
        default_factory=lambda: EmbeddingModelConfig(
            model="laion/larger_clap_music_and_speech", dimension=512
        )
    )


class RetrievalWeights(BaseModel):
    semantic: float = 0.25
    cue: float = 0.25
    emotion: float = 0.20
    salience: float = 0.15
    recency: float = 0.10
    access: float = 0.05


class RetrievalConfig(BaseModel):
    default_top_k: int = 5
    max_top_k: int = 50
    spreading_max_depth: int = 3
    spreading_decay_rate: float = 0.6
    spreading_activation_threshold: float = 0.1
    weights: RetrievalWeights = Field(default_factory=RetrievalWeights)


class AssociationConfig(BaseModel):
    temporal_window_minutes: int = 60
    semantic_similarity_threshold: float = 0.7
    max_semantic_links: int = 10
    discovery_similarity_threshold: float = 0.65
    discovery_confidence_threshold: float = 0.6
    discovery_max_pairs: int = 1000


class ConsolidationConfig(BaseModel):
    schedule_hour: int = 2
    promotion_threshold: int = 5
    long_term_threshold: float = 0.8
    archive_candidate_days: int = 90
    archive_access_threshold: int = 2


class DecayConfig(BaseModel):
    schedule_hour: int = 3
    base_half_life_days: int = 365
    high_emotion_multiplier: float = 3.0
    high_salience_multiplier: float = 2.0
    consolidated_multiplier: float = 2.0
    frequent_access_multiplier: float = 1.5
    low_priority_threshold: float = 0.3
    archive_threshold: float = 0.05


class ArchiveConfig(BaseModel):
    schedule_day: int = 0  # Sunday
    schedule_hour: int = 4


class SecurityConfig(BaseModel):
    encryption_algorithm: str = "AES-256-GCM"


class FusionWeights(BaseModel):
    text: float = 0.5
    visual: float = 0.3
    audio: float = 0.2


# ──────────────────────────────────────────────
# Database configs
# ──────────────────────────────────────────────

class PostgreSQLConfig(BaseModel):
    host: str = "localhost"
    port: int = 5432
    db: str = "membrain"
    user: str = "membrain"
    password: str = "membrain_dev_2026"

    @property
    def url(self) -> str:
        return f"postgresql+asyncpg://{self.user}:{self.password}@{self.host}:{self.port}/{self.db}"

    @property
    def sync_url(self) -> str:
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.db}"


class RedisConfig(BaseModel):
    host: str = "localhost"
    port: int = 6379
    password: str = "membrain_redis_dev"

    @property
    def url(self) -> str:
        if self.password:
            return f"redis://:{self.password}@{self.host}:{self.port}/0"
        return f"redis://{self.host}:{self.port}/0"

    @property
    def celery_url(self) -> str:
        if self.password:
            return f"redis://:{self.password}@{self.host}:{self.port}/1"
        return f"redis://{self.host}:{self.port}/1"


class QdrantConfig(BaseModel):
    host: str = "localhost"
    port: int = 6333
    grpc_port: int = 6334
    collection_name: str = "membrain_memories"


class Neo4jConfig(BaseModel):
    uri: str = "bolt://localhost:7687"
    user: str = "neo4j"
    password: str = "membrain_neo4j_dev"


class StorageConfig(BaseModel):
    postgres: PostgreSQLConfig = Field(default_factory=PostgreSQLConfig)
    redis: RedisConfig = Field(default_factory=RedisConfig)
    qdrant: QdrantConfig = Field(default_factory=QdrantConfig)
    neo4j: Neo4jConfig = Field(default_factory=Neo4jConfig)


# ──────────────────────────────────────────────
# Application config
# ──────────────────────────────────────────────

class AppConfig(BaseModel):
    env: str = "development"
    log_level: str = "info"
    host: str = "0.0.0.0"
    port: int = 8000
    master_key: str = "change-me-in-production"
    api_key: str = ""


# ──────────────────────────────────────────────
# Root Settings
# ──────────────────────────────────────────────

class Settings(BaseSettings):
    """MemBrain application settings — loaded from YAML + env vars."""

    app: AppConfig = Field(default_factory=AppConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    association: AssociationConfig = Field(default_factory=AssociationConfig)
    consolidation: ConsolidationConfig = Field(default_factory=ConsolidationConfig)
    decay: DecayConfig = Field(default_factory=DecayConfig)
    archive: ArchiveConfig = Field(default_factory=ArchiveConfig)
    security: SecurityConfig = Field(default_factory=SecurityConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    fusion: FusionWeights = Field(default_factory=FusionWeights)

    model_config = {"env_prefix": "MEMBRAIN_", "env_nested_delimiter": "__"}


def _deep_merge(base: dict, override: dict) -> dict:
    """Deep merge override into base."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML config file."""
    path = Path(config_path)
    if not path.exists():
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def load_settings(
    config_dir: str | Path | None = None,
    profile: str | None = None,
) -> Settings:
    """
    Load settings from YAML config files.

    Priority: environment variables > profile yaml > default yaml
    """
    # Load .env file if present (for development convenience)
    try:
        from dotenv import load_dotenv
        project_root = Path(__file__).parent.parent.parent
        env_file = project_root / ".env"
        if env_file.exists():
            load_dotenv(env_file, override=False)
    except ImportError:
        pass

    if config_dir is None:
        config_dir = Path(__file__).parent.parent.parent / "config"
    else:
        config_dir = Path(config_dir)

    # Load default
    raw = load_yaml_config(config_dir / "default.yaml")

    # Apply profile overlay (cpu.yaml, gpu.yaml, etc.)
    if profile:
        profile_path = config_dir / f"{profile}.yaml"
        if profile_path.exists():
            overlay = load_yaml_config(profile_path)
            raw = _deep_merge(raw, overlay)

    # Environment variable overrides
    env_overrides = _env_overrides()
    if env_overrides:
        raw = _deep_merge(raw, env_overrides)

    return Settings(**raw)


def _env_overrides() -> dict[str, Any]:
    """Build config dict from environment variables."""
    env_map = {
        "POSTGRES_HOST": ("storage", "postgres", "host"),
        "POSTGRES_PORT": ("storage", "postgres", "port"),
        "POSTGRES_DB": ("storage", "postgres", "db"),
        "POSTGRES_USER": ("storage", "postgres", "user"),
        "POSTGRES_PASSWORD": ("storage", "postgres", "password"),
        "REDIS_HOST": ("storage", "redis", "host"),
        "REDIS_PORT": ("storage", "redis", "port"),
        "REDIS_PASSWORD": ("storage", "redis", "password"),
        "QDRANT_HOST": ("storage", "qdrant", "host"),
        "QDRANT_PORT": ("storage", "qdrant", "port"),
        "NEO4J_URI": ("storage", "neo4j", "uri"),
        "NEO4J_USER": ("storage", "neo4j", "user"),
        "NEO4J_PASSWORD": ("storage", "neo4j", "password"),
        "LLM_PROVIDER": ("llm", "provider"),
        "LLM_BASE_URL": ("llm", "openai_compatible", "base_url"),
        "LLM_MODEL": ("llm", "openai_compatible", "model"),
        "LLM_API_KEY": ("llm", "openai_compatible", "api_key"),
        "MEMBRAIN_MASTER_KEY": ("app", "master_key"),
        "MEMBRAIN_API_KEY": ("app", "api_key"),
        "MEMBRAIN_ENV": ("app", "env"),
        "MEMBRAIN_LOG_LEVEL": ("app", "log_level"),
        "MEMBRAIN_HOST": ("app", "host"),
        "MEMBRAIN_PORT": ("app", "port"),
    }

    result: dict[str, Any] = {}
    for env_var, path in env_map.items():
        value = os.environ.get(env_var)
        if value is not None:
            # Build nested dict
            d = result
            for key in path[:-1]:
                d = d.setdefault(key, {})
            # Type coercion for port numbers
            final_key = path[-1]
            if final_key == "port" and value.isdigit():
                d[final_key] = int(value)
            else:
                d[final_key] = value

    return result
