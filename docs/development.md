# MemBrain Development Guide

> Guide for contributors developing MemBrain.

---

## Table of Contents

- [Project Structure](#project-structure)
- [Development Setup](#development-setup)
- [How to Add a New API Endpoint](#how-to-add-a-new-api-endpoint)
- [How to Add a New Storage Backend](#how-to-add-a-new-storage-backend)
- [Testing Strategy](#testing-strategy)
- [LLM Provider Setup](#llm-provider-setup)

---

## Project Structure

```
membrain/
├── README.md
├── LICENSE                          # Apache 2.0
├── pyproject.toml                   # Build config + dependencies
├── Makefile                         # Common commands
├── docker-compose.yml               # One-click deployment
├── .env.example                     # Environment template
│
├── config/
│   ├── default.yaml                 # Default configuration
│   ├── cpu.yaml                     # CPU-optimized overlay
│   └── gpu.yaml                     # GPU-accelerated overlay
│
├── src/membrain/                    # Main application package
│   ├── __init__.py
│   ├── main.py                      # FastAPI app entry point
│   ├── config.py                    # Pydantic Settings models
│   ├── dependencies.py              # FastAPI dependency injection
│   │
│   ├── api/                         # API layer
│   │   ├── v1/                      # Version 1 routes
│   │   │   ├── memories.py          # Memory CRUD endpoints
│   │   │   ├── retrieval.py         # Retrieval endpoints
│   │   │   ├── associations.py      # Association management
│   │   │   ├── admin.py             # Admin endpoints
│   │   │   └── health.py            # Health check
│   │   └── schemas/                 # Request/Response Pydantic models
│   │       ├── requests.py
│   │       └── responses.py
│   │
│   ├── core/                        # Core business logic
│   │   ├── pipeline/                # Memory write pipeline
│   │   │   ├── encoder.py           # Multi-modal encoder
│   │   │   ├── fusion.py            # Multi-modal fusion
│   │   │   ├── cue_extractor.py     # Cue extraction (LLM)
│   │   │   ├── emotion.py           # Emotion analysis (LLM)
│   │   │   ├── salience.py          # Salience scoring (rule engine)
│   │   │   └── pipeline.py          # Pipeline orchestrator
│   │   ├── retrieval/               # Retrieval engine
│   │   │   ├── engine.py            # Retrieval orchestrator
│   │   │   ├── semantic.py          # Semantic channel (Qdrant)
│   │   │   ├── cue_match.py         # Cue matching channel (PostgreSQL)
│   │   │   ├── emotion.py           # Emotion resonance channel
│   │   │   ├── spreading.py         # Spreading activation (Neo4j)
│   │   │   └── ranker.py            # Fusion ranker
│   │   ├── association/             # Association management
│   │   │   ├── builder.py           # Real-time association building
│   │   │   ├── discovery.py         # Async association discovery
│   │   │   ├── reinforcement.py     # Association strengthening
│   │   │   └── strength.py          # Strength calculations
│   │   └── consolidation/           # Background maintenance
│   │
│   ├── llm/                         # LLM abstraction layer
│   │   ├── base.py                  # Abstract base classes
│   │   ├── ollama.py                # Ollama adapter
│   │   ├── openai_compat.py         # OpenAI-compatible adapter
│   │   ├── embedding.py             # Embedding model manager
│   │   └── factory.py               # Factory pattern creation
│   │
│   ├── storage/                     # Storage abstraction layer
│   │   ├── base.py                  # Abstract base classes
│   │   ├── qdrant_store.py          # Qdrant implementation
│   │   ├── neo4j_store.py           # Neo4j implementation
│   │   ├── postgres_store.py        # PostgreSQL implementation
│   │   ├── redis_cache.py           # Redis cache
│   │   ├── file_store.py            # Local file storage
│   │   └── archive_store_impl.py    # SQLite archive
│   │
│   ├── models/                      # Domain models
│   │   ├── memory.py                # MemoryRecord, EmbeddingSet, MediaReference
│   │   ├── cues.py                  # MemoryCues, Entity, SensoryCues
│   │   ├── emotion.py               # EmotionProfile
│   │   ├── association.py           # Association
│   │   ├── retrieval.py             # RetrievalQuery, ScoredMemory, RetrievalResult
│   │   └── enums.py                 # SourceType, ModalityType, MemoryLevel, AssociationType
│   │
│   ├── workers/                     # Celery background tasks
│   │   ├── celery_app.py            # Celery configuration
│   │   ├── consolidation.py         # Consolidation engine task
│   │   ├── decay.py                 # Decay engine task
│   │   ├── archive.py               # Archive engine task
│   │   └── association_tasks.py     # Association discovery task
│   │
│   ├── security/                    # Security module
│   │   ├── auth.py                  # API key authentication
│   │   ├── encryption.py            # AES-256-GCM encryption
│   │   └── privacy.py               # Privacy manager (forget, export)
│   │
│   ├── cli/                         # CLI tool
│   │   ├── main.py                  # Typer app entry point
│   │   ├── app.py                   # Typer app configuration
│   │   └── commands/                # CLI command groups
│   │       ├── memory.py            # `membrain memory` commands
│   │       ├── graph.py             # `membrain graph` commands
│   │       ├── brain.py             # `membrain brain` commands
│   │       └── service.py           # `membrain service` commands
│   │
│   └── utils/                       # Utility functions
│
├── sdk/membrain_sdk/                # Python SDK
│   ├── __init__.py
│   ├── client.py                    # MemBrainClient
│   ├── models.py                    # SDK data models
│   └── exceptions.py                # SDK exceptions
│
├── tests/
│   ├── unit/                        # Unit tests (no external deps)
│   ├── integration/                 # Integration tests (require services)
│   ├── performance/                 # Benchmark tests
│   ├── cli/                         # CLI tests
│   └── conftest.py                  # Shared fixtures
│
├── migrations/                      # Alembic database migrations
│   ├── alembic.ini
│   └── alembic/env.py
│
├── scripts/                         # Utility scripts
│   └── ...
│
└── docs/                            # Documentation
    ├── architecture.md
    ├── api_reference.md
    ├── deployment.md
    └── development.md
```

---

## Development Setup

```bash
# Clone the repository
git clone https://github.com/honey1000001001/membrain.git
cd membrain

# Create virtual environment and install in dev mode
make dev
source .venv/bin/activate

# Copy and edit environment
cp .env.example .env

# Start infrastructure services
make up

# Run tests
make test

# Run linter
make lint

# Format code
make format

# Run type checking
make mypy
```

### Available Makefile Commands

| Command | Description |
|---------|-------------|
| `make dev` | Install in development mode with all extras |
| `make install` | Install production dependencies only |
| `make test` | Run all tests |
| `make test-unit` | Run unit tests only |
| `make test-integration` | Run integration tests only |
| `make test-cov` | Run tests with coverage report |
| `make lint` | Run ruff linter |
| `make format` | Format code with ruff |
| `make mypy` | Run type checking |
| `make up` | Start Docker Compose services |
| `make down` | Stop Docker Compose services |
| `make logs` | View all Docker logs |
| `make health` | Health check the running API |
| `make migrate` | Run Alembic database migrations |
| `make clean` | Remove build artifacts |

---

## How to Add a New API Endpoint

### 1. Define the request/response schemas

Edit `src/membrain/api/schemas/requests.py`:

```python
class MyNewRequest(BaseModel):
    """POST /api/v1/my-endpoint"""
    some_field: str
    optional_field: int = Field(default=0, ge=0)
```

Edit `src/membrain/api/schemas/responses.py`:

```python
class MyNewResponse(BaseModel):
    """Response for my new endpoint."""
    result: str
    count: int = 0
```

### 2. Create the endpoint handler

Create a new file `src/membrain/api/v1/my_feature.py`:

```python
"""
MemBrain — My Feature Endpoints

POST /api/v1/my-feature — Description
"""
from __future__ import annotations

import structlog
from fastapi import APIRouter, HTTPException

from membrain.api.schemas.requests import MyNewRequest
from membrain.api.schemas.responses import MyNewResponse
from membrain.dependencies import MetadataStoreDep

logger = structlog.get_logger(__name__)
router = APIRouter(tags=["my-feature"])


@router.post("/my-endpoint", response_model=MyNewResponse)
async def my_endpoint(
    body: MyNewRequest,
    metadata_store: MetadataStoreDep,
) -> MyNewResponse:
    """Description of what this endpoint does."""
    logger.info("my_endpoint", some_field=body.some_field)
    # ... implementation ...
    return MyNewResponse(result="done", count=1)
```

### 3. Register the router

Edit `src/membrain/main.py` → `_register_routers()`:

```python
from membrain.api.v1.my_feature import router as my_feature_router
app.include_router(my_feature_router, prefix=f"{prefix}/my-feature")
```

### 4. Add tests

Create `tests/unit/test_my_feature.py`:

```python
import pytest

@pytest.mark.unit
async def test_my_endpoint():
    # ... test implementation ...
    pass
```

---

## How to Add a New Storage Backend

### 1. Define the interface (if not already defined)

All storage backends implement abstract base classes in `src/membrain/storage/base.py`.

### 2. Implement the backend

Create `src/membrain/storage/mystore.py`:

```python
from membrain.storage.base import VectorStore  # or MetadataStore, GraphStore, etc.

class MyStore(VectorStore):
    """My custom vector store implementation."""

    async def upsert(self, point_id: str, vectors: dict, payload: dict) -> None:
        # ... implement ...
        pass

    async def search(self, vector: list[float], top_k: int, **kwargs) -> list:
        # ... implement ...
        pass

    async def delete(self, point_id: str) -> None:
        # ... implement ...
        pass

    async def health_check(self) -> bool:
        # ... implement ...
        pass

    async def close(self) -> None:
        # ... implement ...
        pass
```

### 3. Register in the factory

Edit `src/membrain/dependencies.py` to wire up the new backend.

### 4. Add configuration

Add config model in `src/membrain/config.py` and YAML config in `config/default.yaml`.

### 5. Add tests

Create tests in `tests/unit/` and/or `tests/integration/`.

---

## Testing Strategy

### Test Categories

| Marker | Directory | Description | External Deps |
|--------|-----------|-------------|---------------|
| `@pytest.mark.unit` | `tests/unit/` | Pure logic tests, mocked dependencies | None |
| `@pytest.mark.integration` | `tests/integration/` | End-to-end API tests | Running services |
| `@pytest.mark.performance` | `tests/performance/` | Latency and throughput benchmarks | Running services |
| `@pytest.mark.cli` | `tests/cli/` | CLI command tests | Built CLI binary |

### Running Tests

```bash
# All tests
make test

# Unit tests only (no external services needed)
make test-unit

# Integration tests (requires running services)
make test-integration

# With coverage report
make test-cov

# Specific test file
.venv/bin/pytest tests/unit/test_models.py -v

# Single test
.venv/bin/pytest tests/unit/test_models.py::test_memory_record -v
```

### Writing Tests

- Use `pytest-asyncio` for async tests (configured with `asyncio_mode = "auto"`)
- Use `pytest-mock` for mocking dependencies
- Use `httpx.AsyncClient` for testing FastAPI endpoints
- Mark tests with appropriate markers (`@pytest.mark.unit`, etc.)
- Keep unit tests fast and self-contained — no network or database calls

---

## LLM Provider Setup

MemBrain supports multiple LLM providers through a pluggable adapter system.

### Ollama (Recommended for local development)

```bash
# Install Ollama
curl -fsSL https://ollama.com/install.sh | sh

# Pull a model
ollama pull qwen2.5:7b

# Configure in .env
LLM_PROVIDER=ollama
LLM_BASE_URL=http://localhost:11434
```

### OpenAI-Compatible API

Works with any API that implements the OpenAI chat completions format:

```yaml
# config/default.yaml
llm:
  provider: "openai_compatible"
  openai_compatible:
    base_url: "https://api.example.com/v1"
    api_key: "${LLM_API_KEY}"
    model: "qwen2.5-7b-instruct"
```

### Custom Provider

Implement the `LLMAdapter` abstract base class from `src/membrain/llm/base.py`:

```python
from membrain.llm.base import LLMAdapter, EmbeddingAdapter

class MyLLMAdapter(LLMAdapter):
    async def generate(self, prompt, system_prompt="", temperature=0.3,
                       max_tokens=2048, response_format=None):
        # ... implement ...
        pass

    async def generate_structured(self, prompt, schema, system_prompt="",
                                   temperature=0.1, max_retries=2):
        # ... implement ...
        pass

    async def health_check(self):
        # ... implement ...
        pass
```

Register in `src/membrain/llm/factory.py`.
