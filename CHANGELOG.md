# Changelog

All notable changes to MemBrain will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.0.0] — 2026-05-05

First stable release. Phases 8–10 completed.

### Added

#### Phase 8 — CLI Tool (`membrain`)
- **CLI framework** based on Typer + Rich for terminal output
- `membrain service` — Manage MemBrain services (up, down, status, logs)
- `membrain memory` — CRUD operations on memories (add, get, list, search, forget, export)
- `membrain graph` — Graph inspection (show, neighbors, export)
- `membrain brain` — Brain status and statistics (stats, health, decay, consolidate)
- CLI configuration via `~/.membrain/config.yaml`

#### Phase 9 — Python SDK
- `MemBrainClient` — Async HTTP client wrapping all API endpoints
- `membrain_sdk.models` — Pydantic models for requests and responses
- `membrain_sdk.exceptions` — SDK-specific exception hierarchy
- Installable via `pip install membrain-sdk`

#### Phase 10 — Documentation
- Architecture documentation (`docs/architecture.md`)
- API reference with all 15 endpoints (`docs/api_reference.md`)
- Deployment guide with Docker Compose quickstart (`docs/deployment.md`)
- Development guide with project structure and extension patterns (`docs/development.md`)
- CONTRIBUTING.md, SECURITY.md
- GitHub issue and PR templates

### Changed
- Version bumped to 1.0.0 across all components

---

## [0.3.0] — 2026-05-03

Phases 6–7 completed: multimodal support and security module.

### Added

#### Phase 6 — Multimodal Support
- **Image encoding** via SigLIP (ONNX Runtime) with image description generation
- **Audio encoding** via CLAP (ONNX Runtime) with Whisper speech transcription
- **Video processing** — keyframe extraction + per-frame encoding
- **Multi-modal fusion** — weighted combination of text/visual/audio embeddings
- `POST /api/v1/memories` accepts multipart/form-data with text + images + audio + video
- Degradation strategy — missing modalities gracefully adjust weights
- Media file storage in local filesystem

#### Phase 7 — Security Module
- **AES-256-GCM** transparent data encryption
- Two-tier key hierarchy: Master Key → User Key
- Encryption for `content_text`, `content_media` files, `summary`
- **API key authentication** (`Bearer` token in `Authorization` header)
- `MEMBRAIN_API_KEY` environment variable
- **Privacy manager** — permanent memory deletion with audit logging
- **Data export** — `GET /api/v1/memories/export/{user_id}` (GDPR data portability)
- **Batch forgetting** — `DELETE /api/v1/memories/forget-by-criteria`
- Audit log table for compliance tracking

---

## [0.2.0] — 2026-05-02

Phases 4–5 completed: associations and background workers.

### Added

#### Phase 4 — Association System
- **Association Builder** — real-time association building on memory write
  - Temporal associations (within session, time-decayed)
  - Semantic associations (embedding cosine similarity > 0.7)
  - Entity associations (shared named entities)
- **Association Discovery** — async Celery task scanning new vs. old memories
- **Association Reinforcement** — co-retrieval frequency strengthening
- **Spreading Activation** — Neo4j graph traversal (max 3 hops, decay rate 0.6)
- **Graph Neighborhood API** — `GET /api/v1/memories/{id}/graph`
- Neo4j storage backend for association graph
- Association CRUD API endpoints (`GET`, `PATCH`, `DELETE /api/v1/associations`)
- Association types: temporal, causal, emotional, thematic, entity_shared, scene_shared, sensory, contrastive

#### Phase 5 — Background Workers
- **Celery task queue** with Redis broker
- **Consolidation Engine** — runs daily at 02:00
  - Promotes frequently-accessed memories (access_count ≥ 5)
  - Upgrades to LONG_TERM when consolidation_level ≥ 0.8
  - Identifies archive candidates (low access, 90+ days old)
  - Reinforces associations from retrieval log co-occurrence
- **Decay Engine** — runs daily at 03:00
  - Ebbinghaus-inspired exponential decay
  - Half-life modifiers for emotion, salience, consolidation, access frequency
  - Low-priority flagging (decay_factor < 0.3) and archive candidacy (decay_factor < 0.05)
- **Archive Engine** — runs weekly (Sunday 04:00)
  - Exports archived memories to per-user SQLite files
  - Removes from primary stores (Qdrant + Neo4j + PostgreSQL)
  - Retains index entries in PostgreSQL
  - Supports restoration from archive
- Celery Beat scheduler for periodic tasks

---

## [0.1.0] — 2026-05-01

Phases 1–3 completed: core memory system with retrieval.

### Added

#### Phase 1 — Core Infrastructure
- **FastAPI application** with lifespan management, CORS, structured logging (structlog)
- **Configuration system** — YAML config files + environment variable overrides
- **PostgreSQL storage backend** — memories, associations, retrieval_logs, audit_logs tables
- **Qdrant vector store** — named vectors (text 1024d, visual 768d, audio 512d, fused 1024d)
- **Redis cache** — hot memory cache, session buffer, Celery broker
- **SQLite archive store** — cold storage for archived memories
- **Local file store** — media file storage
- Alembic database migrations
- Docker Compose one-click deployment

#### Phase 2 — Memory Pipeline
- **Modality Encoder** — BGE-M3 text embedding (sentence-transformers/ONNX)
- **Cue Extractor** — LLM-based structured extraction (topics, entities, scene, sensory cues, cause/effect)
- **Emotion Analyzer** — LLM-based emotion profiling (valence, arousal, intensity)
- **Salience Scorer** — rule engine combining emotion, content richness, media presence
- **Multi-modal fusion** — weighted average of modality embeddings → unified 1024d vector
- **LLM Abstraction Layer** — Ollama and OpenAI-compatible adapters

#### Phase 3 — Retrieval Engine
- **Semantic Channel** — Qdrant vector similarity search
- **Cue Channel** — PostgreSQL cue matching (topic overlap, scene similarity, entity match)
- **Emotion Channel** — valence/arousal proximity search
- **Fusion Ranker** — weighted multi-channel score combination
- Memory CRUD API endpoints (POST, GET, LIST, PATCH, DELETE)
- Retrieval API endpoint with multi-channel retrieval
- Health check endpoint with per-backend status
- Admin stats endpoint

### Core Models
- `MemoryRecord` — complete memory data model
- `Association` — graph edge between memories
- `RetrievalQuery`, `ScoredMemory`, `RetrievalResult` — retrieval pipeline models
- `EmotionProfile`, `MemoryCues`, `Entity`, `SensoryCues` — analysis models
- Enums: `SourceType`, `ModalityType`, `MemoryLevel`, `AssociationType`
