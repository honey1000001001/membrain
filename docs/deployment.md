# MemBrain Deployment Guide

> How to deploy and configure MemBrain in development and production environments.

---

## Table of Contents

- [Docker Compose Quickstart](#docker-compose-quickstart)
- [Configuration](#configuration)
- [Hardware Requirements](#hardware-requirements)
- [Security Setup](#security-setup)

---

## Docker Compose Quickstart

### Prerequisites

- Docker ≥ 24.0
- Docker Compose ≥ 2.20
- At least 8 GB RAM (16 GB recommended for LLM inference)

### Step-by-step

```bash
# 1. Clone the repository
git clone https://github.com/honey1000001001/membrain.git
cd membrain

# 2. Copy and edit environment variables
cp .env.example .env
# Edit .env with your database passwords, LLM config, and API keys

# 3. Start all services
docker compose up -d

# 4. Wait for health check
curl http://localhost:8000/api/v1/health

# 5. Create your first memory
curl -X POST http://localhost:8000/api/v1/memories \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello MemBrain!", "user_id": "default"}'
```

### Services Started

| Service | Port | Description |
|---------|------|-------------|
| `api` | 8000 | FastAPI application |
| `worker` | — | Celery background worker (consolidation, decay, archive) |
| `beat` | — | Celery beat scheduler |
| `postgres` | 5432 | PostgreSQL 16 metadata store |
| `redis` | 6379 | Redis 7 cache + Celery broker |
| `qdrant` | 6333, 6334 | Qdrant 1.8 vector database |
| `neo4j` | 7474, 7687 | Neo4j 5.15 Community graph database |

### Useful Commands

```bash
# View logs
docker compose logs -f api
docker compose logs -f worker

# Stop all services
docker compose down

# Stop and remove data volumes
docker compose down -v

# Rebuild after code changes
docker compose build
docker compose up -d
```

---

## Configuration

MemBrain uses a layered configuration system:

**Priority (highest to lowest):**
1. Environment variables
2. Profile YAML (e.g., `config/gpu.yaml`)
3. Default YAML (`config/default.yaml`)

### YAML Configuration

Configuration files live in the `config/` directory:

- `config/default.yaml` — Base configuration
- `config/cpu.yaml` — CPU-optimized settings
- `config/gpu.yaml` — GPU-accelerated settings

Example `config/default.yaml`:

```yaml
llm:
  provider: "ollama"  # ollama | llamacpp | openai_compatible | vllm
  ollama:
    base_url: "http://localhost:11434"
    model: "qwen2.5:7b"
    timeout: 30
  openai_compatible:
    base_url: "https://api.example.com/v1"
    api_key: "${LLM_API_KEY}"
    model: "qwen2.5-7b-instruct"

embedding:
  text:
    provider: "local"
    model: "BAAI/bge-m3"
    device: "cpu"       # cpu | cuda | mps
    dimension: 1024
  image:
    provider: "local"
    model: "google/siglip-so400m-patch14-384"
    device: "cpu"
    dimension: 768
  audio:
    provider: "local"
    model: "laion/larger_clap_music_and_speech"
    device: "cpu"
    dimension: 512

retrieval:
  default_top_k: 5
  max_top_k: 50
  spreading_max_depth: 3
  spreading_decay_rate: 0.6
  spreading_activation_threshold: 0.1
  weights:
    semantic: 0.25
    cue: 0.25
    emotion: 0.20
    salience: 0.15
    recency: 0.10
    access: 0.05

association:
  temporal_window_minutes: 60
  semantic_similarity_threshold: 0.7
  max_semantic_links: 10
  discovery_similarity_threshold: 0.65

consolidation:
  schedule_hour: 2        # 02:00 daily
  promotion_threshold: 5  # access count

decay:
  schedule_hour: 3        # 03:00 daily
  base_half_life_days: 365
  high_emotion_multiplier: 3.0
  high_salience_multiplier: 2.0

security:
  encryption_algorithm: "AES-256-GCM"
```

### Environment Variables

All environment variables are prefixed with `MEMBRAIN_` (except database/service vars).

| Variable | Config Path | Default | Description |
|----------|------------|---------|-------------|
| **PostgreSQL** | | | |
| `POSTGRES_HOST` | `storage.postgres.host` | `localhost` | PostgreSQL hostname |
| `POSTGRES_PORT` | `storage.postgres.port` | `5432` | PostgreSQL port |
| `POSTGRES_DB` | `storage.postgres.db` | `membrain` | Database name |
| `POSTGRES_USER` | `storage.postgres.user` | `membrain` | Database user |
| `POSTGRES_PASSWORD` | `storage.postgres.password` | — | Database password |
| **Redis** | | | |
| `REDIS_HOST` | `storage.redis.host` | `localhost` | Redis hostname |
| `REDIS_PORT` | `storage.redis.port` | `6379` | Redis port |
| `REDIS_PASSWORD` | `storage.redis.password` | — | Redis password |
| **Qdrant** | | | |
| `QDRANT_HOST` | `storage.qdrant.host` | `localhost` | Qdrant hostname |
| `QDRANT_PORT` | `storage.qdrant.port` | `6333` | Qdrant HTTP port |
| **Neo4j** | | | |
| `NEO4J_URI` | `storage.neo4j.uri` | `bolt://localhost:7687` | Neo4j URI |
| `NEO4J_USER` | `storage.neo4j.user` | `neo4j` | Neo4j user |
| `NEO4J_PASSWORD` | `storage.neo4j.password` | — | Neo4j password |
| **LLM** | | | |
| `LLM_PROVIDER` | `llm.provider` | `ollama` | LLM provider |
| `LLM_BASE_URL` | `llm.openai_compatible.base_url` | — | LLM API base URL |
| `LLM_MODEL` | `llm.openai_compatible.model` | — | LLM model name |
| `LLM_API_KEY` | `llm.openai_compatible.api_key` | — | LLM API key |
| **Application** | | | |
| `MEMBRAIN_MASTER_KEY` | `app.master_key` | `change-me-in-production` | Encryption master key |
| `MEMBRAIN_API_KEY` | `app.api_key` | `""` | API authentication key |
| `MEMBRAIN_ENV` | `app.env` | `development` | Environment name |
| `MEMBRAIN_LOG_LEVEL` | `app.log_level` | `info` | Log level |
| `MEMBRAIN_HOST` | `app.host` | `0.0.0.0` | Server bind address |
| `MEMBRAIN_PORT` | `app.port` | `8000` | Server port |

---

## Hardware Requirements

### Minimum (CPU-only, development)

| Resource | Requirement |
|----------|-------------|
| CPU | 4 cores |
| RAM | 8 GB |
| Disk | 20 GB SSD |
| OS | Linux (Ubuntu 22.04+), macOS 13+, Windows (WSL2) |
| Python | 3.11+ |

### Recommended (CPU, production)

| Resource | Requirement |
|----------|-------------|
| CPU | 8+ cores |
| RAM | 16 GB |
| Disk | 100 GB SSD |
| Network | Stable connection to storage services |

### GPU-accelerated (optional)

| Resource | Requirement |
|----------|-------------|
| GPU | NVIDIA with 8+ GB VRAM (e.g., RTX 3060) |
| CUDA | 12.0+ |
| RAM | 16 GB |
| Disk | 100 GB SSD |

GPU acceleration speeds up:
- Embedding generation (BGE-M3, SigLIP, CLAP)
- Speech transcription (Whisper via faster-whisper)
- Image description (LLaVA)

To enable GPU:

```bash
# Use the GPU docker compose profile
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
```

Or in config:

```yaml
embedding:
  text:
    device: "cuda"
  image:
    device: "cuda"
  audio:
    device: "cuda"
```

---

## Security Setup

### Master Key

The master key encrypts user-level encryption keys. **Change it before deploying to production.**

```bash
# Generate a random key
openssl rand -hex 32

# Set in .env
MEMBRAIN_MASTER_KEY=<your-generated-key>
```

### API Key

Set an API key to enable Bearer token authentication on all endpoints:

```bash
# Generate a random key
openssl rand -hex 32

# Set in .env
MEMBRAIN_API_KEY=<your-generated-key>
```

When set, all API requests must include:

```
Authorization: Bearer <your-api-key>
```

When `MEMBRAIN_API_KEY` is empty, authentication is **disabled** (development mode).

### Production Security Checklist

- [ ] Set strong `MEMBRAIN_MASTER_KEY` (32+ random bytes)
- [ ] Set `MEMBRAIN_API_KEY` to enable authentication
- [ ] Use unique, strong passwords for PostgreSQL, Redis, Neo4j
- [ ] Restrict CORS origins in `main.py` (replace `["*"]`)
- [ ] Run services behind a reverse proxy with TLS termination
- [ ] Restrict database ports to internal network only
- [ ] Set `MEMBRAIN_ENV=production` for JSON log output
- [ ] Set `MEMBRAIN_LOG_LEVEL=warning` to reduce log verbosity
