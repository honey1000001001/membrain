<p align="center">
  <img src="docs/images/banner.png" width="600px" alt="MemBrain — Associative Memory Engine for AI Agents">
</p>

<h1 align="center">MemBrain</h1>

<p align="center">
  <strong>为 AI Agent 构建类人脑的关联记忆系统</strong><br>
  <em>Associative Memory Engine for AI Agents</em>
</p>

<p align="center">
  <a href="https://github.com/honey1000001001/membrain/blob/main/LICENSE">
    <img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License">
  </a>
  <a href="https://www.python.org/downloads/">
    <img src="https://img.shields.io/badge/python-3.11+-blue.svg" alt="Python 3.11+">
  </a>
  <a href="https://github.com/honey1000001001/membrain">
    <img src="https://img.shields.io/github/stars/honey1000001001/membrain?style=social" alt="GitHub Stars">
  </a>
  <a href="https://github.com/honey1000001001/membrain/actions">
    <img src="https://github.com/honey1000001001/membrain/actions/workflows/ci.yml/badge.svg" alt="CI">
  </a>
</p>

<p align="center">
  <a href="#-quick-start">Quick Start</a> ·
  <a href="#-features">Features</a> ·
  <a href="#-architecture">Architecture</a> ·
  <a href="docs/api_reference.md">API Docs</a> ·
  <a href="docs/deployment.md">Deployment</a>
</p>

---

## 🧠 What is MemBrain?

Current AI agents lose context the moment a conversation ends. They can't recall that you prefer dark mode, that your dog's name is Luna, or that you were stressed about a job interview last week.

**MemBrain changes that.** It's a standalone memory microservice that gives AI agents a human-like long-term memory system — complete with associative recall, emotional encoding, forgetting curves, and multimodal understanding.

```python
from membrain_sdk import MemBrainClient

client = MemBrainClient("http://localhost:8000")

# Store a memory
await client.remember(text="I adopted a golden retriever named Luna today. She loves belly rubs.")

# Later... recall with a vague cue
memories = await client.recall(query="your pet")
# → "I adopted a golden retriever named Luna today. She loves belly rubs."
```

> **One line of code.** MemBrain handles the rest: cue extraction, emotion analysis, embedding, association, consolidation, and forgetting — all automatically.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| **🔗 Associative Recall** | "Smell coffee → remember that café conversation" — memories connect through multi-dimensional cues |
| **🔍 3-Channel Retrieval** | Semantic + cue-based + emotional search, fused with spreading activation |
| **🎭 Emotion-Aware** | Emotional memories get priority encoding and slower decay |
| **🧠 Consolidation** | Memories strengthen through repeated access, like sleep consolidation in the brain |
| **🗑️ Forgetting** | Ebbinghaus forgetting curve — unimportant memories naturally fade |
| **🖼️ Multimodal** | Images, audio, video — describe and recall across modalities via LLM API |
| **🔒 Encrypted** | AES-256-GCM transparent encryption, API key auth, full privacy controls |
| **🔌 LLM Agnostic** | Swap between Ollama, OpenAI, MiMo, or any compatible API |
| **🖥️ CLI + SDK** | Python SDK (async + sync), Typer CLI with Rich output |

---

## 🚀 Quick Start

### Option 1: One-Line Install

```bash
curl -fsSL https://raw.githubusercontent.com/honey1000001001/membrain/main/scripts/install.sh | bash
```

### Option 2: Docker Compose

```bash
git clone https://github.com/honey1000001001/membrain.git
cd membrain
cp .env.example .env
# Edit .env — set LLM_API_KEY at minimum
docker compose up -d

# Verify
curl http://localhost:8000/api/v1/health
```

### Option 3: Manual Setup

```bash
git clone https://github.com/honey1000001001/membrain.git
cd membrain
python -m venv .venv && source .venv/bin/activate
pip install -e ".[cli,dev]"
cp .env.example .env  # Edit .env
make up               # Start infra (Docker)
make test             # Run tests
```

---

## 💡 Usage

### Python SDK

```python
from membrain_sdk import MemBrainClient
import asyncio

async def main():
    client = MemBrainClient("http://localhost:8000")

    # Store memories
    await client.remember(text="今天下雨了，在咖啡馆想起大学时光", source_type="conversation")
    await client.remember(text="我最喜欢拿铁咖啡，不加糖")

    # Semantic search
    results = await client.recall(query="下雨天的回忆", top_k=5)
    for r in results:
        print(f"[{r['final_score']:.2f}] {r['memory']['summary']}")

    # Associative recall — "smell coffee" triggers café memories
    chain = await client.associate(trigger="咖啡味道", max_depth=3)
    for node in chain:
        print(f"  {'  ' * node['depth']}→ [{node['activation']:.2f}] {node['summary']}")

    # Forget
    await client.forget(memory_id="...")

    # Export all your data
    data = await client.export(user_id="default")

asyncio.run(main())
```

### CLI

```bash
# Service management
membrain service health
membrain service status

# Memory operations
membrain memory add "今天下雨了，在咖啡馆想起大学时光"
membrain memory search "下雨天" --top-k 5
membrain memory associate "咖啡味道"
membrain memory list --user default
membrain memory get <memory_id>
membrain memory forget <memory_id> --yes
membrain memory export default --output backup.json

# System
membrain brain stats
membrain graph show <memory_id>
```

### REST API

```bash
# Write a memory
curl -X POST http://localhost:8000/api/v1/memories \
  -F "text=今天下雨了，在咖啡馆想起大学时光" \
  -F "source_type=conversation"

# Retrieve memories
curl -X POST http://localhost:8000/api/v1/memories/retrieve \
  -H "Content-Type: application/json" \
  -d '{"text": "看到一张下雨的照片", "top_k": 3}'

# Associative recall
curl -X POST http://localhost:8000/api/v1/memories/associate \
  -H "Content-Type: application/json" \
  -d '{"trigger": "咖啡味道", "max_depth": 3}'
```

Full API docs: **http://localhost:8000/docs** (OpenAPI / Swagger UI)

---

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                      External Callers                             │
│  AI Agent ─── Python SDK ─── REST API ─── CLI ─── Web UI        │
└───────────────────────────┬──────────────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────────────┐
│                    FastAPI Gateway                                │
│  Memory API / Retrieval API / Admin API / WebSocket              │
└───────────────────────────┬──────────────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────────────┐
│                      Core Services                                │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              Memory Pipeline                              │   │
│  │  Modality Encoder → Cue Extractor → Emotion Analyzer     │   │
│  │  → Salience Scorer → Association Builder                  │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              Retrieval Engine                             │   │
│  │  Semantic + Cue + Emotion → Spreading Activation          │   │
│  │  → Fusion Ranker                                          │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              Background Workers (Celery)                  │   │
│  │  Consolidation / Decay / Archive / Association Discovery  │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              LLM Abstraction Layer                        │   │
│  │  Ollama / OpenAI Compatible / MiMo / Custom               │   │
│  └──────────────────────────────────────────────────────────┘   │
└───────────────────────────┬──────────────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────────────┐
│                      Storage Layer                                │
│  Qdrant (vectors) │ Neo4j (graph) │ PostgreSQL (metadata)        │
│  Redis (cache)    │ SQLite (archive) │ Local Files (media)       │
└──────────────────────────────────────────────────────────────────┘
```

**Design Philosophy:** Every memory system component maps to a biological mechanism:

| Brain Mechanism | MemBrain Component |
|---|---|
| Hippocampal feature binding | Multi-modal encoding + multi-dimensional cue extraction |
| Pattern completion | 3-channel retrieval + spreading activation |
| Amygdala emotional modulation | Emotion Analyzer + Salience Scorer |
| Sleep consolidation | Consolidation Engine (Celery background worker) |
| Forgetting curve | Decay Engine with emotion/salience-adjusted half-life |
| Synaptic strengthening | Association strength auto-reinforcement |

---

## 🧪 How It Works

### Memory Write Flow

```
Agent calls POST /memories
    │
    ▼
[1] Input preprocessing (text / image / audio / video)
    │
    ▼
[2] LLM: Memory value judgment — is this worth remembering?
    │
    ▼
[3] Multi-modal encoding (BGE-M3 / SigLIP / CLAP)
    │
    ▼
[4] LLM: Cue extraction (topics, entities, scene, sensory, emotion)
    │
    ▼
[5] LLM: Emotion analysis (primary, valence, arousal, intensity)
    │
    ▼
[6] Rule engine: Salience scoring
    │
    ▼
[7] Write to Qdrant + Neo4j + PostgreSQL + Redis
    │
    ▼
[8] Build associations (temporal + semantic + entity)
    │
    ▼
[9] Return: memory_id + metadata
```

### Memory Retrieval Flow

```
Agent calls POST /memories/retrieve
    │
    ▼
[1] Encode query → extract query cues → analyze query emotion
    │
    ▼
[2] Three parallel channels:
    ├── Semantic:  Qdrant vector similarity → Top-10
    ├── Cue:       PostgreSQL topic/entity/scene overlap → Top-10
    └── Emotion:   Valence/arousal proximity → Top-5
    │
    ▼
[3] Spreading activation (Neo4j, max 3 hops, decay 0.6^depth)
    │
    ▼
[4] Merge + dedup candidates
    │
    ▼
[5] Fusion ranking: α·semantic + β·cue + γ·emotion
                      + δ·salience + ε·recency + ζ·access
    │
    ▼
[6] Return Top-K results with retrieval paths
```

---

## 🔧 Configuration

MemBrain is configured via `config/default.yaml` + environment variables.

### Minimal `.env`

```bash
# LLM (required)
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=https://your-api-endpoint/v1
LLM_MODEL=mimo-v2.5
LLM_API_KEY=your-api-key

# Security (auto-generated by install script)
MEMBRAIN_MASTER_KEY=change-me-in-production

# Database (auto-generated for Docker, or set manually)
POSTGRES_PASSWORD=change-me
REDIS_PASSWORD=change-me
NEO4J_PASSWORD=change-me
```

### LLM Providers

| Provider | Config |
|----------|--------|
| **MiMo (Xiaomi)** | `provider: openai_compatible` + MiMo API key |
| **Ollama (local)** | `provider: ollama` + `base_url: http://localhost:11434` |
| **OpenAI** | `provider: openai_compatible` + OpenAI API key |
| **Custom** | Any OpenAI-compatible endpoint |

See [docs/deployment.md](docs/deployment.md) for full configuration reference.

---

## 📦 Project Structure

```
membrain/
├── src/membrain/              # Core service
│   ├── api/v1/                # REST endpoints (15 endpoints)
│   ├── core/
│   │   ├── pipeline/          # Memory pipeline (encoder, cues, emotion, salience, fusion)
│   │   ├── retrieval/         # Retrieval engine (semantic, cue, emotion, ranker)
│   │   └── association/       # Association manager (builder, discovery, reinforcement)
│   ├── llm/                   # LLM abstraction (Ollama, OpenAI, MiMo adapters)
│   ├── storage/               # Storage layer (PostgreSQL, Qdrant, Neo4j, Redis, SQLite)
│   ├── workers/               # Celery workers (consolidation, decay, archive)
│   ├── security/              # Encryption, auth, privacy
│   ├── cli/                   # CLI (Typer + Rich)
│   └── models/                # Pydantic data models
├── sdk/membrain_sdk/          # Python SDK
├── config/                    # YAML configuration
├── tests/                     # 285 tests
├── docs/                      # Documentation
├── docker-compose.yml         # One-click deployment
└── scripts/install.sh         # One-line installer
```

---

## 📊 API Overview

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/health` | GET | Health check |
| `/api/v1/memories` | POST | Store a memory |
| `/api/v1/memories` | GET | List memories |
| `/api/v1/memories/{id}` | GET | Get memory detail |
| `/api/v1/memories/{id}` | PATCH | Update memory |
| `/api/v1/memories/{id}/forget` | DELETE | Forget (permanently delete) |
| `/api/v1/memories/forget-by-criteria` | DELETE | Batch forget |
| `/api/v1/memories/retrieve` | POST | Multi-channel retrieval |
| `/api/v1/memories/associate` | POST | Create association |
| `/api/v1/memories/export/{user}` | GET | Export user data |
| `/api/v1/associations` | GET | List associations |
| `/api/v1/memories/{id}/graph` | GET | Graph neighborhood |
| `/api/v1/stats` | GET | System statistics |

Full reference: [docs/api_reference.md](docs/api_reference.md)

---

## 🛡️ Security

- **AES-256-GCM** transparent encryption for memory content
- **API Key** authentication (Bearer token)
- **Privacy controls** — forget individual memories or batch by criteria
- **Data export** — full JSON export of all user data
- **Audit logging** — all data operations recorded

See [SECURITY.md](SECURITY.md) for vulnerability reporting.

---

## 🧪 Testing

```bash
# Run all tests (285 tests)
make test

# Run unit tests only
make test-unit

# With coverage
make test-cov
```

---

## 🤝 Contributing

We welcome contributions! See [CONTRIBUTING.md](CONTRIBUTING.md) for:

- Development setup
- Code style (Ruff)
- Testing guidelines
- PR process

---

## 📋 Roadmap

- [x] Phase 1-3: Core memory + retrieval engine
- [x] Phase 4-5: Association network + background workers
- [x] Phase 6: Multimodal (image/audio/video via API)
- [x] Phase 7: Security & privacy
- [x] Phase 8: CLI + Python SDK
- [ ] Web dashboard (Vue.js admin UI)
- [ ] Multi-user / multi-tenant support
- [ ] Graph database alternative (NetworkX for lightweight deployments)
- [ ] Plugin system for custom cue extractors
- [ ] LangChain / LlamaIndex integration

---

## 🙏 Acknowledgments

MemBrain's design is inspired by neuroscience research on human memory:

- **Hippocampal memory encoding** — binding multi-sensory features into unified memory traces
- **Amygdala emotional modulation** — emotional events get priority encoding
- **Ebbinghaus forgetting curve** — memories decay without reinforcement
- **Spreading Activation Theory** — cue-based associative recall through memory networks
- **Sleep consolidation** — strengthening important memories during downtime

---

## 📄 License

[Apache License 2.0](LICENSE) — free for commercial and personal use.

---

<p align="center">
  <strong>Built with 🧠 by <a href="https://github.com/honey1000001001">lele0120</a></strong>
</p>
