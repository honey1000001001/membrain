# MemBrain Architecture

> Technical architecture documentation for the MemBrain associative memory engine.

## Table of Contents

- [System Overview](#system-overview)
- [Component Diagram](#component-diagram)
- [Memory Write Flow](#memory-write-flow)
- [Memory Retrieval Flow](#memory-retrieval-flow)
- [Data Model Summary](#data-model-summary)
- [Storage Layer Architecture](#storage-layer-architecture)

---

## System Overview

MemBrain is a **bio-inspired associative memory microservice** designed to provide AI Agents with human-like long-term memory capabilities. It maps neuroscience concepts to engineering components:

| Brain Mechanism | MemBrain Implementation |
|-----------------|------------------------|
| Hippocampal feature binding | Multi-modal encoding fusion + multi-dimensional cue extraction |
| Pattern completion | Three-channel retrieval + spreading activation |
| Amygdala emotion modulation | Emotion Analyzer + Salience Scorer |
| Sleep consolidation | Background Consolidation Engine |
| Forgetting | Decay Engine + Archive mechanism |
| Synaptic strengthening | Automatic association reinforcement |

### Design Principles

| Principle | Description |
|-----------|-------------|
| **Vendor-agnostic** | All LLM/Embedding calls go through abstract interfaces; any backend is swappable |
| **Module-replaceable** | Each component can be independently swapped (e.g., replace Qdrant with Milvus) |
| **CPU-first** | Default configuration runs on CPU-only hardware; GPU is optional acceleration |
| **Graceful degradation** | System continues operating when optional components are unavailable |
| **Data ownership** | User data is fully user-controlled, supporting export and permanent deletion |
| **Observability** | All operations are logged and metrics are traceable |

### Memory Levels

MemBrain models a four-tier memory lifecycle:

```
┌──────────────────────────────────────────────────────────────┐
│  Level 0: Working Memory (Context Window)                     │  ← LLM context, out of scope
├──────────────────────────────────────────────────────────────┤
│  Level 1: Short-Term Memory (Episodic Buffer)                 │  ← Session temp cache (Redis)
├──────────────────────────────────────────────────────────────┤
│  Level 2: Medium-Term Memory (Active Memories)                │  ← Recent, frequently retrieved
│  Storage: Qdrant + Neo4j + PostgreSQL                         │     Decays over days/months
├──────────────────────────────────────────────────────────────┤
│  Level 3: Long-Term Memory (Consolidated)                     │  ← High importance, consolidated
│  Storage: Same as Level 2, consolidation_level=1.0            │     Decays over years/permanent
├──────────────────────────────────────────────────────────────┤
│  Level 4: Archived Memory                                     │  ← Rarely accessed, cold storage
│  Storage: Compressed SQLite files                             │     Not in normal retrieval
└──────────────────────────────────────────────────────────────┘
```

---

## Component Diagram

```
┌──────────────────────────────────────────────────────────────────┐
│                         External Clients                          │
│  AI Agent ─── Python SDK ─── REST API ─── CLI Tool               │
└───────────────────────────┬──────────────────────────────────────┘
                            │
                            ▼
┌──────────────────────────────────────────────────────────────────┐
│                    API Gateway (FastAPI)                           │
│                                                                   │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────┐    │
│  │ Memory   │  │ Retrieval│  │ Manage   │  │ WebSocket    │    │
│  │ API      │  │ API      │  │ API      │  │ (real-time)  │    │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └──────┬───────┘    │
└───────┼──────────────┼──────────────┼───────────────┼────────────┘
        │              │              │               │
        ▼              ▼              ▼               ▼
┌──────────────────────────────────────────────────────────────────┐
│                       Core Service Layer                          │
│                                                                   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              Memory Pipeline (M1)                         │   │
│  │  Modality Encoder → Cue Extractor → Emotion Analyzer     │   │
│  │  → Salience Scorer → Association Builder                  │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              Retrieval Engine (M2)                        │   │
│  │  Semantic Channel + Cue Channel + Emotion Channel         │   │
│  │  → Spreading Activation → Fusion Ranker                   │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              Association Manager (M3)                     │   │
│  │  Real-time Association Building / Discovery / Reinforce   │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              Background Workers (M4)                      │   │
│  │  Consolidation Engine / Decay Engine / Archive Engine     │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              LLM Abstraction Layer (M5)                   │   │
│  │  Ollama / llama.cpp / OpenAI Compatible / Custom          │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              Security Module (M6)                         │   │
│  │  AES-256-GCM Encryption / API Key Auth / Privacy Manager  │   │
│  └──────────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌──────────────────────────────────────────────────────────────────┐
│                       Storage Layer                               │
│                                                                   │
│  ┌──────────────┐  ┌──────────────┐  ┌────────────────────┐    │
│  │   Qdrant     │  │   Neo4j      │  │   PostgreSQL       │    │
│  │  Vector DB   │  │  Graph DB    │  │  Metadata + Audit  │    │
│  └──────────────┘  └──────────────┘  └────────────────────┘    │
│                                                                   │
│  ┌──────────────┐  ┌──────────────┐  ┌────────────────────┐    │
│  │   Redis      │  │  Local Files │  │  SQLite (Archive)  │    │
│  │  Cache+Queue │  │  Media Files │  │  Cold Storage      │    │
│  └──────────────┘  └──────────────┘  └────────────────────┘    │
└──────────────────────────────────────────────────────────────────┘
```

---

## Memory Write Flow

The write pipeline transforms raw multi-modal input into a structured, indexed memory record:

```
Agent calls write endpoint (POST /api/v1/memories)
    │
    ▼
[1] Input Pre-processing
    ├── Text → Pass through
    ├── Image → SigLIP encoding + visual description generation
    ├── Audio → Whisper transcription + CLAP encoding
    └── Video → Keyframe extraction → per-frame SigLIP + audio CLAP
    │
    ▼
[2] Memory Value Assessment (LLM)
    ├── Not worth → Discard or store in short-term buffer only
    └── Worth → Continue
    │
    ▼
[3] Multi-modal Encoding & Fusion
    ├── Text Embedding (BGE-M3) → 1024d
    ├── Visual Embedding (SigLIP) → 768d
    ├── Audio Embedding (CLAP) → 512d
    └── Weighted fusion → Unified Embedding (1024d)
        Weights: text=0.5, visual=0.3, audio=0.2
    │
    ▼
[4] Cue Extraction (LLM structured output)
    ├── Topic tags (5-10)
    ├── Entity recognition (person/place/org)
    ├── Scene description
    ├── Sensory cues (visual/auditory/olfactory inference)
    └── Cause-effect relationships
    │
    ▼
[5] Emotion Analysis (LLM)
    ├── Primary + secondary emotion
    └── valence / arousal / intensity
    │
    ▼
[6] Salience Assessment (Rule engine)
    └── Combines: emotion intensity + content uniqueness + media richness
    │
    ▼
[7] Storage Write
    ├── Qdrant: Store embedding + payload metadata
    ├── Neo4j: Create Memory node in graph
    ├── PostgreSQL: Store complete record
    └── Local filesystem: Store original media files
    │
    ▼
[8] Association Building
    ├── Synchronous: Temporal + semantic + entity associations
    └── Async (background): Emotional + scene + causal associations
    │
    ▼
[9] Return Response: memory_id + encoding status
```

### Performance Targets

| Stage | Target Latency |
|-------|---------------|
| Text encoding | < 200ms (CPU) |
| Image encoding | < 1s (CPU, ONNX) |
| Audio encoding | < 2s (CPU, 30s audio) |
| Speech transcription | < 3x real-time (CPU, faster-whisper) |
| Cue extraction (LLM) | < 3s (local 7B model) |
| Salience scoring | < 10ms (pure computation) |
| Total write latency | < 5s (text only), < 10s (multimodal) |

---

## Memory Retrieval Flow

The retrieval engine uses a three-channel parallel approach with spreading activation:

```
Agent calls retrieval endpoint (POST /api/v1/memories/retrieve)
    │
    ▼
[1] Query Pre-processing
    ├── Extract cues from current input (same as write step 4)
    ├── Analyze current emotional state
    └── Generate query embedding
    │
    ▼
[2] Three-Channel Parallel Retrieval
    ├── Channel A (Semantic): Qdrant vector similarity → Top-10
    ├── Channel B (Cue): PostgreSQL/Neo4j cue matching → Top-10
    └── Channel C (Emotion): Emotion space proximity → Top-5
    │
    ▼
[3] Spreading Activation
    ├── Use three-channel candidates as seed nodes
    ├── Traverse Neo4j association edges (max 3 hops)
    └── Decay coefficient: strength × 0.6^depth
    │
    ▼
[4] Candidate Merge + Dedup
    └── Merge scores when same memory is hit by multiple channels
    │
    ▼
[5] Fusion Ranking
    ├── score = α·semantic + β·cue + γ·emotion
    │         + δ·salience + ε·recency + ζ·access
    ├── Default weights: semantic=0.25, cue=0.25, emotion=0.20,
    │                    salience=0.15, recency=0.10, access=0.05
    └── Return Top-K (default K=5)
    │
    ▼
[6] Context Assembly
    ├── Format Top-K memories as structured text
    └── Include: summary, timestamp, emotion tags, associated cues, retrieval path
    │
    ▼
[7] Log Retrieval (for consolidation engine association reinforcement)
    │
    ▼
[8] Return Results
```

### Retrieval Channel Details

| Channel | Data Source | Matching Method | Target Latency |
|---------|-----------|-----------------|----------------|
| Semantic | Qdrant (fused vector) | Cosine similarity | < 50ms |
| Cue | PostgreSQL + Neo4j | Topic overlap + scene similarity (pg_trgm) + entity match | < 100ms |
| Emotion | PostgreSQL | Valence/arousal Euclidean distance | < 50ms |
| Spreading | Neo4j | Graph traversal with decay | < 200ms |
| Fusion Ranker | In-memory | Weighted score combination | < 20ms |

---

## Data Model Summary

### Core Models

**MemoryRecord** — The central data model:

| Field Group | Fields |
|-------------|--------|
| Identity | `memory_id` (UUID), `user_id`, `created_at`, `updated_at` |
| Source | `source_type` (conversation/observation/reflection/user_input/external), `modality_type` (text/image/audio/video/multimodal) |
| Content | `content_text`, `content_media[]`, `summary` |
| Embeddings | `EmbeddingSet` — text (1024d), visual (768d), audio (512d), fused (1024d) |
| Cues | `MemoryCues` — topics, entities, scene, sensory cues, emotion_tags, cause/effect |
| Emotion | `EmotionProfile` — primary/secondary emotion, valence, arousal, intensity |
| Lifecycle | `salience`, `memory_level`, `consolidation_level`, `access_count`, `decay_factor` |
| Context | `conversation_id`, `turn_index` |
| Security | `is_encrypted`, `encryption_key_id` |

**Association** — Graph edges between memories:

| Field | Description |
|-------|-------------|
| `association_id` | UUID primary key |
| `source_memory_id` / `target_memory_id` | Connected memory UUIDs |
| `association_type` | temporal / causal / emotional / thematic / entity_shared / scene_shared / sensory / contrastive |
| `strength` | 0.0–1.0, reinforced over time |
| `shared_cues` | List of cues that connect the memories |

**RetrievalQuery / ScoredMemory / RetrievalResult** — Retrieval pipeline models supporting multi-channel scoring with per-channel breakdown.

### Enums

- **SourceType**: conversation, observation, reflection, user_input, external
- **ModalityType**: text, image, audio, video, multimodal
- **MemoryLevel**: short_term, medium_term, long_term, archived
- **AssociationType**: temporal, causal, emotional, thematic, entity_shared, scene_shared, sensory, contrastive

---

## Storage Layer Architecture

MemBrain uses a polyglot persistence approach where each storage backend serves a specialized purpose:

### Storage Backend Summary

| Backend | Purpose | Data Stored |
|---------|---------|-------------|
| **PostgreSQL** | Metadata store, source of truth | Full memory records, associations, retrieval logs, audit logs |
| **Qdrant** | Vector store | Embeddings (text/visual/audio/fused) with payload metadata |
| **Neo4j** | Graph store | Memory nodes + ASSOCIATED edges for spreading activation |
| **Redis** | Cache + message broker | Hot memory cache, session buffer, Celery task queue |
| **SQLite** | Archive store | Cold/archived memories as compressed per-user database files |
| **Local FS** | Media file store | Original uploaded media files (images, audio, video) |

### PostgreSQL Schema

Four primary tables:

- **memories** — Core memory records with GIN indexes on `topics` and `emotion_tags`
- **associations** — Association edges with unique constraint on (source, target, type)
- **retrieval_logs** — Query-result pairs for consolidation engine analysis
- **audit_logs** — Security and compliance audit trail

### Qdrant Collection

Single collection `membrain_memories` with **named vectors**:
- `text`: 1024d (BGE-M3)
- `visual`: 768d (SigLIP)
- `audio`: 512d (CLAP)
- `fused`: 1024d (weighted combination)

Payload schema includes `user_id`, `created_at`, `salience`, `memory_level`, `emotion_primary`, `topics` for metadata filtering.

### Neo4j Graph Model

- **Memory nodes**: Lightweight — `memory_id`, `user_id`, `salience`, `emotion_primary`, `summary`, `topics`, `consolidation_level`, `decay_factor`
- **ASSOCIATED edges**: `type`, `strength`, `shared_cues`, `description`, `reinforcement_count`

### Encryption

AES-256-GCM transparent encryption with a two-tier key hierarchy:

```
Master Key (environment variable: MEMBRAIN_MASTER_KEY)
    └── User Key (encrypted with Master Key, stored in users table)
```

Encrypted fields: `content_text`, `content_media` files, `summary`
Plaintext fields (needed for retrieval): `embeddings`, `cues`, `emotion`, metadata
