# MemBrain API Reference

> Complete REST API reference for the MemBrain associative memory engine.

Base URL: `http://localhost:8000/api/v1`

Interactive API docs are available at:
- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`
- **OpenAPI JSON**: `http://localhost:8000/openapi.json`

---

## Table of Contents

- [Authentication](#authentication)
- [Endpoints](#endpoints)
  - [Health](#health)
  - [Memory CRUD](#memory-crud)
  - [Retrieval](#retrieval)
  - [Associations](#associations)
  - [Admin](#admin)
- [Error Codes](#error-codes)
- [Examples](#examples)

---

## Authentication

MemBrain uses **Bearer token** authentication via the `Authorization` header.

```
Authorization: Bearer <your-api-key>
```

- Set the `MEMBRAIN_API_KEY` environment variable to enable authentication.
- If `MEMBRAIN_API_KEY` is empty or unset, authentication is **disabled** (development mode).
- All endpoints (except health check) require a valid API key when authentication is enabled.

### Authentication Error Response

```json
{
  "detail": "Missing Authorization header"
}
```

```json
{
  "detail": "Invalid API key"
}
```

---

## Endpoints

### Health

#### `GET /api/v1/health`

Check the health status of all storage backends.

**Authentication:** Not required

**Response 200:**

```json
{
  "status": "healthy",
  "version": "1.0.0",
  "components": {
    "postgres": {
      "status": "ok",
      "latency_ms": 2.34
    },
    "redis": {
      "status": "ok",
      "latency_ms": 1.12
    },
    "qdrant": {
      "status": "ok",
      "latency_ms": 3.45
    },
    "neo4j": {
      "status": "ok",
      "latency_ms": 5.67
    }
  }
}
```

If any component is unhealthy, overall status is `"unhealthy"` and individual components report `"error"` status with a message.

---

### Memory CRUD

#### `POST /api/v1/memories`

Create a new memory. Runs the full pipeline: embedding generation, LLM enrichment (cue extraction + emotion analysis), storage persistence, and association building.

**Authentication:** Required

**Request (multipart/form-data):**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `text` | string | Yes | The memory text content |
| `source_type` | string | No | One of: `conversation`, `observation`, `reflection`, `user_input`, `external`. Default: `conversation` |
| `user_id` | string | No | User ID. Default: `default` |
| `conversation_id` | string | No | Conversation ID for grouping |
| `turn_index` | integer | No | Turn index within conversation |

**Response 201:**

```json
{
  "memory_id": "550e8400-e29b-41d4-a716-446655440000",
  "summary": "User shared a nostalgic experience at a rainy café",
  "salience": 0.75,
  "emotion": {
    "primary": "nostalgia",
    "secondary": "calm",
    "valence": 0.1,
    "arousal": 0.3,
    "intensity": 0.7
  },
  "message": "Memory created successfully"
}
```

---

#### `GET /api/v1/memories/{memory_id}`

Get a single memory by ID.

**Authentication:** Required

**Path Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `memory_id` | UUID | The memory's unique identifier |

**Response 200:**

```json
{
  "memory_id": "550e8400-e29b-41d4-a716-446655440000",
  "user_id": "default",
  "created_at": "2026-05-01T10:30:00Z",
  "updated_at": "2026-05-01T10:30:00Z",
  "source_type": "conversation",
  "modality_type": "text",
  "content_text": "今天下雨了，一个人在咖啡馆想起大学时光",
  "summary": "User shared a nostalgic experience at a rainy café",
  "cues": {
    "topics": ["rain", "café", "university", "nostalgia"],
    "entities": [
      {"name": "café", "entity_type": "location", "confidence": 0.9}
    ],
    "scene": "Rainy day alone in a café",
    "sensory": {
      "visual": ["rain through window", "warm interior"],
      "auditory": ["rain sounds"],
      "olfactory": ["coffee aroma"]
    },
    "emotion_tags": ["nostalgia", "solitude"]
  },
  "emotion": {
    "primary": "nostalgia",
    "valence": 0.1,
    "arousal": 0.3,
    "intensity": 0.7
  },
  "salience": 0.75,
  "memory_level": "medium_term",
  "consolidation_level": 0.0,
  "access_count": 1,
  "last_accessed_at": null,
  "decay_factor": 1.0,
  "conversation_id": "conv_001",
  "turn_index": 3,
  "is_encrypted": false
}
```

**Response 404:**

```json
{
  "detail": "Memory 550e8400-e29b-41d4-a716-446655440000 not found"
}
```

---

#### `GET /api/v1/memories`

List memories with pagination.

**Authentication:** Required

**Query Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `user_id` | string | `default` | Filter by user ID |
| `page` | integer | `1` | Page number (≥ 1) |
| `page_size` | integer | `20` | Items per page (1–100) |
| `sort_by` | string | `created_at` | Sort field |
| `order` | string | `desc` | Sort order: `asc` or `desc` |

**Response 200:**

```json
{
  "items": [
    { "...": "MemoryResponse object" },
    { "...": "MemoryResponse object" }
  ],
  "pagination": {
    "page": 1,
    "page_size": 20,
    "total": 156,
    "total_pages": 8
  }
}
```

---

#### `PATCH /api/v1/memories/{memory_id}`

Update an existing memory. If `content_text` changes, embeddings are regenerated and the vector store is updated.

**Authentication:** Required

**Path Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `memory_id` | UUID | The memory's unique identifier |

**Request Body (JSON):**

```json
{
  "summary": "Updated summary text",
  "salience": 0.9,
  "topics": ["updated", "topics"]
}
```

All fields are optional. Only provided fields are updated.

**Response 200:**

```json
{
  "memory": { "...": "Updated MemoryResponse object" },
  "message": "Memory updated successfully"
}
```

**Response 404:**

```json
{
  "detail": "Memory 550e8400-e29b-41d4-a716-446655440000 not found"
}
```

**Response 400:**

```json
{
  "detail": "No fields to update"
}
```

---

#### `DELETE /api/v1/memories/{memory_id}/forget`

Permanently forget (delete) a memory and all associated data. Removes from PostgreSQL, Qdrant, Neo4j, media files, and archive stores. Writes an audit log entry.

**Authentication:** Required

**Path Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `memory_id` | UUID | The memory's unique identifier |

**Query Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `user_id` | string | `default` | User ID for scoping |

**Response 200:**

```json
{
  "memory_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "forgotten",
  "removed_associations": 5
}
```

---

#### `DELETE /api/v1/memories/forget-by-criteria`

Batch delete memories matching filter criteria.

**Authentication:** Required

**Query Parameters:**

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `user_id` | string | Yes | User ID |
| `before_date` | string | No | ISO date — forget memories created before this date |
| `topics` | string | No | Comma-separated topics to match |
| `max_salience` | float | No | Max salience threshold |

At least one filter criterion must be provided.

**Response 200:**

```json
{
  "user_id": "default",
  "forgotten_count": 42,
  "criteria": {
    "before_date": "2025-01-01",
    "topics": ["sensitive_topic"]
  }
}
```

---

#### `GET /api/v1/memories/export/{user_id}`

Export all memory data for a user (GDPR data portability).

**Authentication:** Required

**Path Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `user_id` | string | User ID to export |

**Response 200:**

```json
{
  "user_id": "default",
  "memories_count": 156,
  "memories": [
    { "...": "Full MemoryRecord objects" }
  ],
  "exported_at": "2026-05-01T12:00:00Z"
}
```

---

### Retrieval

#### `POST /api/v1/memories/retrieve`

Multi-channel memory retrieval. Combines semantic (vector), cue-based, emotion, salience, recency, and spreading-activation channels with configurable weights.

**Authentication:** Required

**Request Body (JSON):**

```json
{
  "text": "看到一张下雨的照片",
  "top_k": 5,
  "user_id": "default",
  "min_salience": 0.0,
  "include_archived": false,
  "weights": {
    "semantic": 0.3,
    "cue": 0.3,
    "emotion": 0.2,
    "salience": 0.1,
    "recency": 0.05,
    "access": 0.05
  }
}
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `text` | string | `null` | Query text |
| `image_paths` | list[string] | `[]` | Paths to query images |
| `audio_path` | string | `null` | Path to query audio |
| `explicit_topics` | list[string] | `[]` | Explicit topic filters |
| `explicit_emotion` | string | `null` | Explicit emotion filter |
| `top_k` | integer | `5` | Number of results (1–50) |
| `time_range_start` | datetime | `null` | Filter: only memories after this time |
| `time_range_end` | datetime | `null` | Filter: only memories before this time |
| `min_salience` | float | `0.0` | Minimum salience threshold |
| `include_archived` | boolean | `false` | Include archived memories |
| `weights` | object | `null` | Custom channel weights |
| `user_id` | string | `default` | User ID |

**Response 200:**

```json
{
  "query_id": "660e8400-e29b-41d4-a716-446655440001",
  "results": [
    {
      "memory": {
        "memory_id": "550e8400-e29b-41d4-a716-446655440000",
        "user_id": "default",
        "summary": "Rainy day café nostalgia",
        "emotion": { "primary": "nostalgia", "valence": 0.1 },
        "cues": { "topics": ["rain", "café"] },
        "salience": 0.75
      },
      "final_score": 0.87,
      "semantic_score": 0.82,
      "cue_score": 0.91,
      "emotion_score": 0.78,
      "salience_score": 0.75,
      "recency_score": 0.95,
      "access_score": 0.10,
      "retrieval_path": [
        "semantic:fused=0.82",
        "cue:topics=['rain','café']",
        "emotion:nostalgia=0.78"
      ]
    }
  ],
  "total_candidates": 47,
  "retrieval_time_ms": 156.0,
  "channels_used": ["semantic", "cue", "emotion"]
}
```

---

#### `POST /api/v1/memories/associate`

Create an explicit association between two memories.

**Authentication:** Required

**Request Body (JSON):**

```json
{
  "source_memory_id": "550e8400-e29b-41d4-a716-446655440000",
  "target_memory_id": "550e8400-e29b-41d4-a716-446655440002",
  "association_type": "emotional",
  "strength": 0.85,
  "shared_cues": ["nostalgia", "solitude"],
  "description": "Both memories share a nostalgic emotional tone"
}
```

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `source_memory_id` | UUID | required | Source memory ID |
| `target_memory_id` | UUID | required | Target memory ID |
| `association_type` | string | `thematic` | temporal, causal, emotional, thematic, entity_shared, scene_shared, sensory, contrastive |
| `strength` | float | `0.5` | Association strength (0.0–1.0) |
| `shared_cues` | list[string] | `[]` | Cues connecting the memories |
| `description` | string | `null` | Human-readable description |

**Response 200:**

```json
{
  "association_id": "770e8400-e29b-41d4-a716-446655440003",
  "message": "Association created successfully"
}
```

---

### Associations

#### `GET /api/v1/associations`

List associations with optional filtering.

**Authentication:** Required

**Query Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `user_id` | string | `null` | Filter by user ID |
| `memory_id` | UUID | `null` | Filter by memory ID (returns all associations involving this memory) |
| `association_type` | string | `null` | Filter by association type |
| `min_strength` | float | `0.0` | Minimum strength threshold |
| `page` | integer | `1` | Page number |
| `page_size` | integer | `20` | Items per page (1–100) |

**Response 200:**

```json
{
  "items": [
    {
      "association_id": "770e8400-e29b-41d4-a716-446655440003",
      "source_memory_id": "550e8400-e29b-41d4-a716-446655440000",
      "target_memory_id": "550e8400-e29b-41d4-a716-446655440002",
      "association_type": "emotional",
      "strength": 0.85,
      "shared_cues": ["nostalgia", "solitude"],
      "description": "Both memories share nostalgic emotional tone",
      "created_at": "2026-05-01T10:30:00Z",
      "last_reinforced_at": null,
      "reinforcement_count": 0
    }
  ],
  "pagination": {
    "page": 1,
    "page_size": 20,
    "total": 5,
    "total_pages": 1
  }
}
```

---

#### `GET /api/v1/associations/{association_id}`

Get a single association by ID.

> **Note:** This endpoint is not yet fully implemented. Returns 501.

**Authentication:** Required

---

#### `PATCH /api/v1/associations/{association_id}`

Update an association's properties.

> **Note:** This endpoint is not yet fully implemented. Returns 501.

**Authentication:** Required

**Request Body (JSON):**

```json
{
  "strength": 0.9,
  "description": "Updated description",
  "shared_cues": ["updated", "cues"]
}
```

---

#### `DELETE /api/v1/associations/{association_id}`

Delete an association.

> **Note:** This endpoint is not yet fully implemented. Returns 501.

**Authentication:** Required

---

#### `GET /api/v1/memories/{memory_id}/graph`

Get the graph neighborhood around a memory node.

**Authentication:** Required

**Path Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `memory_id` | UUID | Center memory ID |

**Query Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `max_depth` | integer | `2` | Maximum traversal depth (1–5) |
| `min_strength` | float | `0.0` | Minimum edge strength filter |

**Response 200:**

```json
{
  "center_memory_id": "550e8400-e29b-41d4-a716-446655440000",
  "nodes": [
    {
      "memory_id": "550e8400-e29b-41d4-a716-446655440000",
      "summary": "Rainy day café nostalgia",
      "salience": 0.75,
      "emotion_primary": "nostalgia",
      "depth": 0
    },
    {
      "memory_id": "550e8400-e29b-41d4-a716-446655440002",
      "summary": "University graduation day",
      "salience": 0.9,
      "emotion_primary": "joy",
      "depth": 1
    }
  ],
  "edges": [
    {
      "source_memory_id": "550e8400-e29b-41d4-a716-446655440000",
      "target_memory_id": "550e8400-e29b-41d4-a716-446655440002",
      "association_type": "thematic",
      "strength": 0.7,
      "description": "Both related to university life"
    }
  ]
}
```

---

### Admin

#### `GET /api/v1/admin/stats`

Return system-wide statistics and operational metrics.

**Authentication:** Required

**Response 200:**

```json
{
  "total_memories": 1560,
  "total_associations": 4230,
  "total_users": 3,
  "storage_stats": {
    "postgres": "connected",
    "redis": "connected",
    "qdrant": "connected",
    "neo4j": "connected"
  },
  "retrieval_stats": {
    "total_retrievals": 8920,
    "avg_latency_ms": 145.6
  }
}
```

---

## Error Codes

| HTTP Code | Error Code | Description |
|-----------|------------|-------------|
| 400 | `VALIDATION_ERROR` | Invalid request parameters or body |
| 400 | — | Empty text field or no update fields provided |
| 401 | — | Missing or invalid Authorization header / API key |
| 404 | — | Memory or association not found |
| 422 | `VALIDATION_ERROR` | Request body validation failed (Pydantic) |
| 500 | `INTERNAL_ERROR` | Unexpected server error |
| 501 | — | Endpoint not yet implemented |
| 503 | — | Storage backend unavailable |

### Error Response Format

```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "text field is required and cannot be empty",
    "details": null
  }
}
```

In development mode, `details` may include the exception type for debugging.

---

## Examples

### Create a memory

```bash
curl -X POST http://localhost:8000/api/v1/memories \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -F "text=Today it rained and I thought about my university days in a café" \
  -F "source_type=conversation" \
  -F "user_id=alice"
```

### Retrieve memories

```bash
curl -X POST http://localhost:8000/api/v1/memories/retrieve \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "rainy day photo",
    "top_k": 3,
    "user_id": "alice"
  }'
```

### Create an association

```bash
curl -X POST http://localhost:8000/api/v1/memories/associate \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "source_memory_id": "550e8400-e29b-41d4-a716-446655440000",
    "target_memory_id": "550e8400-e29b-41d4-a716-446655440002",
    "association_type": "emotional",
    "strength": 0.85,
    "shared_cues": ["nostalgia"]
  }'
```

### List memories with filters

```bash
curl "http://localhost:8000/api/v1/memories?user_id=alice&page=1&page_size=10&sort_by=created_at&order=desc" \
  -H "Authorization: Bearer YOUR_API_KEY"
```

### Forget a memory

```bash
curl -X DELETE "http://localhost:8000/api/v1/memories/550e8400-e29b-41d4-a716-446655440000/forget?user_id=alice" \
  -H "Authorization: Bearer YOUR_API_KEY"
```

### Batch forget by criteria

```bash
curl -X DELETE "http://localhost:8000/api/v1/memories/forget-by-criteria?user_id=alice&before_date=2025-01-01&max_salience=0.2" \
  -H "Authorization: Bearer YOUR_API_KEY"
```

### Get graph neighborhood

```bash
curl "http://localhost:8000/api/v1/memories/550e8400-e29b-41d4-a716-446655440000/graph?max_depth=3&min_strength=0.3" \
  -H "Authorization: Bearer YOUR_API_KEY"
```

### Health check

```bash
curl http://localhost:8000/api/v1/health
```

### Export user data

```bash
curl "http://localhost:8000/api/v1/memories/export/alice" \
  -H "Authorization: Bearer YOUR_API_KEY"
```

### System stats

```bash
curl "http://localhost:8000/api/v1/admin/stats" \
  -H "Authorization: Bearer YOUR_API_KEY"
```
