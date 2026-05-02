#!/usr/bin/env python3
"""Quick import validation script."""
import sys
sys.path.insert(0, "/root/membrain/src")

errors = []

def check(label, fn):
    try:
        fn()
        print(f"  OK  {label}")
    except Exception as e:
        print(f"  FAIL {label}: {e}")
        errors.append((label, str(e)))

print("=== MemBrain Import Checks ===")

check("models.enums", lambda: __import__("membrain.models.enums", fromlist=["SourceType"]))
check("models.emotion", lambda: __import__("membrain.models.emotion", fromlist=["EmotionProfile"]))
check("models.cues", lambda: __import__("membrain.models.cues", fromlist=["MemoryCues"]))
check("models.memory", lambda: __import__("membrain.models.memory", fromlist=["MemoryRecord"]))
check("models.association", lambda: __import__("membrain.models.association", fromlist=["Association"]))
check("models.retrieval", lambda: __import__("membrain.models.retrieval", fromlist=["RetrievalQuery"]))
check("config", lambda: __import__("membrain.config", fromlist=["Settings"]))
check("llm.base", lambda: __import__("membrain.llm.base", fromlist=["LLMAdapter"]))
check("llm.ollama", lambda: __import__("membrain.llm.ollama", fromlist=["OllamaAdapter"]))
check("llm.openai_compat", lambda: __import__("membrain.llm.openai_compat", fromlist=["OpenAICompatibleAdapter"]))
check("llm.embedding", lambda: __import__("membrain.llm.embedding", fromlist=["LocalEmbeddingAdapter"]))
check("llm.factory", lambda: __import__("membrain.llm.factory", fromlist=["create_llm_adapter"]))
check("storage.base", lambda: __import__("membrain.storage.base", fromlist=["VectorStore"]))
check("storage.postgres_store", lambda: __import__("membrain.storage.postgres_store", fromlist=["PostgresMetadataStore"]))
check("storage.redis_cache", lambda: __import__("membrain.storage.redis_cache", fromlist=["RedisCache"]))
check("storage.qdrant_store", lambda: __import__("membrain.storage.qdrant_store", fromlist=["QdrantVectorStore"]))
check("storage.neo4j_store", lambda: __import__("membrain.storage.neo4j_store", fromlist=["Neo4jGraphStore"]))
check("storage.file_store", lambda: __import__("membrain.storage.file_store", fromlist=["FileStore"]))
check("storage.archive_store_impl", lambda: __import__("membrain.storage.archive_store_impl", fromlist=["SQLiteArchiveStore"]))
check("api.schemas.responses", lambda: __import__("membrain.api.schemas.responses", fromlist=["HealthResponse"]))
check("api.schemas.requests", lambda: __import__("membrain.api.schemas.requests", fromlist=["CreateMemoryRequest"]))
check("dependencies", lambda: __import__("membrain.dependencies", fromlist=["get_settings"]))

print("\n=== Quick Model Instantiation ===")
from membrain.models.memory import MemoryRecord
mr = MemoryRecord(user_id="test")
print(f"  MemoryRecord: id={mr.memory_id}, user={mr.user_id}")

from membrain.models.emotion import EmotionProfile
ep = EmotionProfile(primary="happy", valence=0.9, arousal=0.5, intensity=0.8)
print(f"  EmotionProfile: primary={ep.primary}, valence={ep.valence}")

from membrain.config import Settings
s = Settings()
print(f"  Settings: llm.provider={s.llm.provider}, embedding.text.model={s.embedding.text.model}")

print("\n=== Config Loading ===")
from membrain.config import load_settings
s2 = load_settings(config_dir="/root/membrain/config")
print(f"  From YAML: provider={s2.llm.provider}, model={s2.llm.ollama.model}, text_dim={s2.embedding.text.dimension}")

print(f"\n=== Results: {len(errors)} errors ===")
for label, err in errors:
    print(f"  ERROR: {label}: {err}")

sys.exit(1 if errors else 0)
