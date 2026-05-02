#!/usr/bin/env python3
"""Phase 3 import + functional validation."""
import sys
from uuid import uuid4
sys.path.insert(0, "/root/membrain/src")

errors = []
def check(label, fn):
    try:
        fn()
        print(f"  OK  {label}")
    except Exception as e:
        print(f"  FAIL {label}: {type(e).__name__}: {e}")
        errors.append(label)

print("=== Phase 3 Import Checks ===")
check("retrieval.semantic", lambda: __import__("membrain.core.retrieval.semantic", fromlist=["SemanticChannel"]))
check("retrieval.cue_match", lambda: __import__("membrain.core.retrieval.cue_match", fromlist=["CueChannel"]))
check("retrieval.emotion", lambda: __import__("membrain.core.retrieval.emotion", fromlist=["EmotionChannel"]))
check("retrieval.spreading", lambda: __import__("membrain.core.retrieval.spreading", fromlist=["SpreadingActivation"]))
check("retrieval.ranker", lambda: __import__("membrain.core.retrieval.ranker", fromlist=["FusionRanker"]))
check("retrieval.engine", lambda: __import__("membrain.core.retrieval.engine", fromlist=["RetrievalEngine"]))
check("api.v1.retrieval", lambda: __import__("membrain.api.v1.retrieval", fromlist=["router"]))
check("api.v1.associations", lambda: __import__("membrain.api.v1.associations", fromlist=["router"]))

print(f"\n{8 - len(errors)}/8 imports OK")

print("\n=== Quick Functional Tests ===")
from membrain.core.retrieval.ranker import FusionRanker
from membrain.models.memory import MemoryRecord
from membrain.models.emotion import EmotionProfile
from membrain.models.retrieval import ScoredMemory
from datetime import datetime, timezone

ranker = FusionRanker()
m1_id = uuid4()
m2_id = uuid4()
candidates = {
    str(m1_id): {"memory": MemoryRecord(memory_id=m1_id, salience=0.8, decay_factor=1.0), "semantic_score": 0.9, "cue_score": 0.5, "emotion_score": 0.3},
    str(m2_id): {"memory": MemoryRecord(memory_id=m2_id, salience=0.3, decay_factor=1.0), "semantic_score": 0.5, "cue_score": 0.9, "emotion_score": 0.5},
}
now = datetime.now(timezone.utc)
weights = {"semantic": 0.25, "cue": 0.25, "emotion": 0.20, "salience": 0.15, "recency": 0.10, "access": 0.05}
ranked = ranker.rank(candidates, weights, EmotionProfile(), now)
print(f"  Ranked {len(ranked)} results")
if ranked:
    print(f"  Top: {ranked[0].final_score:.3f} (salience={ranked[0].salience_score:.3f})")

print(f"\n=== Results: {len(errors)} errors ===")
sys.exit(1 if errors else 0)
