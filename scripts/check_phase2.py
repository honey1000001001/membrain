#!/usr/bin/env python3
"""Phase 2 import validation."""
import sys
sys.path.insert(0, "/root/membrain/src")

errors = []
def check(label, fn):
    try:
        fn()
        print(f"  OK  {label}")
    except Exception as e:
        print(f"  FAIL {label}: {e}")
        errors.append(label)

print("=== Phase 2 Import Checks ===")
check("pipeline.salience", lambda: __import__("membrain.core.pipeline.salience", fromlist=["compute_salience"]))
check("pipeline.fusion", lambda: __import__("membrain.core.pipeline.fusion", fromlist=["fuse_embeddings"]))
check("pipeline.encoder", lambda: __import__("membrain.core.pipeline.encoder", fromlist=["encode_text"]))
check("pipeline.cue_extractor", lambda: __import__("membrain.core.pipeline.cue_extractor", fromlist=["extract_cues"]))
check("pipeline.emotion", lambda: __import__("membrain.core.pipeline.emotion", fromlist=["analyze_emotion"]))
check("pipeline.pipeline", lambda: __import__("membrain.core.pipeline.pipeline", fromlist=["MemoryPipeline"]))
check("association.builder", lambda: __import__("membrain.core.association.builder", fromlist=["AssociationBuilder"]))
check("association.strength", lambda: __import__("membrain.core.association.strength", fromlist=["cosine_similarity"]))
check("api.v1.memories", lambda: __import__("membrain.api.v1.memories", fromlist=["router"]))

print(f"\n{9 - len(errors)}/9 imports OK")

# Quick functional tests
print("\n=== Quick Functional Tests ===")
from membrain.core.pipeline.salience import compute_salience
from membrain.models.emotion import EmotionProfile
from membrain.models.cues import MemoryCues, Entity, SensoryCues

# Test salience
ep = EmotionProfile(primary="怀旧", valence=0.1, arousal=0.3, intensity=0.7)
cues = MemoryCues(
    topics=["下雨", "咖啡馆", "大学", "怀旧", "独处"],
    entities=[Entity(name="星巴克", entity_type="地点")],
    scene="雨天独处咖啡馆",
    sensory=SensoryCues(visual=["雨景"], auditory=["雨声"], olfactory=["咖啡香"]),
    emotion_tags=["怀旧"],
)
salience = compute_salience(ep, cues, content_length=100, has_media=False)
print(f"  Salience: {salience:.3f} (expected ~0.6-0.8)")

# Test fusion
from membrain.core.pipeline.fusion import fuse_embeddings
text_emb = [0.1] * 1024
fused = fuse_embeddings({"text": text_emb})
print(f"  Fusion text-only: len={len(fused)}, first={fused[0]:.3f}")

# Test strength
from membrain.core.association.strength import cosine_similarity
v1 = [1.0, 0.0, 0.0]
v2 = [0.0, 1.0, 0.0]
v3 = [1.0, 0.0, 0.0]
print(f"  cosine(orthogonal)={cosine_similarity(v1, v2):.3f} (expect 0.0)")
print(f"  cosine(identical)={cosine_similarity(v1, v3):.3f} (expect 1.0)")

print(f"\n=== Results: {len(errors)} errors ===")
sys.exit(1 if errors else 0)
