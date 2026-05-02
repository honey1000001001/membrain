#!/usr/bin/env python3
"""Real LLM integration test — calls MiMo-V2.5 API."""
import asyncio
import sys
import os

sys.path.insert(0, "/root/membrain/src")
os.environ.setdefault("LLM_PROVIDER", "openai_compatible")

from membrain.config import load_settings
from membrain.llm.factory import create_llm_adapter
from membrain.core.pipeline.cue_extractor import extract_cues
from membrain.core.pipeline.emotion import analyze_emotion
from membrain.core.pipeline.salience import compute_salience
from membrain.core.pipeline.fusion import fuse_embeddings


async def main():
    print("=== MemBrain LLM Integration Test (MiMo-V2.5) ===\n")

    settings = load_settings(config_dir="/root/membrain/config")
    llm = create_llm_adapter(settings.llm)
    print(f"LLM: {settings.llm.provider} / {settings.llm.openai_compatible.model}")
    print(f"Base URL: {settings.llm.openai_compatible.base_url}\n")

    # Health check
    healthy = await llm.health_check()
    print(f"Health: {'OK' if healthy else 'FAIL'}\n")

    test_text = "今天下雨了，我一个人坐在咖啡馆，突然想起以前的大学时光和那些老朋友。窗外的雨声让我感到一丝温暖的怀旧。"

    # Test 1: Cue extraction
    print("--- Test 1: Cue Extraction ---")
    cues = await extract_cues(test_text, llm)
    print(f"  Topics:     {cues.topics}")
    print(f"  Entities:   {[(e.name, e.entity_type) for e in cues.entities]}")
    print(f"  Scene:      {cues.scene}")
    print(f"  Visual:     {cues.sensory.visual}")
    print(f"  Auditory:   {cues.sensory.auditory}")
    print(f"  Olfactory:  {cues.sensory.olfactory}")
    print(f"  Emotions:   {cues.emotion_tags}")
    print(f"  Cause:      {cues.cause}")
    print(f"  Consequence:{cues.consequence}")
    print(f"  Temporal:   {cues.temporal_marker}")
    assert len(cues.topics) >= 3, f"Expected 3+ topics, got {len(cues.topics)}"
    print("  ✓ PASSED\n")

    # Test 2: Emotion analysis
    print("--- Test 2: Emotion Analysis ---")
    emotion = await analyze_emotion(test_text, cues.emotion_tags, llm)
    print(f"  Primary:    {emotion.primary}")
    print(f"  Secondary:  {emotion.secondary}")
    print(f"  Valence:    {emotion.valence}")
    print(f"  Arousal:    {emotion.arousal}")
    print(f"  Intensity:  {emotion.intensity}")
    print(f"  Vector:     {emotion.emotion_vector}")
    assert -1.0 <= emotion.valence <= 1.0
    assert 0.0 <= emotion.intensity <= 1.0
    print("  ✓ PASSED\n")

    # Test 3: Salience scoring
    print("--- Test 3: Salience Scoring ---")
    salience = compute_salience(emotion, cues, len(test_text), False)
    print(f"  Score: {salience:.3f}")
    assert 0.0 <= salience <= 1.0
    print("  ✓ PASSED\n")

    # Test 4: Embedding (mock mode)
    print("--- Test 4: Embedding (mock mode) ---")
    from membrain.llm.embedding import LocalEmbeddingAdapter
    emb = LocalEmbeddingAdapter()
    text_emb = await emb.encode_text([test_text])
    print(f"  Dimension: {len(text_emb[0])}")
    fused = fuse_embeddings({"text": text_emb[0]})
    print(f"  Fused dim: {len(fused)}")
    assert len(fused) == 1024
    print("  ✓ PASSED\n")

    print("=== All integration tests passed! ===")
    await llm.close()


if __name__ == "__main__":
    asyncio.run(main())
