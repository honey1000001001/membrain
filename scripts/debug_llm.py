#!/usr/bin/env python3
"""Debug LLM calls."""
import asyncio
import sys
sys.path.insert(0, "/root/membrain/src")

async def main():
    import httpx

    base_url = "https://token-plan-cn.xiaomimimo.com/v1"
    api_key = "tp-cx0jsgjwpq3t414e6ij9urlexbtg903ffgtnc2gus9bi6slq"
    model = "mimo-v2.5"

    client = httpx.AsyncClient(timeout=120, headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    })

    # Test 1: health check
    print("--- Health check ---")
    try:
        resp = await client.get(f"{base_url}/models")
        print(f"  Status: {resp.status_code}")
        print(f"  Body: {resp.text[:200]}")
    except Exception as e:
        print(f"  Error: {e}")

    # Test 2: simple generate
    print("\n--- Simple generate ---")
    try:
        resp = await client.post(f"{base_url}/chat/completions", json={
            "model": model,
            "messages": [
                {"role": "system", "content": "只输出JSON"},
                {"role": "user", "content": '输出：{"test": "ok"}'}
            ],
            "temperature": 0.1,
            "max_tokens": 512,
        })
        data = resp.json()
        msg = data["choices"][0]["message"]
        print(f"  Status: {resp.status_code}")
        print(f"  Content: {repr(msg.get('content', ''))}")
        print(f"  Reasoning: {repr(msg.get('reasoning_content', '')[:100])}")
    except Exception as e:
        print(f"  Error: {e}")

    # Test 3: structured output (matching what cue_extractor does)
    print("\n--- Structured (cue extraction) ---")
    try:
        from membrain.models.cues import MemoryCues
        from pydantic import BaseModel
        import json

        system_prompt = "你是一个专业的记忆分析助手。请从以下记忆内容中提取关联线索。只输出JSON，不要输出其他内容。"
        user_prompt = """请从以下文本提取线索，输出JSON:
{
  "topics": ["主题1", "主题2"],
  "entities": [],
  "scene": "场景描述",
  "sensory": {"visual": [], "auditory": [], "olfactory": [], "tactile": []},
  "emotion_tags": ["情绪1"],
  "cause": null,
  "consequence": null,
  "temporal_marker": null
}

文本: 今天下雨了，我一个人坐在咖啡馆，突然想起以前的大学时光"""

        resp = await client.post(f"{base_url}/chat/completions", json={
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": 0.1,
            "max_tokens": 2048,
        })
        data = resp.json()
        msg = data["choices"][0]["message"]
        content = msg.get("content", "")
        reasoning = msg.get("reasoning_content", "")

        print(f"  Content: {repr(content[:300])}")
        print(f"  Reasoning (first 200): {repr(reasoning[:200])}")

        # Try parsing
        import re
        json_match = re.search(r'\{.*\}', content, re.DOTALL) if content else None
        if json_match:
            parsed = json.loads(json_match.group())
            print(f"  Parsed JSON: {json.dumps(parsed, ensure_ascii=False)[:300]}")
            validated = MemoryCues.model_validate(parsed)
            print(f"  Validated OK: topics={validated.topics[:3]}")
        else:
            print("  No JSON found in content!")

    except Exception as e:
        print(f"  Error: {type(e).__name__}: {e}")

    await client.aclose()

asyncio.run(main())
