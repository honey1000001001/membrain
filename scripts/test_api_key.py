#!/usr/bin/env python3
"""Test MiMo API key validity — simple text call."""
import httpx, json

API_KEY = "tp-cx0jsgjwpq3t414e6ij9urlexbtg903ffgtnc2gus9bi6slq"
BASE_URL = "https://token-plan-cn.xiaomimimo.com/v1"

# Test 1: models endpoint
print("=== Test 1: Models endpoint ===")
resp = httpx.get(f"{BASE_URL}/models", headers={"Authorization": f"Bearer {API_KEY}"}, timeout=15)
print(f"Status: {resp.status_code}")
if resp.status_code == 200:
    models = [m["id"] for m in resp.json().get("data", [])]
    print(f"Models: {models}")
else:
    print(f"Error: {resp.text[:300]}")

# Test 2: simple text chat
print("\n=== Test 2: Simple text chat ===")
resp = httpx.post(f"{BASE_URL}/chat/completions",
    headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
    json={"model": "mimo-v2.5", "messages": [{"role": "user", "content": "回复OK"}], "max_tokens": 64},
    timeout=30)
print(f"Status: {resp.status_code}")
if resp.status_code == 200:
    data = resp.json()
    msg = data["choices"][0]["message"]
    print(f"Content: {msg.get('content', '')[:100]}")
    print(f"Usage: {data.get('usage', {})}")
else:
    print(f"Error: {resp.text[:300]}")

# Test 3: multimodal (image)
print("\n=== Test 3: Multimodal (image) ===")
import base64, struct, zlib
def make_tiny_png():
    sig = b'\x89PNG\r\n\x1a\n'
    def chunk(ctype, data):
        c = ctype + data
        return struct.pack('>I', len(data)) + c + struct.pack('>I', zlib.crc32(c) & 0xffffffff)
    ihdr = struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0)
    return sig + chunk(b'IHDR', ihdr) + chunk(b'IDAT', zlib.compress(b'\x00\xff\x00\x00')) + chunk(b'IEND', b'')

img_b64 = base64.b64encode(make_tiny_png()).decode()
resp = httpx.post(f"{BASE_URL}/chat/completions",
    headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
    json={"model": "mimo-v2.5", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
        {"type": "text", "text": "描述这张图片"}
    ]}], "max_tokens": 256},
    timeout=60)
print(f"Status: {resp.status_code}")
if resp.status_code == 200:
    data = resp.json()
    msg = data["choices"][0]["message"]
    print(f"Content: {msg.get('content', '')[:300]}")
else:
    print(f"Error: {resp.text[:500]}")
