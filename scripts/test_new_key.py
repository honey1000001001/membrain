#!/usr/bin/env python3
"""Verify new MiMo API key — text + multimodal."""
import httpx, base64, struct, zlib, json

API_KEY = "tp-cxlkijklzi0kpz4386dw6dlrnjjoqvncp7cxzxvtvnfzniq3"
BASE_URL = "https://token-plan-cn.xiaomimimo.com/v1"

def make_tiny_png():
    sig = b'\x89PNG\r\n\x1a\n'
    def chunk(ctype, data):
        c = ctype + data
        return struct.pack('>I', len(data)) + c + struct.pack('>I', zlib.crc32(c) & 0xffffffff)
    ihdr = struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0)
    return sig + chunk(b'IHDR', ihdr) + chunk(b'IDAT', zlib.compress(b'\x00\xff\x00\x00')) + chunk(b'IEND', b'')

headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

# Test 1: text
print("=== Test 1: Text chat ===")
r1 = httpx.post(f"{BASE_URL}/chat/completions", headers=headers, json={
    "model": "mimo-v2.5", "messages": [{"role": "user", "content": "回复OK"}], "max_tokens": 64
}, timeout=30)
print(f"Status: {r1.status_code}")
if r1.status_code == 200:
    d = r1.json()
    print(f"Content: {d['choices'][0]['message'].get('content', '')[:100]}")
    print(f"Usage: {d.get('usage', {})}")
else:
    print(f"Error: {r1.text[:300]}")

# Test 2: image
print("\n=== Test 2: Image understanding ===")
img_b64 = base64.b64encode(make_tiny_png()).decode()
r2 = httpx.post(f"{BASE_URL}/chat/completions", headers=headers, json={
    "model": "mimo-v2.5",
    "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
        {"type": "text", "text": "这张图片是什么颜色？简短回答。"}
    ]}],
    "max_tokens": 256, "temperature": 0.1
}, timeout=60)
print(f"Status: {r2.status_code}")
if r2.status_code == 200:
    d = r2.json()
    msg = d["choices"][0]["message"]
    print(f"Content: {msg.get('content', '')[:200]}")
    print(f"Usage: {d.get('usage', {})}")
else:
    print(f"Error: {r2.text[:500]}")

# Test 3: Anthropic endpoint
print("\n=== Test 3: Anthropic endpoint ===")
ANTHROPIC_URL = "https://token-plan-cn.xiaomimimo.com/anthropic"
r3 = httpx.post(f"{ANTHROPIC_URL}/v1/messages", headers={
    "x-api-key": API_KEY,
    "anthropic-version": "2023-06-01",
    "Content-Type": "application/json"
}, json={
    "model": "mimo-v2.5",
    "max_tokens": 64,
    "messages": [{"role": "user", "content": "回复OK"}]
}, timeout=30)
print(f"Status: {r3.status_code}")
if r3.status_code == 200:
    d = r3.json()
    print(f"Content: {d.get('content', [{}])[0].get('text', '')[:100]}")
else:
    print(f"Error: {r3.text[:300]}")
