#!/usr/bin/env python3
"""Test MiMo multimodal API — image understanding."""
import httpx, base64, struct, zlib, json, sys

def make_tiny_png():
    sig = b'\x89PNG\r\n\x1a\n'
    def chunk(ctype, data):
        c = ctype + data
        return struct.pack('>I', len(data)) + c + struct.pack('>I', zlib.crc32(c) & 0xffffffff)
    ihdr = struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0)
    raw = b'\x00\xff\x00\x00'  # filter + RGB: red pixel
    idat = zlib.compress(raw)
    return sig + chunk(b'IHDR', ihdr) + chunk(b'IDAT', idat) + chunk(b'IEND', b'')

img_b64 = base64.b64encode(make_tiny_png()).decode()

resp = httpx.post(
    'https://token-plan-cn.xiaomimimo.com/v1/chat/completions',
    headers={'Authorization': 'Bearer tp-cx0jsgjwpq3t414e6ij9urlexbtg903ffgtnc2gus9bi6slq'},
    json={
        'model': 'mimo-v2.5',
        'messages': [{
            'role': 'user',
            'content': [
                {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{img_b64}'}},
                {'type': 'text', 'text': '这张图片是什么颜色？简短回答。'}
            ]
        }],
        'max_tokens': 256,
        'temperature': 0.1
    },
    timeout=60
)
print(f'Status: {resp.status_code}')
data = resp.json()
if 'choices' in data:
    msg = data['choices'][0]['message']
    print(f'Content: {msg.get("content", "")[:300]}')
    print(f'Reasoning: {msg.get("reasoning_content", "")[:200]}')
    print(f'Usage: {data.get("usage", {})}')
else:
    print(f'Error: {json.dumps(data, ensure_ascii=False)[:500]}')
