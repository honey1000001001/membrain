     1|#!/usr/bin/env python3
     2|"""Test MiMo multimodal API — image understanding."""
     3|import httpx, os, base64, struct, zlib, json, sys
     4|
     5|def make_tiny_png():
     6|    sig = b'\x89PNG\r\n\x1a\n'
     7|    def chunk(ctype, data):
     8|        c = ctype + data
     9|        return struct.pack('>I', len(data)) + c + struct.pack('>I', zlib.crc32(c) & 0xffffffff)
    10|    ihdr = struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0)
    11|    raw = b'\x00\xff\x00\x00'  # filter + RGB: red pixel
    12|    idat = zlib.compress(raw)
    13|    return sig + chunk(b'IHDR', ihdr) + chunk(b'IDAT', idat) + chunk(b'IEND', b'')
    14|
    15|img_b64 = base64.b64encode(make_tiny_png()).decode()
    16|
    17|resp = httpx.post(
    18|    'https://token-plan-cn.xiaomimimo.com/v1/chat/completions',
    19|    headers={'Authorization': 'Bearer ' + os.environ.get('LLM_API_KEY', '')},
    20|    json={
    21|        'model': 'mimo-v2.5',
    22|        'messages': [{
    23|            'role': 'user',
    24|            'content': [
    25|                {'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{img_b64}'}},
    26|                {'type': 'text', 'text': '这张图片是什么颜色？简短回答。'}
    27|            ]
    28|        }],
    29|        'max_tokens': 256,
    30|        'temperature': 0.1
    31|    },
    32|    timeout=60
    33|)
    34|print(f'Status: {resp.status_code}')
    35|data = resp.json()
    36|if 'choices' in data:
    37|    msg = data['choices'][0]['message']
    38|    print(f'Content: {msg.get("content", "")[:300]}')
    39|    print(f'Reasoning: {msg.get("reasoning_content", "")[:200]}')
    40|    print(f'Usage: {data.get("usage", {})}')
    41|else:
    42|    print(f'Error: {json.dumps(data, ensure_ascii=False)[:500]}')
    43|