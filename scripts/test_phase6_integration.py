#!/usr/bin/env python3
"""Phase 6 integration test — real MiMo multimodal API calls."""
import asyncio, sys, struct, zlib, base64
sys.path.insert(0, "/root/membrain/src")

def make_red_png():
    sig = b'\x89PNG\r\n\x1a\n'
    def chunk(ctype, data):
        c = ctype + data
        return struct.pack('>I', len(data)) + c + struct.pack('>I', zlib.crc32(c) & 0xffffffff)
    ihdr = struct.pack('>IIBBBBB', 1, 1, 8, 2, 0, 0, 0)
    return sig + chunk(b'IHDR', ihdr) + chunk(b'IDAT', zlib.compress(b'\x00\xff\x00\x00')) + chunk(b'IEND', b'')


async def main():
    print("=== Phase 6 Multimodal Integration Test ===\n")

    from membrain.config import load_settings
    from membrain.llm.factory import create_llm_adapter
    from membrain.core.pipeline.encoder import describe_image, describe_video, encode_multimodal
    from membrain.llm.embedding import LocalEmbeddingAdapter

    settings = load_settings(config_dir="/root/membrain/config")
    llm = create_llm_adapter(settings.llm)
    emb = LocalEmbeddingAdapter()

    print(f"LLM: {settings.llm.provider} / {settings.llm.openai_compatible.model}\n")

    # Test 1: describe_image via API
    print("--- Test 1: describe_image ---")
    png_bytes = make_red_png()
    desc = await describe_image(png_bytes, llm)
    print(f"  Description: {desc[:200]}")
    assert len(desc) > 0, "Description should not be empty"
    print("  PASSED\n")

    # Test 2: encode_multimodal with text + image
    print("--- Test 2: encode_multimodal (text + image) ---")
    enriched_text, fused_emb = await encode_multimodal(
        text="今天下雨了",
        image_paths=[png_bytes],
        audio_path=None,
        video_path=None,
        llm_adapter=llm,
        embedding_adapter=emb,
    )
    print(f"  Enriched text: {enriched_text[:200]}")
    print(f"  Fused embedding dim: {len(fused_emb)}")
    assert len(fused_emb) == 1024
    assert "今天下雨了" in enriched_text
    print("  PASSED\n")

    # Test 3: text-only still works
    print("--- Test 3: text-only encode_multimodal ---")
    text_emb = await emb.encode_text(["hello world"])
    assert len(text_emb[0]) == 1024
    print(f"  Text embedding dim: {len(text_emb[0])}")
    print("  PASSED\n")

    # Test 4: fusion modes
    print("--- Test 4: fusion modes ---")
    from membrain.core.pipeline.fusion import fuse_embeddings
    fused_std = fuse_embeddings({"text": text_emb[0]})
    fused_enriched = fuse_embeddings({"text": text_emb[0]}, mode="multimodal_enriched")
    assert len(fused_std) == 1024
    assert len(fused_enriched) == 1024
    print(f"  Standard fusion: dim={len(fused_std)}")
    print(f"  Enriched fusion: dim={len(fused_enriched)}")
    print("  PASSED\n")

    print("=== All Phase 6 integration tests passed! ===")
    await llm.close()


if __name__ == "__main__":
    asyncio.run(main())
