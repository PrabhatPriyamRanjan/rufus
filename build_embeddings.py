#!/usr/bin/env python3
"""Embed every chunk in `index/chunks.jsonl` and build a FAISS index for
catalog-wide semantic retrieval. Uses `all-MiniLM-L6-v2` (384 dim, runs on
CPU in seconds) — kept local because semantic search isn't a "Flash-tier
LLM" cost concern.

Outputs (under `index/`):
  vectors.faiss   FAISS IndexFlatIP (inner-product on L2-normalized vectors
                  == cosine similarity). One row per chunk, in the same
                  order as chunks.jsonl.
  vectors.meta.jsonl  Per-row metadata: {product_id, product_name, chunk_type,
                      section, brand, url, text}. Used to hydrate hits.

Usage:
    venv/bin/python build_embeddings.py            # embed all
    venv/bin/python build_embeddings.py --limit 5000   # debugging
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).parent
INDEX_DIR = ROOT / "index"
CHUNKS_PATH = INDEX_DIR / "chunks.jsonl"
VEC_PATH = INDEX_DIR / "vectors.faiss"
META_PATH = INDEX_DIR / "vectors.meta.jsonl"

MODEL_NAME = "all-MiniLM-L6-v2"
BATCH = 256


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="Only embed first N chunks (debug)")
    args = ap.parse_args()

    if not CHUNKS_PATH.exists():
        print(f"[embed] missing {CHUNKS_PATH}; run build_index.py first", file=sys.stderr)
        return 1

    print(f"[embed] loading model {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    dim = model.get_sentence_embedding_dimension()
    print(f"[embed] dim={dim}")

    texts: list[str] = []
    metas: list[dict] = []
    with CHUNKS_PATH.open() as f:
        for line in f:
            c = json.loads(line)
            text = c.get("text") or ""
            if not text.strip():
                continue
            texts.append(text)
            metas.append({
                "product_id": c.get("product_id"),
                "product_name": c.get("product_name"),
                "brand": c.get("brand"),
                "url": c.get("url"),
                "chunk_type": c.get("chunk_type"),
                "section": c.get("section"),
                "text": text,
                # Optional review-specific fields kept for filtered retrieval.
                "score": c.get("score"),
                "verified_buyer": c.get("verified_buyer"),
            })
            if args.limit and len(texts) >= args.limit:
                break

    print(f"[embed] embedding {len(texts)} chunks (batch={BATCH})...")
    t0 = time.perf_counter()
    vecs = model.encode(
        texts,
        batch_size=BATCH,
        show_progress_bar=True,
        normalize_embeddings=True,  # cosine via inner product
        convert_to_numpy=True,
    ).astype("float32")
    elapsed = time.perf_counter() - t0
    print(f"[embed] embedded in {elapsed:.1f}s ({len(texts)/elapsed:.0f} chunks/s)")

    index = faiss.IndexFlatIP(dim)
    index.add(vecs)
    faiss.write_index(index, str(VEC_PATH))
    print(f"[embed] wrote {VEC_PATH}  ({index.ntotal} vectors, {VEC_PATH.stat().st_size / 1e6:.1f} MB)")

    with META_PATH.open("w") as f:
        for m in metas:
            f.write(json.dumps(m, ensure_ascii=False, default=str) + "\n")
    print(f"[embed] wrote {META_PATH}  ({META_PATH.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
