#!/usr/bin/env python3
"""Flash-tier OCR over product images that are likely to contain text
(supplement-fact panels, ingredient call-outs, directions, dosage panels).

Filename heuristics: keep `/medias/...` images whose filename hints at
text content — `ingredient`, `supplement`, `fact`, `direction`, `usage`,
`nutrition`, `dosage`, `panel`. Skip the boilerplate `theme-lynx/`
template assets, `missing_product_*` placeholders, badge SVGs.

Outputs (under `image_ocr_cache/`):
  <hash>.txt   transcribed text per unique image URL
  index.json   map of URL -> {hash, ok, n_chars, error?, fname, source_pids}

Mirrors extract_pdfs.py for the download path (curl_cffi chrome120
impersonation, thread-local sessions) and extract_facts_llm.py for the
Gemini 2.5 Flash multimodal call (Vertex AI, thinking_budget=0).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from curl_cffi import requests as cffi_requests
from google import genai
from google.genai import types

ROOT = Path(__file__).parent
SCRAPED = ROOT / "scraped_data"
CACHE_DIR = ROOT / "image_ocr_cache"
CACHE_DIR.mkdir(exist_ok=True)
CACHE_INDEX = CACHE_DIR / "index.json"

PROJECT_ID = os.environ.get("VERTEX_PROJECT_ID", "")
LOCATION = os.environ.get("VERTEX_LOCATION", "us-central1")
MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

TIMEOUT = 60
IMPERSONATE = "chrome120"
PARALLELISM = 6

SVG_BADGE = re.compile(r"\.svg(\?|$)", re.I)
# Site-wide template assets repeated across most products — skip cheaply.
BOILERPLATE = re.compile(
    r"(theme-lynx"
    r"|missing_product"
    r"|MiniBNRAmPerks"
    r"|AmwayTracingToolLogo"
    r"|hmp-00-tpb-WellnessNeeds"
    r"|promoBanner)",
    re.I,
)
# Strip size suffix to dedupe 360px/690px duplicates of the same image.
SIZE_TAG = re.compile(r"-(360|690|720|1024|1080)px-")

OCR_PROMPT = (
    "Transcribe ALL text visible in this product image. Include:\n"
    "- Ingredient names and their amounts/percentages exactly as shown\n"
    "- Supplement / nutrition fact panel rows (nutrient | amount | %DV)\n"
    "- Directions, dosing instructions, warnings, claims\n"
    "- Any tables — preserve row/column structure with pipes (|)\n"
    "If the image is purely decorative (no readable text), return the"
    " single word: NONE\n"
    "Output the transcription only, no commentary."
)

_thread_local = threading.local()


def _session() -> cffi_requests.Session:
    s = getattr(_thread_local, "session", None)
    if s is None:
        s = cffi_requests.Session(impersonate=IMPERSONATE)
        _thread_local.session = s
    return s


def _client() -> genai.Client:
    c = getattr(_thread_local, "client", None)
    if c is None:
        c = genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)
        _thread_local.client = c
    return c


def url_hash(url: str) -> str:
    return hashlib.sha1(url.encode()).hexdigest()[:16]


def is_relevant(url: str) -> bool:
    if "/medias/" not in url:
        return False
    if SVG_BADGE.search(url):
        return False
    if BOILERPLATE.search(url):
        return False
    return True


def dedup_key(url: str) -> str:
    """Stable identity for an image regardless of px size variant."""
    fname = url.rsplit("/", 1)[-1].split("?")[0]
    return SIZE_TAG.sub("-px-", fname)


def load_cache() -> dict:
    if CACHE_INDEX.exists():
        return json.loads(CACHE_INDEX.read_text())
    return {}


def save_cache(cache: dict) -> None:
    CACHE_INDEX.write_text(json.dumps(cache, indent=2, ensure_ascii=False))


def fetch_image(url: str) -> tuple[bytes | None, str]:
    """Returns (bytes, mime_type)."""
    try:
        r = _session().get(url, timeout=TIMEOUT)
        if r.status_code != 200:
            return None, f"http_{r.status_code}"
        ctype = r.headers.get("content-type", "image/png").split(";")[0].strip()
        if not ctype.startswith("image/"):
            ctype = "image/png"
        return r.content, ctype
    except Exception as e:
        return None, f"download_error:{type(e).__name__}"


def ocr_one(url: str, source_pids: list[str]) -> dict:
    h = url_hash(url)
    fname = url.rsplit("/", 1)[-1].split("?")[0]
    txt_path = CACHE_DIR / f"{h}.txt"

    img_bytes, mime = fetch_image(url)
    if not img_bytes:
        return {"url": url, "hash": h, "ok": False, "error": mime, "fname": fname,
                "source_pids": source_pids}

    try:
        cfg = types.GenerateContentConfig(
            temperature=0,
            max_output_tokens=1500,
            thinking_config=types.ThinkingConfig(thinking_budget=0),
        )
        resp = _client().models.generate_content(
            model=MODEL,
            contents=[
                types.Part.from_bytes(data=img_bytes, mime_type=mime),
                OCR_PROMPT,
            ],
            config=cfg,
        )
        raw = (resp.text or "").strip()
    except Exception as e:
        return {"url": url, "hash": h, "ok": False, "error": f"ocr_error:{type(e).__name__}: {e}",
                "fname": fname, "source_pids": source_pids}

    if not raw or raw.upper() == "NONE":
        return {"url": url, "hash": h, "ok": False, "error": "no_text",
                "fname": fname, "source_pids": source_pids}

    txt_path.write_text(raw)
    return {
        "url": url,
        "hash": h,
        "ok": True,
        "fname": fname,
        "n_chars": len(raw),
        "mime": mime,
        "source_pids": source_pids,
    }


def collect_targets() -> dict[str, list[str]]:
    """Returns {url: [product_ids that include it]}.

    Dedupes 360px/690px variants of the same image — picks the larger
    one so OCR has a better chance.
    """
    by_key: dict[str, tuple[str, list[str]]] = {}
    for d in sorted(SCRAPED.iterdir()):
        pj = d / "product.json"
        if not pj.exists():
            continue
        try:
            p = json.loads(pj.read_text())
        except Exception:
            continue
        pid = p.get("product_id") or d.name
        for url in (p.get("images") or []):
            if not is_relevant(url):
                continue
            key = dedup_key(url)
            if key in by_key:
                cur_url, cur_pids = by_key[key]
                if "-360px-" in cur_url and "-690px-" in url:
                    cur_url = url
                if pid not in cur_pids:
                    cur_pids.append(pid)
                by_key[key] = (cur_url, cur_pids)
            else:
                by_key[key] = (url, [pid])
    return {url: pids for url, pids in by_key.values()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--parallel", type=int, default=PARALLELISM)
    ap.add_argument("--limit", type=int, default=None,
                    help="Only OCR the first N targets (debug)")
    args = ap.parse_args()

    targets = collect_targets()
    print(f"[ocr] {len(targets)} unique relevant images across products")

    cache = {} if args.force else load_cache()
    todo = []
    for url, pids in targets.items():
        if not args.force and url in cache and cache[url].get("ok"):
            continue
        todo.append((url, pids))
    if args.limit:
        todo = todo[:args.limit]

    print(f"[ocr] {len(todo)} to process")
    if not todo:
        print("[ocr] all cached; nothing to do")
        return 0

    t0 = time.perf_counter()
    ok = fail = 0
    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        futures = {ex.submit(ocr_one, url, pids): url for url, pids in todo}
        for fut in as_completed(futures):
            url = futures[fut]
            try:
                result = fut.result()
            except Exception as e:
                result = {"url": url, "hash": url_hash(url), "ok": False,
                          "error": f"crash:{type(e).__name__}: {e}"}
            cache[url] = result
            if result.get("ok"):
                ok += 1
            else:
                fail += 1
            done = ok + fail
            if done % 5 == 0 or done == len(todo):
                save_cache(cache)
            label = "OK" if result.get("ok") else "FAIL"
            n = result.get("n_chars", 0)
            err = result.get("error", "")
            print(f"  [{done}/{len(todo)}] {label:<4} {n:>5}c  {result.get('fname',''):<60}  {err}")

    save_cache(cache)
    elapsed = time.perf_counter() - t0
    print(f"\n[ocr] done in {elapsed:.1f}s — {ok} ok, {fail} failed")
    print(f"[ocr] cache: {CACHE_DIR} ({sum(1 for _ in CACHE_DIR.glob('*.txt'))} txt files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
