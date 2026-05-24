#!/usr/bin/env python3
"""Download every PDF linked from a scraped product, extract its text via
pypdf, and cache the result. The chunker (build_index.py) reads the cache
and emits one PDF chunk per (product, pdf) so the chatbot can quote MSDS,
dilution guides, owner's manuals, etc.

Outputs (under `pdf_cache/`):
  <hash>.txt    extracted text per unique PDF URL
  index.json    map of URL -> {hash, title, resource_type, language, n_pages, n_chars}

Re-runs only download/parse PDFs we haven't seen.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from curl_cffi import requests as cffi_requests

ROOT = Path(__file__).parent
INDEX_DB = ROOT / "index" / "catalog.sqlite"
CACHE_DIR = ROOT / "pdf_cache"
CACHE_DIR.mkdir(exist_ok=True)
CACHE_INDEX = CACHE_DIR / "index.json"

TIMEOUT = 90
IMPERSONATE = "chrome120"

# curl_cffi sessions aren't safe to share across threads.
_thread_local = threading.local()


def _session() -> cffi_requests.Session:
    s = getattr(_thread_local, "session", None)
    if s is None:
        s = cffi_requests.Session(impersonate=IMPERSONATE)
        _thread_local.session = s
    return s


def url_hash(url: str) -> str:
    return hashlib.sha1(url.encode()).hexdigest()[:16]


def load_cache() -> dict:
    if CACHE_INDEX.exists():
        return json.loads(CACHE_INDEX.read_text())
    return {}


def save_cache(cache: dict) -> None:
    CACHE_INDEX.write_text(json.dumps(cache, indent=2, ensure_ascii=False))


def fetch_pdf(url: str) -> bytes | None:
    try:
        r = _session().get(url, timeout=TIMEOUT)
        if r.status_code != 200:
            print(f"  [pdf] download failed {url[:80]}: HTTP {r.status_code}", file=sys.stderr)
            return None
        return r.content
    except Exception as e:
        print(f"  [pdf] download failed {url[:80]}: {e}", file=sys.stderr)
        return None


def extract_text(pdf_bytes: bytes) -> tuple[str, int]:
    """Return (text, n_pages). Empty text and 0 pages on failure."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(pdf_bytes))
        pages = []
        for p in reader.pages:
            try:
                pages.append(p.extract_text() or "")
            except Exception:
                pages.append("")
        return "\n\n".join(pages).strip(), len(reader.pages)
    except Exception as e:
        print(f"  [pdf] parse failed: {e}", file=sys.stderr)
        return "", 0


def process_one(url: str, title: str, resource_type: str, language: str) -> dict:
    h = url_hash(url)
    txt_path = CACHE_DIR / f"{h}.txt"
    pdf_bytes = fetch_pdf(url)
    if not pdf_bytes:
        return {"url": url, "hash": h, "ok": False, "error": "download_failed"}
    text, n_pages = extract_text(pdf_bytes)
    if not text:
        return {"url": url, "hash": h, "ok": False, "error": "parse_failed", "n_pages": n_pages}
    txt_path.write_text(text)
    return {
        "url": url,
        "hash": h,
        "title": title,
        "resource_type": resource_type,
        "language": language,
        "n_pages": n_pages,
        "n_chars": len(text),
        "ok": True,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="Re-download even cached PDFs")
    ap.add_argument("--parallel", type=int, default=6)
    args = ap.parse_args()

    if not INDEX_DB.exists():
        print(f"[pdf] missing {INDEX_DB} — run build_index.py first", file=sys.stderr)
        return 1

    con = sqlite3.connect(INDEX_DB)
    rows = con.execute(
        "SELECT DISTINCT url, title, resource_type, language FROM pdfs WHERE url IS NOT NULL"
    ).fetchall()
    con.close()

    cache = {} if args.force else load_cache()

    todo = []
    for url, title, rt, lang in rows:
        if not args.force and url in cache and cache[url].get("ok"):
            continue
        todo.append((url, title, rt, lang))

    print(f"[pdf] {len(rows)} unique PDFs total; {len(todo)} to fetch")
    if not todo:
        print("[pdf] all cached; nothing to do")
        return 0

    t0 = time.perf_counter()
    ok = fail = 0
    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        futures = {ex.submit(process_one, *args_): args_[0] for args_ in todo}
        for fut in as_completed(futures):
            url = futures[fut]
            try:
                result = fut.result()
            except Exception as e:
                result = {"url": url, "hash": url_hash(url), "ok": False, "error": str(e)}
            cache[url] = result
            if result.get("ok"):
                ok += 1
            else:
                fail += 1
            print(f"  [{ok+fail}/{len(todo)}] {'OK' if result.get('ok') else 'FAIL':<4} {result.get('n_chars', 0):>7} chars  {url[-70:]}")

    save_cache(cache)
    elapsed = time.perf_counter() - t0
    print(f"\n[pdf] done in {elapsed:.1f}s — {ok} ok, {fail} failed")
    print(f"[pdf] cache: {CACHE_DIR} ({sum(1 for _ in CACHE_DIR.glob('*.txt'))} txt files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
