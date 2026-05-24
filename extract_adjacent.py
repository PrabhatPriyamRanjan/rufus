#!/usr/bin/env python3
"""Crawl Amway help / policy / Insider blog pages that aren't product PDPs.

These give the chatbot a way to answer questions like "what's the DITTO
program?", "what's the Amway promise?", "how do returns work?", which
have no product context. Output is dropped into a flat shape that
build_index.py can pick up and embed alongside product chunks.

Sources:
  - Amway promise / DITTO landing pages (same TLS path as PDPs).
  - support.amway.com Help Center articles linked from the homepage.
  - Insider blog hubs + every linked article (recursive 1 hop).

Outputs (under `adjacent_cache/`):
  pages.jsonl     One JSON object per page: url, title, kind, text.
  index.json      url -> {hash, ok, n_chars, error?, kind, title}.

Re-runs only re-fetch URLs that aren't cached or have ok=False.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from bs4 import BeautifulSoup
from curl_cffi import requests as cffi_requests

ROOT = Path(__file__).parent
CACHE_DIR = ROOT / "adjacent_cache"
CACHE_DIR.mkdir(exist_ok=True)
CACHE_INDEX = CACHE_DIR / "index.json"
PAGES_PATH = CACHE_DIR / "pages.jsonl"

TIMEOUT = 30
IMPERSONATE = "chrome120"
PARALLELISM = 4

# Static known-good pages.
STATIC_URLS: list[tuple[str, str]] = [
    ("https://www.amway.com/amway-promise", "amway_promise"),
    ("https://www.amway.com/en_US/ditto", "ditto"),
    ("https://www.amway.com/amway-insider", "insider_hub"),
]

# Insider hub pages we'll expand recursively (one hop).
INSIDER_HUBS = [
    "https://www.amway.com/amway-insider/common-questions",
    "https://www.amway.com/amway-insider/making-money",
    "https://www.amway.com/amway-insider/products",
    "https://www.amway.com/amway-insider/registration/how-to-become-amway-independent-business-owner",
]

# support.amway.com homepage — discover articles via regex.
SUPPORT_HOME = "https://support.amway.com/hc/en-us"

_thread_local = threading.local()


def _session() -> cffi_requests.Session:
    s = getattr(_thread_local, "session", None)
    if s is None:
        s = cffi_requests.Session(impersonate=IMPERSONATE)
        # warm up
        try:
            s.get("https://www.amway.com/en_US", timeout=TIMEOUT)
        except Exception:
            pass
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


def extract_text(html: str) -> tuple[str, str]:
    """Return (title, body_text). Strips scripts/styles/nav/footer."""
    soup = BeautifulSoup(html, "html.parser")
    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()

    for sel in ["script", "style", "nav", "noscript", "header", "footer", "form", "iframe"]:
        for tag in soup.select(sel):
            tag.decompose()

    main = (
        soup.select_one("main")
        or soup.select_one("article")
        or soup.select_one('[role="main"]')
        or soup.body
        or soup
    )
    text = main.get_text("\n", strip=True)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return title, text


def fetch_page(url: str, kind: str) -> dict:
    h = url_hash(url)
    try:
        r = _session().get(url, timeout=TIMEOUT, allow_redirects=True)
    except Exception as e:
        return {"url": url, "hash": h, "ok": False, "kind": kind,
                "error": f"download:{type(e).__name__}: {e}"}
    if r.status_code != 200:
        return {"url": url, "hash": h, "ok": False, "kind": kind,
                "error": f"http_{r.status_code}"}
    if "captcha-delivery" in r.text:
        return {"url": url, "hash": h, "ok": False, "kind": kind,
                "error": "captcha"}

    title, text = extract_text(r.text)
    if len(text) < 200:
        return {"url": url, "hash": h, "ok": False, "kind": kind,
                "error": "too_short", "n_chars": len(text)}

    txt_path = CACHE_DIR / f"{h}.txt"
    txt_path.write_text(text)

    return {
        "url": url,
        "final_url": r.url,
        "hash": h,
        "ok": True,
        "kind": kind,
        "title": title,
        "n_chars": len(text),
    }


def discover_insider() -> list[tuple[str, str]]:
    """Return [(url, kind), ...] for insider blog articles."""
    out: dict[str, str] = {}
    for hub in INSIDER_HUBS:
        try:
            r = _session().get(hub, timeout=TIMEOUT, allow_redirects=True)
        except Exception:
            continue
        if r.status_code != 200 or "captcha-delivery" in r.text:
            continue
        out[hub] = "insider_hub"
        for path in re.findall(r'href="(/amway-insider/[^"]+?)"', r.text):
            full = "https://www.amway.com" + path
            if full not in out:
                out[full] = "insider_article"
    return list(out.items())


def discover_support() -> list[tuple[str, str]]:
    """Return [(url, kind), ...] for support.amway.com articles."""
    out: dict[str, str] = {SUPPORT_HOME: "support_home"}
    try:
        r = _session().get(SUPPORT_HOME, timeout=TIMEOUT, allow_redirects=True)
    except Exception:
        return list(out.items())
    if r.status_code != 200:
        return list(out.items())
    for path in re.findall(r"/hc/en-us/(?:articles|sections|categories)/[^\"'\s<>]+", r.text):
        full = "https://support.amway.com" + path
        if full not in out:
            out[full] = "support_article"
    return list(out.items())


def collect_targets() -> list[tuple[str, str]]:
    targets: dict[str, str] = {url: kind for url, kind in STATIC_URLS}
    for url, kind in discover_insider():
        targets.setdefault(url, kind)
    for url, kind in discover_support():
        targets.setdefault(url, kind)
    return list(targets.items())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--parallel", type=int, default=PARALLELISM)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    print("[adjacent] discovering URLs...")
    targets = collect_targets()
    print(f"[adjacent] {len(targets)} candidate URLs")

    cache = {} if args.force else load_cache()
    todo = []
    for url, kind in targets:
        if not args.force and url in cache and cache[url].get("ok"):
            continue
        todo.append((url, kind))
    if args.limit:
        todo = todo[:args.limit]

    print(f"[adjacent] {len(todo)} to fetch")
    if not todo:
        print("[adjacent] all cached")
        # Still rewrite pages.jsonl from cache below.

    if todo:
        ok = fail = 0
        with ThreadPoolExecutor(max_workers=args.parallel) as ex:
            futures = {ex.submit(fetch_page, url, kind): url for url, kind in todo}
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
                err = result.get("error", "")
                title = (result.get("title") or "")[:50]
                print(f"  [{done}/{len(todo)}] {'OK' if result.get('ok') else 'FAIL':<4} {result.get('n_chars', 0):>6}c  {title:<50}  {err}  {url[-80:]}")

        save_cache(cache)
        print(f"\n[adjacent] {ok} ok, {fail} failed")

    # Materialize pages.jsonl from cache (used by build_index.py).
    n = 0
    with PAGES_PATH.open("w") as out:
        for url, entry in cache.items():
            if not entry.get("ok"):
                continue
            txt_path = CACHE_DIR / f"{entry['hash']}.txt"
            if not txt_path.exists():
                continue
            text = txt_path.read_text()
            out.write(json.dumps({
                "url": url,
                "kind": entry.get("kind"),
                "title": entry.get("title") or "",
                "text": text,
            }, ensure_ascii=False) + "\n")
            n += 1
    print(f"[adjacent] wrote {PAGES_PATH} ({n} pages)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
