#!/usr/bin/env python3
"""Build the Rufus catalog index from `scraped_data/`.

Produces three artifacts under `index/`:
  catalog.sqlite    SQLite db with products, siblings, badges, allergens, pdfs
                    — one row per product, plus child tables. Use for
                    deterministic lookup by code/sku/name before vector search.
  catalog.json      Flat JSON manifest (id/sku/name/brand/category/price/
                    availability/rating/url) for fast in-process scans.
  chunks.jsonl      One JSON object per retrieval chunk with metadata
                    (product_id, source_section, chunk_type). Drop-in for
                    embedding pipelines.

The chunk emitter mirrors `emit_chunks` in scrape_amway.py but tags each chunk
with structured metadata instead of joining them with `---`.
"""
from __future__ import annotations

import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).parent
SCRAPED = ROOT / "scraped_data"
OUT = ROOT / "index"
OUT.mkdir(exist_ok=True)

DB_PATH = OUT / "catalog.sqlite"
JSON_PATH = OUT / "catalog.json"
CHUNKS_PATH = OUT / "chunks.jsonl"
PDF_CACHE = ROOT / "pdf_cache"
PDF_INDEX = PDF_CACHE / "index.json"
IMG_CACHE = ROOT / "image_ocr_cache"
IMG_INDEX = IMG_CACHE / "index.json"
ADJ_CACHE = ROOT / "adjacent_cache"
ADJ_PAGES = ADJ_CACHE / "pages.jsonl"

# Cap each PDF's contribution so a 250 KB redemption-center listing doesn't
# overwhelm a single product's chunks. The chatbot keeps citations to URL
# anyway so users can click through.
PDF_TEXT_CAP = 8000
IMG_OCR_CAP = 4000
ADJ_PAGE_CAP = 6000


# ---------------- Product loaders ----------------

def iter_product_dirs() -> Iterable[Path]:
    for d in sorted(SCRAPED.iterdir()):
        if not d.is_dir():
            continue
        if d.name.startswith("_"):
            continue
        if not (d / "product.json").exists():
            continue
        yield d


def load_product(d: Path) -> tuple[dict, list[dict], list[dict]]:
    p = json.loads((d / "product.json").read_text())
    reviews = json.loads((d / "reviews.json").read_text()) if (d / "reviews.json").exists() else []
    questions = json.loads((d / "questions.json").read_text()) if (d / "questions.json").exists() else []
    return p, reviews, questions


# ---------------- Schema ----------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS products (
    product_id TEXT PRIMARY KEY,
    sku TEXT,
    name TEXT,
    brand TEXT,
    price REAL,
    currency TEXT,
    availability TEXT,
    rating_avg REAL,
    rating_count INTEGER,
    review_count INTEGER,
    qa_count INTEGER,
    short_description TEXT,
    url TEXT,
    has_facts INTEGER,
    has_ingredient_table INTEGER,
    has_competitive_table INTEGER,
    sibling_count INTEGER,
    pdf_count INTEGER,
    image_count INTEGER
);
CREATE INDEX IF NOT EXISTS idx_products_brand ON products(brand);
CREATE INDEX IF NOT EXISTS idx_products_sku ON products(sku);
CREATE INDEX IF NOT EXISTS idx_products_name ON products(name);

CREATE TABLE IF NOT EXISTS siblings (
    product_id TEXT,
    sibling_code TEXT,
    label TEXT,
    is_selected INTEGER,
    PRIMARY KEY (product_id, sibling_code),
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);

CREATE TABLE IF NOT EXISTS badges (
    product_id TEXT,
    badge TEXT,
    PRIMARY KEY (product_id, badge)
);

CREATE TABLE IF NOT EXISTS allergens (
    product_id TEXT,
    allergen TEXT,
    PRIMARY KEY (product_id, allergen)
);

CREATE TABLE IF NOT EXISTS pdfs (
    product_id TEXT,
    url TEXT,
    title TEXT,
    resource_type TEXT,
    language TEXT,
    PRIMARY KEY (product_id, url)
);

CREATE TABLE IF NOT EXISTS facts (
    product_id TEXT,
    key TEXT,
    value TEXT,
    source TEXT,  -- 'regex' or 'llm'
    PRIMARY KEY (product_id, key, source)
);

CREATE VIRTUAL TABLE IF NOT EXISTS products_fts USING fts5(
    product_id UNINDEXED,
    name,
    brand,
    short_description,
    long_description,
    badge_titles
);
"""


def _to_float(v: Any) -> float | None:
    if v in (None, ""):
        return None
    try:
        return float(str(v).replace(",", ""))
    except ValueError:
        return None


def insert_product(con: sqlite3.Connection, p: dict, n_reviews: int, n_questions: int) -> None:
    facts = p.get("facts") or {}
    tables = p.get("tables") or []
    has_competitive = any(t.get("section") == "competitiveInfo" and t.get("rows") for t in tables)
    con.execute(
        """INSERT OR REPLACE INTO products VALUES (
              :product_id,:sku,:name,:brand,:price,:currency,:availability,
              :rating_avg,:rating_count,:review_count,:qa_count,
              :short_description,:url,
              :has_facts,:has_ingredient_table,:has_competitive_table,
              :sibling_count,:pdf_count,:image_count
            )""",
        {
            "product_id": p["product_id"],
            "sku": p.get("sku"),
            "name": p.get("name"),
            "brand": p.get("brand"),
            "price": _to_float(p.get("price")),
            "currency": p.get("currency"),
            "availability": p.get("availability"),
            "rating_avg": _to_float(p.get("rating_avg")),
            "rating_count": p.get("rating_count"),
            "review_count": n_reviews,
            "qa_count": n_questions,
            "short_description": p.get("short_description"),
            "url": p.get("url"),
            "has_facts": 1 if facts else 0,
            "has_ingredient_table": 1 if p.get("ingredient_table") else 0,
            "has_competitive_table": 1 if has_competitive else 0,
            "sibling_count": len(p.get("siblings") or []),
            "pdf_count": len(p.get("pdfs") or []),
            "image_count": len(p.get("images") or []),
        },
    )

    pid = p["product_id"]
    con.executemany(
        "INSERT OR REPLACE INTO siblings VALUES (?,?,?,?)",
        [(pid, s.get("code"), s.get("label"), 1 if s.get("selected") else 0)
         for s in (p.get("siblings") or []) if s.get("code")],
    )
    con.executemany(
        "INSERT OR REPLACE INTO badges VALUES (?,?)",
        [(pid, b) for b in (p.get("badges") or [])],
    )
    con.executemany(
        "INSERT OR REPLACE INTO allergens VALUES (?,?)",
        [(pid, a) for a in (p.get("allergens") or [])],
    )
    con.executemany(
        "INSERT OR REPLACE INTO pdfs VALUES (?,?,?,?,?)",
        [(pid, t.get("url"), t.get("title"), t.get("resource_type"), t.get("language"))
         for t in (p.get("pdfs_typed") or []) if t.get("url")],
    )
    con.executemany(
        "INSERT OR REPLACE INTO facts VALUES (?,?,?,?)",
        [(pid, k, json.dumps(v) if not isinstance(v, (str, int, float)) else str(v), "regex")
         for k, v in facts.items()],
    )
    facts_llm = {k: v for k, v in (p.get("facts_llm") or {}).items() if not k.startswith("_")}
    con.executemany(
        "INSERT OR REPLACE INTO facts VALUES (?,?,?,?)",
        [(pid, k, json.dumps(v) if not isinstance(v, (str, int, float)) else str(v), "llm")
         for k, v in facts_llm.items()],
    )

    badge_titles = " ".join(p.get("badge_titles") or [])
    con.execute(
        "INSERT INTO products_fts (product_id, name, brand, short_description, long_description, badge_titles) VALUES (?,?,?,?,?,?)",
        (
            pid,
            p.get("name") or "",
            p.get("brand") or "",
            p.get("short_description") or "",
            (p.get("long_description") or "")[:5000],
            badge_titles,
        ),
    )


# ---------------- PDF cache lookup ----------------

_PDF_CACHE: dict | None = None
_IMG_CACHE: dict | None = None  # url -> entry from image_ocr_cache/index.json
_IMG_BY_PID: dict[str, list[dict]] | None = None

def _pdf_cache_index() -> dict:
    global _PDF_CACHE
    if _PDF_CACHE is None:
        _PDF_CACHE = json.loads(PDF_INDEX.read_text()) if PDF_INDEX.exists() else {}
    return _PDF_CACHE


def _img_cache_index() -> dict:
    global _IMG_CACHE
    if _IMG_CACHE is None:
        _IMG_CACHE = json.loads(IMG_INDEX.read_text()) if IMG_INDEX.exists() else {}
    return _IMG_CACHE


def _img_by_pid() -> dict[str, list[dict]]:
    """Reverse-index the image OCR cache: product_id -> [entry, ...]."""
    global _IMG_BY_PID
    if _IMG_BY_PID is None:
        _IMG_BY_PID = {}
        for url, entry in _img_cache_index().items():
            if not entry.get("ok"):
                continue
            for pid in entry.get("source_pids") or []:
                _IMG_BY_PID.setdefault(str(pid), []).append({**entry, "url": url})
    return _IMG_BY_PID


# ---------------- Chunk emission with metadata ----------------

def chunks_for(p: dict, reviews: list[dict], questions: list[dict]) -> Iterable[dict]:
    pid = p["product_id"]
    base = {
        "product_id": pid,
        "product_name": p.get("name"),
        "brand": p.get("brand"),
        "url": p.get("url"),
    }

    def emit(chunk_type: str, section: str, text: str, **extra: Any) -> dict:
        return {**base, "chunk_type": chunk_type, "section": section, "text": text.strip(), **extra}

    # Header
    head = [f"Product: {p.get('name') or ''}"]
    if p.get("brand"):
        head.append(f"Brand: {p['brand']}")
    if p.get("sku"):
        head.append(f"SKU: {p['sku']}")
    if p.get("price"):
        head.append(f"Price: {p['price']} {(p.get('currency') or '').strip()}".strip())
    if p.get("availability"):
        head.append(f"Availability: {p['availability']}")
    yield emit("header", "header", "\n".join(head))

    if p.get("short_description"):
        yield emit("description", "summary", f"Summary: {p['short_description']}")
    if p.get("long_description"):
        yield emit("description", "long_description", p["long_description"])

    if p.get("badges"):
        # Prefer human badge_titles if available; fall back to slug titlecase.
        labels = p.get("badge_titles") or [b.replace("_", " ").title() for b in p["badges"]]
        yield emit("badges", "badges", "Product certifications/badges: " + ", ".join(labels))

    if p.get("allergens"):
        yield emit("allergens", "allergens", "Contains allergens: " + ", ".join(p["allergens"]))

    comp = p.get("compatibility") or {}
    if comp.get("flags") or comp.get("restrictions"):
        flag_labels = {
            "he_compatible": "Compatible with HE (high-efficiency) washing machines",
            "septic_safe": "Safe for septic systems",
            "safe_on_colors": "Safe to use on colored fabrics",
            "biodegradable": "Biodegradable",
            "phosphate_free": "Phosphate-free",
            "chlorine_free": "Chlorine-free",
            "dermatologist_tested": "Dermatologist tested",
            "allergy_tested": "Allergy tested",
            "all_skin_types": "Suitable for all skin types",
        }
        parts = []
        if comp.get("flags"):
            for f in comp["flags"]:
                parts.append("- " + flag_labels.get(f, f.replace("_", " ").title()))
        if comp.get("restrictions"):
            for r in comp["restrictions"]:
                parts.append(f"- Restriction: {r}")
        yield emit("compatibility", "compatibility", "Compatibility & restrictions:\n" + "\n".join(parts))

    facts = p.get("facts") or {}
    if facts:
        fact_lines = [f"{k}: {v}" for k, v in facts.items()]
        yield emit("facts", "facts", "Key facts:\n" + "\n".join(fact_lines))

    facts_llm = {k: v for k, v in (p.get("facts_llm") or {}).items() if not k.startswith("_")}
    # Skip keys already covered by the regex layer to avoid duplicate chunks.
    facts_llm_only = {k: v for k, v in facts_llm.items() if k not in facts}
    if facts_llm_only:
        fact_lines = []
        for k, v in facts_llm_only.items():
            if k == "pregnancy_warning" and v is True:
                fact_lines.append("pregnancy_warning: YES — page contains a pregnancy/nursing warning advising consultation with a healthcare professional")
            elif k == "pregnancy_warning" and v is False:
                fact_lines.append("pregnancy_warning: NO pregnancy warning is shown on the page")
            elif k == "primary_use":
                fact_lines.append(f"primary_use: {v}")
            else:
                fact_lines.append(f"{k}: {v}")
        yield emit("facts_llm", "facts", "Additional structured facts (extracted from page text):\n" + "\n".join(fact_lines))

    if p.get("siblings"):
        sib_lines = [
            f"- {s.get('label')} (code {s.get('code')}){' [selected]' if s.get('selected') else ''}"
            for s in p["siblings"]
        ]
        yield emit("siblings", "siblings", f"Sibling variants ({len(p['siblings'])}):\n" + "\n".join(sib_lines))

    if p.get("pdfs_typed"):
        pdf_lines = [
            f"- [{t.get('resource_type')}/{t.get('language')}] {t.get('title')}: {t.get('url')}"
            for t in p["pdfs_typed"]
        ]
        yield emit("pdfs", "resources", "Resources (PDFs):\n" + "\n".join(pdf_lines))

        # Emit one chunk per PDF whose text we've extracted to disk. English first
        # so retrieval prefers it over the Spanish duplicate. Skip Spanish unless
        # the user asks for it; skip overly-large redemption-center listings.
        pdf_cache_index = _pdf_cache_index()
        for t in p["pdfs_typed"]:
            url = t.get("url")
            if not url:
                continue
            entry = pdf_cache_index.get(url)
            if not entry or not entry.get("ok"):
                continue
            text = (PDF_CACHE / f"{entry['hash']}.txt").read_text()
            text = text.strip()
            if not text:
                continue
            if len(text) > PDF_TEXT_CAP:
                text = text[:PDF_TEXT_CAP].rsplit("\n", 1)[0] + "\n[...truncated]"
            head = f"PDF [{t.get('resource_type')}/{t.get('language')}] {t.get('title')}\nSource: {url}\n\n"
            yield emit("pdf_text", t.get("resource_type") or "pdf", head + text)

    # Image OCR: text Flash transcribed from product photos (often supplement-fact
    # panels, dosing tables, side-by-side comparisons that aren't in the HTML).
    img_entries = _img_by_pid().get(pid, [])
    for entry in img_entries:
        h = entry.get("hash")
        if not h:
            continue
        txt_path = IMG_CACHE / f"{h}.txt"
        if not txt_path.exists():
            continue
        text = txt_path.read_text().strip()
        if not text or text.upper() == "NONE":
            continue
        if len(text) > IMG_OCR_CAP:
            text = text[:IMG_OCR_CAP].rsplit("\n", 1)[0] + "\n[...truncated]"
        head = f"Image OCR — {entry.get('fname')}\nSource: {entry.get('url')}\n\n"
        yield emit("image_ocr", "image_ocr", head + text, image_url=entry.get("url"))

    if p.get("ingredient_table"):
        rows = [", ".join(f"{k}={v}" for k, v in row.items()) for row in p["ingredient_table"]]
        yield emit("ingredient_table", "ingredients", "Ingredients table:\n" + "\n".join(rows))

    for tbl in (p.get("tables") or []):
        if tbl.get("section") == "ingredients":
            continue
        if not tbl.get("rows"):
            continue
        header_str = " | ".join(tbl.get("headers") or [])
        row_lines = [" | ".join(r) for r in tbl["rows"]]
        body = (header_str + "\n" + "\n".join(row_lines)).strip()
        yield emit("table", tbl.get("section") or "table", f"Table [{tbl.get('section')}]:\n{body}")

    if p.get("claims"):
        yield emit("claims", "disclaimers", "Disclaimers/Claims:\n" + "\n".join(p["claims"]))

    for a in (p.get("accordions") or []):
        text = (a.get("text") or "").strip()
        if len(text) > 30:
            yield emit("accordion", a.get("id") or "accordion", f"[{a.get('title') or a.get('id')}]\n{text}")

    if p.get("rating_avg") is not None and p.get("rating_count"):
        yield emit("rating_summary", "rating", f"Customer rating: {p['rating_avg']:.2f}/5 from {p['rating_count']} reviews")

    for r in reviews:
        title = (r.get("title") or "").strip()
        content = (r.get("content") or "").strip()
        score = r.get("score")
        if not content and not title:
            continue
        verified = bool(r.get("verified_buyer"))
        yield emit(
            "review", "reviews",
            f"Review (★{score}): {title}\n{content}".strip(),
            review_id=r.get("id"),
            score=score,
            verified_buyer=verified,
        )

    for q in questions:
        qtext = (q.get("content") or q.get("question") or "").strip()
        for a in (q.get("answers") or []):
            atext = (a.get("content") or a.get("answer") or "").strip()
            if qtext and atext:
                yield emit(
                    "qa", "qa",
                    f"Q: {qtext}\nA: {atext}",
                    question_id=q.get("id"),
                    answer_id=a.get("id"),
                    answer_by=a.get("user_type"),
                )


# ---------------- Driver ----------------

def main() -> int:
    DB_PATH.unlink(missing_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.executescript(SCHEMA)
    con.execute("DELETE FROM products_fts")  # virtual tables ignore IF NOT EXISTS for clearing

    catalog: list[dict] = []
    chunk_count = 0
    review_total = 0
    with CHUNKS_PATH.open("w") as cf:
        for d in iter_product_dirs():
            try:
                p, reviews, questions = load_product(d)
            except Exception as e:
                print(f"[index] skip {d.name}: {e}", file=sys.stderr)
                continue
            insert_product(con, p, len(reviews), len(questions))
            review_total += len(reviews)

            facts_llm = p.get("facts_llm") or {}
            catalog.append({
                "product_id": p["product_id"],
                "sku": p.get("sku"),
                "name": p.get("name"),
                "brand": p.get("brand"),
                "price": _to_float(p.get("price")),
                "currency": p.get("currency"),
                "availability": p.get("availability"),
                "rating_avg": _to_float(p.get("rating_avg")),
                "rating_count": p.get("rating_count"),
                "review_count": len(reviews),
                "url": p.get("url"),
                "badges": p.get("badges") or [],
                "siblings_count": len(p.get("siblings") or []),
                "primary_use": facts_llm.get("primary_use"),
            })

            for chunk in chunks_for(p, reviews, questions):
                if not chunk["text"]:
                    continue
                cf.write(json.dumps(chunk, ensure_ascii=False, default=str) + "\n")
                chunk_count += 1

        # Adjacent pages (help center, Insider blog, policy landing pages)
        # are not tied to any product. Emit them with a synthetic product_id
        # so retrieval treats them like any other chunk.
        adj_count = 0
        if ADJ_PAGES.exists():
            for line in ADJ_PAGES.read_text().splitlines():
                if not line.strip():
                    continue
                page = json.loads(line)
                text = (page.get("text") or "").strip()
                if not text:
                    continue
                if len(text) > ADJ_PAGE_CAP:
                    text = text[:ADJ_PAGE_CAP].rsplit("\n", 1)[0] + "\n[...truncated]"
                kind = page.get("kind") or "adjacent"
                title = page.get("title") or ""
                head = f"{title}\nSource: {page.get('url')}\n\n"
                cf.write(json.dumps({
                    "product_id": f"_adj_{kind}",
                    "product_name": title,
                    "brand": None,
                    "url": page.get("url"),
                    "chunk_type": "adjacent",
                    "section": kind,
                    "text": head + text,
                }, ensure_ascii=False, default=str) + "\n")
                chunk_count += 1
                adj_count += 1

    con.commit()
    n_products = con.execute("SELECT COUNT(*) FROM products").fetchone()[0]
    n_brands = con.execute("SELECT COUNT(DISTINCT brand) FROM products WHERE brand IS NOT NULL").fetchone()[0]
    con.close()

    JSON_PATH.write_text(json.dumps(catalog, indent=2, ensure_ascii=False, default=str))

    print(f"[index] products: {n_products}  brands: {n_brands}")
    print(f"[index] reviews indexed: {review_total}")
    print(f"[index] adjacent pages: {adj_count}")
    print(f"[index] chunks emitted: {chunk_count}")
    print(f"[index] artifacts:")
    print(f"        {DB_PATH}")
    print(f"        {JSON_PATH}")
    print(f"        {CHUNKS_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
