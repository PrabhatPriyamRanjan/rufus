#!/usr/bin/env python3
"""Rufus — catalog-wide chatbot over the Amway US scrape.

Retrieval pipeline:
  1. If the question names a specific product (by code or fuzzy name match
     via SQLite FTS), restrict vector search to chunks for that product.
  2. Otherwise, do an open vector search across the full catalog.
  3. Optional chunk_type filter (e.g. ask only against `facts`/`facts_llm`/
     `claims` for safety questions, or only against `review` for sentiment).
  4. Build a context window with citations and call Gemini Flash via Vertex.

Usage:
  venv/bin/python rufus.py "How much caffeine is in XS Energy Drink?"
  venv/bin/python rufus.py                       # interactive REPL
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import textwrap
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from google import genai
from google.genai import types
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).parent
INDEX_DIR = ROOT / "index"
DB_PATH = INDEX_DIR / "catalog.sqlite"
VEC_PATH = INDEX_DIR / "vectors.faiss"
META_PATH = INDEX_DIR / "vectors.meta.jsonl"

EMBED_MODEL = "all-MiniLM-L6-v2"
PROJECT_ID = os.environ.get("VERTEX_PROJECT_ID", "")
LOCATION = os.environ.get("VERTEX_LOCATION", "us-central1")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

TOP_K_DEFAULT = 8
TOP_K_PRODUCT_FOCUSED = 12  # more chunks when scoped to one product
MAX_CONTEXT_CHARS = 12000


# --- Loaders ---

@dataclass
class RetrievalState:
    embed_model: SentenceTransformer
    faiss_index: faiss.Index
    metas: list[dict]
    db: sqlite3.Connection
    gemini: genai.Client
    product_to_indices: dict[str, list[int]]


def load_state() -> RetrievalState:
    if not VEC_PATH.exists() or not META_PATH.exists() or not DB_PATH.exists():
        print(f"[rufus] missing index artifacts under {INDEX_DIR} — run build_index.py + build_embeddings.py", file=sys.stderr)
        sys.exit(1)
    print("[rufus] loading FAISS index + metadata...", file=sys.stderr)
    faiss_index = faiss.read_index(str(VEC_PATH))
    metas: list[dict] = []
    with META_PATH.open() as f:
        for line in f:
            metas.append(json.loads(line))
    if len(metas) != faiss_index.ntotal:
        print(f"[rufus] WARNING: meta count {len(metas)} != index size {faiss_index.ntotal}", file=sys.stderr)
    print(f"[rufus] loaded {faiss_index.ntotal} vectors", file=sys.stderr)
    product_to_indices: dict[str, list[int]] = {}
    for i, m in enumerate(metas):
        pid = m.get("product_id")
        if pid:
            product_to_indices.setdefault(pid, []).append(i)
    print(f"[rufus] indexed {len(product_to_indices)} products", file=sys.stderr)
    print(f"[rufus] loading embed model {EMBED_MODEL}...", file=sys.stderr)
    embed_model = SentenceTransformer(EMBED_MODEL)
    db = sqlite3.connect(DB_PATH, check_same_thread=False)
    gemini = genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)
    return RetrievalState(embed_model, faiss_index, metas, db, gemini, product_to_indices)


# --- Product disambiguation ---

_CODE_PAT = re.compile(r"\b([A-Z]?\d{4,7}[A-Z]?)\b")


_OPEN_PHRASES = (
    "what's a good", "what is a good", "which product", "which products",
    "recommend", "any product", "any products",
    "best for", "all products", "do you have",
)


def find_product_focus(state: RetrievalState, question: str) -> dict | None:
    """If the question clearly names a specific product, return its row.

    Strategy: explicit codes first (`100070`, `A4300`); otherwise SQLite FTS
    over name/brand/short_description and only return a focus when the top
    hit is unambiguously dominant. Never focus on open/comparison questions.
    """
    for m in _CODE_PAT.finditer(question.upper()):
        code = m.group(1)
        row = state.db.execute(
            "SELECT product_id, name, brand FROM products WHERE product_id=? OR sku=?",
            (code, code),
        ).fetchone()
        if row:
            return {"product_id": row[0], "name": row[1], "brand": row[2], "via": "code"}

    q_lower = question.lower()
    if any(phrase in q_lower for phrase in _OPEN_PHRASES):
        return None

    # FTS over name/brand. Use a tokenized form so partial matches work.
    fts_query = _build_fts_query(question)
    if not fts_query:
        return None
    try:
        rows = state.db.execute(
            """SELECT p.product_id, p.name, p.brand,
                      bm25(products_fts) AS score
               FROM products_fts
               JOIN products p ON p.product_id = products_fts.product_id
               WHERE products_fts MATCH ?
               ORDER BY score
               LIMIT 5""",
            (fts_query,),
        ).fetchall()
    except sqlite3.OperationalError:
        return None
    if not rows:
        return None
    top = rows[0]
    # Require the top hit's name (or brand) to actually appear in the question
    # before we restrict retrieval to it. Otherwise the question is generic.
    name = (top[1] or "").lower()
    brand = (top[2] or "").lower()
    name_tokens = set(re.findall(r"[a-z][a-z0-9]{2,}", name))
    brand_tokens = set(re.findall(r"[a-z][a-z0-9]{2,}", brand))
    q_tokens = set(re.findall(r"[a-z][a-z0-9]{2,}", q_lower))
    name_overlap = len(name_tokens & q_tokens)
    if name_overlap < 2 and not (brand_tokens & q_tokens and name_overlap >= 1):
        return None
    # And require a clear margin over rank #2 (BM25 scores are negative;
    # smaller = better, so #2 - #1 should be > ~1.0 to be meaningful).
    if len(rows) >= 2 and (rows[1][3] - top[3]) < 1.0:
        return None
    return {"product_id": top[0], "name": top[1], "brand": top[2], "via": "fts"}


def find_focus_candidates(state: RetrievalState, question: str, *, max_n: int = 4, max_gap: float = 6.0) -> list[dict]:
    """Return up to N near-tied product candidates that pass the name-overlap test.

    Used for comparison questions where multiple Amway products legitimately match
    the question's terms (e.g. "XS Variety Case" matches both 127070 and 127071).
    """
    fts_query = _build_fts_query(question)
    if not fts_query:
        return []
    try:
        rows = state.db.execute(
            """SELECT p.product_id, p.name, p.brand,
                      bm25(products_fts) AS score
               FROM products_fts
               JOIN products p ON p.product_id = products_fts.product_id
               WHERE products_fts MATCH ?
               ORDER BY score
               LIMIT 8""",
            (fts_query,),
        ).fetchall()
    except sqlite3.OperationalError:
        return []
    q_lower = question.lower()
    q_tokens = set(re.findall(r"[a-z][a-z0-9]{2,}", q_lower))
    out: list[dict] = []
    if not rows:
        return out
    top_score = rows[0][3]
    for r in rows[:max_n]:
        name = (r[1] or "").lower()
        brand = (r[2] or "").lower()
        name_tokens = set(re.findall(r"[a-z][a-z0-9]{2,}", name))
        brand_tokens = set(re.findall(r"[a-z][a-z0-9]{2,}", brand))
        overlap = len(name_tokens & q_tokens)
        if overlap < 2 and not (brand_tokens & q_tokens and overlap >= 1):
            continue
        # Within max_gap BM25 of the top → "close enough to be ambiguous".
        if (r[3] - top_score) > max_gap:
            break
        out.append({"product_id": r[0], "name": r[1], "brand": r[2], "via": "fts"})
    return out


def _build_fts_query(text: str) -> str:
    """Tokenize free text into an FTS5 OR query, ignoring tiny/common words.

    Drops generic question words and product-jargon nouns that match too many
    products (supplement/facts/panel hit every Nutrilite description).
    """
    stop = {
        "the", "is", "a", "an", "of", "and", "or", "to", "for", "in", "on", "with",
        "what", "how", "much", "many", "does", "do", "can", "i", "should", "you",
        "amway", "product", "products",
        # Generic descriptors that match nearly every PDP — keep proper nouns only.
        "show", "tell", "say", "says", "give", "make", "use", "used", "using",
        "supplement", "supplements", "fact", "facts", "panel", "panels",
        "ingredient", "ingredients", "nutrition", "nutritional",
        "warning", "warnings", "review", "reviews",
        "compatible", "compatibility", "safe", "good", "best", "better",
        "about", "describe", "overview",
        "dose", "dosage", "serving", "servings", "size", "sizes",
        "any", "all", "list",
    }
    toks = [t for t in re.findall(r"[A-Za-z][A-Za-z0-9'-]{2,}", text) if t.lower() not in stop]
    if not toks:
        return ""
    # Quote each token so FTS5 doesn't treat hyphens/apostrophes as operators.
    return " OR ".join(f'"{t}"' for t in toks[:8])


# --- Vector retrieval ---

def vector_search(
    state: RetrievalState,
    question: str,
    *,
    k: int = TOP_K_DEFAULT,
    product_id: str | None = None,
    product_ids: list[str] | None = None,
    chunk_types: list[str] | None = None,
) -> list[tuple[float, dict]]:
    qvec = state.embed_model.encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype("float32")

    # Build the focused index set: a single product, an explicit list (e.g. a
    # product + its siblings for variant/flavor questions), or the whole catalog.
    pid_set: list[str] = []
    if product_ids:
        pid_set = [p for p in product_ids if p]
    elif product_id:
        pid_set = [product_id]

    if pid_set:
        idxs: list[int] = []
        for pid in pid_set:
            idxs.extend(state.product_to_indices.get(pid, []))
        if not idxs:
            return []
        idxs_arr = np.array(idxs, dtype="int64")
        vecs = state.faiss_index.reconstruct_batch(idxs_arr)
        scores = (vecs @ qvec[0]).tolist()
        scored = list(zip(scores, idxs))
        scored.sort(key=lambda x: -x[0])
        out: list[tuple[float, dict]] = []
        for s, i in scored:
            m = state.metas[i]
            if chunk_types and m.get("chunk_type") not in chunk_types:
                continue
            out.append((s, m))
            if len(out) >= k:
                break
        return out

    # Open search across the full catalog. Oversample then filter by chunk_types.
    over = max(k * 12, 64) if chunk_types else k
    over = min(over, state.faiss_index.ntotal)
    scores, idxs = state.faiss_index.search(qvec, over)

    out: list[tuple[float, dict]] = []
    for s, i in zip(scores[0].tolist(), idxs[0].tolist()):
        if i < 0 or i >= len(state.metas):
            continue
        m = state.metas[i]
        if chunk_types and m.get("chunk_type") not in chunk_types:
            continue
        out.append((s, m))
        if len(out) >= k:
            break
    return out


def diversify(hits: list[tuple[float, dict]], max_per_type: int = 3) -> list[tuple[float, dict]]:
    """Cap per-chunk_type so reviews don't crowd out the typed-fact chunks."""
    counts: dict[str, int] = {}
    out: list[tuple[float, dict]] = []
    for s, m in hits:
        ct = m.get("chunk_type") or ""
        if counts.get(ct, 0) >= max_per_type and ct == "review":
            continue
        out.append((s, m))
        counts[ct] = counts.get(ct, 0) + 1
    return out


# --- Family / comparison detection ---

_FAMILY_PHRASES = (
    "flavor", "flavors", "flavour", "flavours",
    "variant", "variants", "varieties",
    "shade", "shades", "scent", "scents",
    "which one", "which xs", "which size", "which flavor",
    "all the", "all flavors", "all sizes",
    "caffeine-free", "caffeine free", "sugar-free", "sugar free",
    "decaf",
)

_COMPARE_PHRASES = (
    " vs ", " vs.", "versus", "compare", "comparison", "compared to",
    "difference between", "differences between",
)

_AGG_PHRASES = (
    "most popular", "most reviewed", "most-reviewed", "top rated", "top-rated",
    "highest rated", "highest-rated", "best rated", "best-rated", "highest reviewed",
    "best selling", "best-selling", "bestseller", "best seller",
    "what brands", "which brands", "list brands", "all brands", "how many brands",
    "list all", "list the",
    # Counting phrases — left intentionally broad so "how many <brand>
    # products / items" hits the aggregation path even when the user puts a
    # brand or word between "how many" and "products".
    "how many",
)


def detect_aggregation(question: str) -> dict | None:
    """Detect aggregation/brand listings answerable from the products table.

    Returns a dict with `type` and parameters, or None.
    """
    q = question.lower()
    if not any(p in q for p in _AGG_PHRASES):
        return None
    brand_match = re.search(r"\b(nutrilite|artistry|xs|amway home|legacy of clean|g&h|satinique|glister|atmosphere|truvivity)\b", q)
    brand = brand_match.group(1) if brand_match else None
    if any(p in q for p in ("most popular", "most reviewed", "most-reviewed", "best selling", "best-selling", "bestseller", "best seller")):
        return {"type": "top_reviewed", "brand": brand, "limit": 5}
    if any(p in q for p in ("top rated", "top-rated", "highest rated", "highest-rated", "best rated", "best-rated")):
        return {"type": "top_rated", "brand": brand, "limit": 5}
    # Brand listing — match any "<verb> ... brands" pattern, not just exact strings.
    if "brand" in q and any(p in q for p in ("what brands", "which brands", "list", "all brands", "how many brands")):
        return {"type": "brand_list"}
    # Counting — also accept "how many <brand> products" with brand match.
    if "how many" in q and ("product" in q or "item" in q):
        return {"type": "count", "brand": brand}
    return None


def run_aggregation(state: RetrievalState, agg: dict) -> tuple[str, list[str]]:
    """Run the SQL and return (rendered_block, product_ids_for_followup_retrieval)."""
    t = agg["type"]
    if t == "top_reviewed":
        params: list = []
        where = ""
        if agg.get("brand"):
            where = "WHERE LOWER(brand) LIKE ?"
            params.append(f"%{agg['brand']}%")
        rows = state.db.execute(
            f"""SELECT product_id, name, brand, review_count, rating_avg
                FROM products {where}
                ORDER BY review_count DESC NULLS LAST LIMIT ?""",
            (*params, agg.get("limit", 5)),
        ).fetchall()
        lines = [f"- {r[1]} (brand: {r[2]}, {r[3]} reviews, rating {r[4]})" for r in rows]
        body = ("Most-reviewed products" + (f" in brand {agg['brand']}" if agg.get("brand") else "")
                + ":\n" + "\n".join(lines))
        return body, [r[0] for r in rows]
    if t == "top_rated":
        params = []
        where = "WHERE rating_count >= 10"
        if agg.get("brand"):
            where += " AND LOWER(brand) LIKE ?"
            params.append(f"%{agg['brand']}%")
        rows = state.db.execute(
            f"""SELECT product_id, name, brand, rating_avg, rating_count
                FROM products {where}
                ORDER BY rating_avg DESC NULLS LAST LIMIT ?""",
            (*params, agg.get("limit", 5)),
        ).fetchall()
        lines = [f"- {r[1]} (brand: {r[2]}, rating {r[3]}/5 from {r[4]} reviews)" for r in rows]
        body = ("Highest-rated products" + (f" in brand {agg['brand']}" if agg.get("brand") else "")
                + ":\n" + "\n".join(lines))
        return body, [r[0] for r in rows]
    if t == "brand_list":
        rows = state.db.execute(
            """SELECT brand, COUNT(*) FROM products WHERE brand IS NOT NULL
               GROUP BY brand ORDER BY 2 DESC"""
        ).fetchall()
        body = "Brands in the catalog:\n" + "\n".join(f"- {r[0]} ({r[1]} products)" for r in rows)
        return body, []
    if t == "count":
        params = []
        where = ""
        if agg.get("brand"):
            where = "WHERE LOWER(brand) LIKE ?"
            params.append(f"%{agg['brand']}%")
        n = state.db.execute(f"SELECT COUNT(*) FROM products {where}", params).fetchone()[0]
        body = f"Catalog count{' for brand '+agg['brand'] if agg.get('brand') else ''}: {n} products."
        return body, []
    return "", []


def detect_brand_focus(question: str) -> str | None:
    """Detect 'tell me about <brand>' type questions."""
    q = question.lower()
    triggers = ("tell me about ", "what is ", "what's ", "describe ", "overview of ")
    has_trigger = any(t in q for t in triggers)
    brand_match = re.search(r"\b(nutrilite|artistry|xs|amway home|legacy of clean|g&h|satinique|glister|atmosphere|truvivity)\b", q)
    if has_trigger and brand_match:
        return brand_match.group(1)
    return None


def is_family_question(question: str) -> bool:
    q = question.lower()
    return any(p in q for p in _FAMILY_PHRASES)


def is_comparison_question(question: str) -> bool:
    q = question.lower()
    return any(p in q for p in _COMPARE_PHRASES)


def expand_to_siblings(state: RetrievalState, product_id: str) -> list[str]:
    """Return the focus product plus any sibling codes that exist in our corpus."""
    rows = state.db.execute(
        "SELECT sibling_code FROM siblings WHERE product_id=?",
        (product_id,),
    ).fetchall()
    sibling_codes = [r[0] for r in rows if r[0]]
    if not sibling_codes:
        return [product_id]
    placeholders = ",".join("?" * len(sibling_codes))
    in_corpus = {
        r[0] for r in state.db.execute(
            f"SELECT product_id FROM products WHERE product_id IN ({placeholders})",
            sibling_codes,
        ).fetchall()
    }
    return [product_id] + [c for c in sibling_codes if c in in_corpus]


# --- Question routing for chunk_type filters ---

def route_question(question: str) -> list[str] | None:
    """Bias retrieval toward typed chunks when the question is about a fact."""
    q = question.lower()
    if any(w in q for w in ["allergen", "allergic", "allergy", "contains "]):
        return ["allergens", "ingredient_table", "facts", "facts_llm", "accordion"]
    if any(w in q for w in ["supplement fact", "supplement-fact", "nutrition fact", "%dv", "daily value", "amount per serving", "fact panel"]):
        return ["image_ocr", "ingredient_table", "table", "accordion", "facts", "facts_llm"]
    if any(w in q for w in ["caffeine", "calories", "sugar", "carbs", "protein", "serving size", "dose", "dosage", "dosing", "how much", "how many"]):
        return ["facts", "facts_llm", "ingredient_table", "table", "accordion", "image_ocr"]
    if any(w in q for w in ["pregnan", "nursing", "breastfeed", "warning", "side effect", "fda", "disclaimer"]):
        return ["claims", "facts_llm", "facts", "accordion", "image_ocr"]
    if any(w in q for w in ["ingredient", "active", "what's in"]):
        return ["ingredient_table", "table", "facts", "facts_llm", "accordion", "image_ocr"]
    if any(w in q for w in ["review", "rating", "people say", "customers", "feedback"]):
        return ["review", "rating_summary"]
    if any(w in q for w in ["flavor", "size", "variety", "variant", "shade", "version"]):
        return ["siblings", "facts", "facts_llm", "header"]
    if any(w in q for w in ["msds", "sds", "safety data sheet", "owner's manual", "owner manual", "dilution"]):
        return ["pdf_text", "pdfs"]
    if any(w in q for w in ["guide", "manual", "spanish"]):
        return ["pdf_text", "pdfs"]
    if any(w in q for w in ["he washer", "high efficiency", "he compatible", "safe on", "compatib", "septic", "biodegradable"]):
        return ["compatibility", "badges", "facts", "facts_llm"]
    if any(w in q for w in ["gluten free", "gluten-free", "dairy free", "dairy-free", "lactose",
                              "non-gmo", "non gmo", "kosher", "halal", "vegan", "vegetarian",
                              "organic", "nsf", "certified", "certification", "no artificial",
                              "no preservatives", "sugar free", "sugar-free"]):
        return ["badges", "allergens", "claims", "description", "header"]
    # Help / policy / brand-history questions hit the adjacent crawl
    # (DITTO, Amway Promise, returns, shipping, IBO program, Insider articles).
    if any(w in q for w in ["ditto", "amway promise", "satisfaction guarantee", "warranty",
                              "return policy", "how do returns", "how do i return",
                              "shipping", "delivery", "ibo", "independent business owner",
                              "amway insider", "founders", "amway history",
                              "amway corporation", "amway company", "philanthropy",
                              "headquartered", "where is amway", "rules of conduct"]):
        return ["adjacent", "header", "description"]
    if any(w in q for w in ["what does", "what is", "primary use", "how does it work", "what's it for",
                              "tell me about", "describe", "overview of", "info on", "information on",
                              "what's in this", "about the"]):
        return ["description", "facts_llm", "header", "accordion", "badges"]
    return None


# --- Context formatting ---

def build_context(hits: list[tuple[float, dict]]) -> str:
    parts = []
    used = 0
    for i, (score, m) in enumerate(hits, start=1):
        text = m.get("text") or ""
        head = f"[#{i} {m.get('chunk_type')}/{m.get('section')}  product={m.get('product_id')} {m.get('product_name','')}]"
        block = f"{head}\n{text}"
        if used + len(block) > MAX_CONTEXT_CHARS:
            break
        parts.append(block)
        used += len(block) + 2
    return "\n\n".join(parts)


def build_prompt(question: str, context: str, focus: dict | None, candidates: list[dict] | None = None) -> str:
    focus_line = ""
    if candidates and len(candidates) > 1:
        names = "; ".join(f"{c['name']} ({c['product_id']})" for c in candidates)
        focus_line = (
            f"The user's product reference may be ambiguous. Possible matches: {names}. "
            "Treat any of these as a valid match for the user's reference. For "
            "comparison questions, find the candidate whose competitive-info chunk "
            "names the competitor the user mentioned and quote those values directly.\n\n"
        )
    elif focus:
        focus_line = (
            f"The user appears to be asking about: {focus['name']} "
            f"(product code {focus['product_id']}). "
            "If the question is plainly about a different product, answer about the other one instead.\n\n"
        )
    return textwrap.dedent(
        f"""\
        You are Rufus, a helpful assistant answering questions about Amway products
        using only the provided context. Each context block is tagged with [#N type/section product=ID name].

        Rules:
        - Answer ONLY from the context. If the context does not contain the answer,
          say "The product information available does not state <topic>." (replacing
          <topic> with what you couldn't find) and stop.
        - Before giving up, scan EVERY [#N] block — competitive_info, accordions,
          and tables often contain comparison data the question is asking for.
        - Cite the chunks you used inline as [#N] (e.g. "Each can has 114 mg of caffeine [#3]").
        - When asked for facts (caffeine, calories, dosage, allergens, warnings),
          prefer typed chunks (facts, facts_llm, ingredient_table, claims, allergens)
          over reviews and prose.
        - If the user asks for review sentiment, summarize across multiple review chunks
          and note the rating average if shown.
        - For comparison questions, find the competitive-info table or accordion
          that names the competitor and quote its values. Pick the chunk whose
          competitor matches what the user named.
        - For overview questions ("tell me about <brand>", "what is <brand>"),
          summarize the brand by listing key product categories or example products
          drawn from the headers/descriptions in the context. Cite a few [#N].
        - Be concise. No preamble. No "based on the context" filler.

        {focus_line}Context:
        ---
        {context}
        ---

        Question: {question}

        Answer:
        """
    )


# --- Top-level QA ---

_PRONOUN_PAT = re.compile(r"\b(it|its|it's|that|this|the product|same product|same one)\b", re.I)


def answer(state: RetrievalState, question: str, *, k: int = TOP_K_DEFAULT, verbose: bool = False, prev_focus: dict | None = None) -> dict:
    t0 = time.perf_counter()
    focus = find_product_focus(state, question)
    # Pronoun carryover: if the new question has no focus of its own but
    # refers to "it"/"that"/"this", inherit the prior turn's focus.
    if focus is None and prev_focus and _PRONOUN_PAT.search(question):
        focus = prev_focus
        if verbose:
            print(f"[rufus] inherited focus from prior turn: {focus['product_id']} ({focus['name']})", file=sys.stderr)
    chunk_types = route_question(question)

    # Aggregation questions ("most popular", "highest rated", "list brands"):
    # answer from a SQL synthesis chunk and skip vector retrieval.
    agg = detect_aggregation(question)
    sql_block: str | None = None
    sql_pids: list[str] = []
    if agg:
        sql_block, sql_pids = run_aggregation(state, agg)
        if verbose:
            print(f"[rufus] aggregation: {agg}  rows={len(sql_pids)}", file=sys.stderr)

    # Brand-overview questions ("tell me about Nutrilite"): scope retrieval to
    # all products in that brand and pull header/description chunks. Skip if
    # this is already an aggregation question — the SQL block answers it.
    brand_focus = None if agg else detect_brand_focus(question)
    family_pids_seed: list[str] | None = None
    if brand_focus:
        rows = state.db.execute(
            "SELECT product_id FROM products WHERE LOWER(brand) LIKE ? ORDER BY review_count DESC NULLS LAST LIMIT 30",
            (f"%{brand_focus}%",),
        ).fetchall()
        family_pids_seed = [r[0] for r in rows] or None
        if family_pids_seed:
            chunk_types = ["header", "description", "badges"]
            focus = None  # brand-level, no single product focus
            if verbose:
                print(f"[rufus] brand focus '{brand_focus}': {len(family_pids_seed)} products", file=sys.stderr)
    elif sql_pids:
        # Aggregation: seed retrieval with the SQL-result products so the LLM has
        # short headers/descriptions to mention beyond the SQL block.
        family_pids_seed = sql_pids
        chunk_types = ["header", "description"]
        focus = None

    # Family-style questions (flavors / sizes / variants / "caffeine-free")
    # need the whole sibling set, not just the single focus SKU.
    family_pids: list[str] | None = family_pids_seed
    if not family_pids and focus and is_family_question(question):
        family_pids = expand_to_siblings(state, focus["product_id"])
        if len(family_pids) > 1 and verbose:
            print(f"[rufus] family fanout: {len(family_pids)} sibling products", file=sys.stderr)
        # Make sure each sibling's name (header) and description are in scope so
        # the LLM can distinguish them.
        if chunk_types:
            for ct in ("header", "description"):
                if ct not in chunk_types:
                    chunk_types = chunk_types + [ct]

    # Comparison questions ("XS vs Red Bull") need the competitive table — which
    # only ever lives in `table`/`accordion` chunks, not the typed-fact ones.
    candidates: list[dict] = []
    if is_comparison_question(question):
        comp_types = ["table", "accordion", "facts", "facts_llm"]
        chunk_types = comp_types if chunk_types is None else list(dict.fromkeys(chunk_types + comp_types))
        # Pull multiple near-tied candidates so an ambiguous Amway side ("XS
        # Variety Case" matches two products) doesn't silently drop the right
        # one. Replaces narrow single-product focus for comparisons.
        candidates = find_focus_candidates(state, question)
        if candidates:
            family_pids = [c["product_id"] for c in candidates]
            if len(candidates) > 1:
                # Drop the single-product focus so the prompt presents the
                # ambiguity instead of locking onto one of the candidates.
                focus = None
            if verbose:
                print(f"[rufus] comparison candidates: {[c['product_id'] for c in candidates]}", file=sys.stderr)

    use_k = TOP_K_PRODUCT_FOCUSED if focus else k
    if family_pids and len(family_pids) > 1:
        # Want roughly 2-3 chunks per sibling for variant questions.
        use_k = max(use_k, min(len(family_pids) * 2, 24))

    hits = vector_search(
        state, question,
        k=use_k,
        product_id=(focus or {}).get("product_id") if not family_pids else None,
        product_ids=family_pids,
        chunk_types=chunk_types,
    )
    # If the chunk-type filter starved the result, augment (don't replace)
    # by also adding the unfiltered top hits.
    if len(hits) < 4 and chunk_types:
        extra = vector_search(
            state, question,
            k=use_k,
            product_id=(focus or {}).get("product_id") if not family_pids else None,
            product_ids=family_pids,
            chunk_types=None,
        )
        seen_keys = {(m.get("product_id"), m.get("text")[:80]) for _, m in hits}
        for s, m in extra:
            key = (m.get("product_id"), m.get("text")[:80])
            if key in seen_keys:
                continue
            hits.append((s, m))
            seen_keys.add(key)
            if len(hits) >= use_k:
                break
    hits = diversify(hits)
    if verbose:
        print(f"[rufus] focus={focus}  chunk_types={chunk_types}  hits={len(hits)}", file=sys.stderr)
        for i, (s, m) in enumerate(hits, 1):
            preview = (m.get("text") or "")[:80].replace("\n", " ")
            print(f"  #{i} score={s:.3f} {m.get('chunk_type'):<14} pid={m.get('product_id'):<8} {preview!r}", file=sys.stderr)

    context = build_context(hits)
    if sql_block:
        # Prepend the SQL-derived facts so the LLM treats them as authoritative.
        context = f"[#0 sql/aggregation  product=catalog]\n{sql_block}\n\n{context}".rstrip()
    prompt = build_prompt(question, context, focus, candidates=candidates)

    cfg = types.GenerateContentConfig(
        temperature=0.1,
        max_output_tokens=1024,
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    )
    resp = state.gemini.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=cfg,
    )
    elapsed = time.perf_counter() - t0
    # If no explicit focus but the hits clearly cluster on one product, expose
    # that as `implicit_focus` so REPL pronoun-carryover ("is it gluten free?")
    # can pick it up on the next turn.
    implicit_focus: dict | None = None
    if not focus and hits:
        pid_counts = Counter(m.get("product_id") for _, m in hits if m.get("product_id") and not str(m.get("product_id")).startswith("_adj_"))
        if pid_counts:
            top_pid, top_n = pid_counts.most_common(1)[0]
            if top_n >= max(3, len(hits) // 2):
                row = state.db.execute(
                    "SELECT product_id, name FROM products WHERE product_id = ?", (top_pid,)
                ).fetchone()
                if row:
                    implicit_focus = {"product_id": row[0], "name": row[1]}
    return {
        "question": question,
        "answer": (resp.text or "").strip(),
        "focus": focus,
        "implicit_focus": implicit_focus,
        "chunk_types": chunk_types,
        "hits": [
            {
                "rank": i + 1,
                "score": round(s, 3),
                "product_id": m.get("product_id"),
                "product_name": m.get("product_name"),
                "chunk_type": m.get("chunk_type"),
                "section": m.get("section"),
            }
            for i, (s, m) in enumerate(hits)
        ],
        "elapsed_s": round(elapsed, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*", help="Question; if omitted, REPL")
    ap.add_argument("--verbose", "-v", action="store_true", help="Print retrieved chunks to stderr")
    ap.add_argument("--json", action="store_true", help="Print full result as JSON")
    args = ap.parse_args()

    state = load_state()
    prev_focus: dict | None = None

    def _ask(q: str) -> dict:
        result = answer(state, q, verbose=args.verbose, prev_focus=prev_focus)
        if args.json:
            print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
        else:
            print(f"\n{result['answer']}\n")
            print(f"[rufus] {result['elapsed_s']}s — {len(result['hits'])} hits"
                  + (f" — focus={result['focus']['product_id']}" if result['focus'] else ""))
        return result

    if args.question:
        _ask(" ".join(args.question))
        return 0

    print("Rufus (catalog-wide). Type a question, or 'quit'.\n")
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q.lower() in {"quit", "exit"}:
            break
        result = _ask(q)
        # Carry forward an explicit focus, or fall back to the hit-majority
        # implicit focus so follow-ups like "is it gluten free?" still resolve.
        if result.get("focus"):
            prev_focus = result["focus"]
        elif result.get("implicit_focus"):
            prev_focus = result["implicit_focus"]
    return 0


if __name__ == "__main__":
    sys.exit(main())
