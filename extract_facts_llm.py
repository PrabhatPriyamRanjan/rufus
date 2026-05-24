#!/usr/bin/env python3
"""Flash-tier LLM pass over scraped products to fill in facts that the regex
missed. One Gemini Flash call per product over the long_description and
accordion text, returning a fixed JSON schema. Results are merged into
`product.json` under `facts_llm` (kept separate from regex `facts`) and
cached so re-runs don't re-spend.

Usage:
    venv/bin/python extract_facts_llm.py                 # all products
    venv/bin/python extract_facts_llm.py 100070 127070   # specific PIDs
    venv/bin/python extract_facts_llm.py --force         # ignore cache

Cost ceiling: Gemini 2.5 Flash with thinking disabled, ~397 products × ~5k
input tokens × $0.30/M ≈ $0.60 total. See feedback-cost-constraints memory.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

ROOT = Path(__file__).parent
SCRAPED = ROOT / "scraped_data"

PROJECT_ID = os.environ.get("VERTEX_PROJECT_ID", "")
LOCATION = os.environ.get("VERTEX_LOCATION", "us-central1")
MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
PARALLELISM = 8


# ---------- Schema ----------

# Each field is what we hope the regex already captured but often missed for
# wording variants. Keys mirror the regex `facts` shape so a chatbot can
# read either source under the same key (regex first, LLM as fallback).
RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "caffeine_mg": {"type": "INTEGER", "nullable": True, "description": "milligrams of caffeine per serving / can / capsule"},
        "calories": {"type": "INTEGER", "nullable": True},
        "sugar_g": {"type": "NUMBER", "nullable": True},
        "carbs_g": {"type": "NUMBER", "nullable": True},
        "protein_g": {"type": "NUMBER", "nullable": True},
        "serving_size": {"type": "STRING", "nullable": True, "description": "exact serving size with unit (e.g. '1 softgel', '12 fl oz')"},
        "servings_per_container": {"type": "INTEGER", "nullable": True},
        "daily_dose_count": {"type": "INTEGER", "nullable": True, "description": "number of units (softgels, tablets, scoops) recommended per day"},
        "daily_dose_unit": {"type": "STRING", "nullable": True, "description": "unit for daily dose: softgel | tablet | capsule | scoop | gummy | tsp | tbsp"},
        "daily_dose_frequency": {"type": "STRING", "nullable": True, "description": "with food | with water | empty stomach | morning | with meal | etc."},
        "load_count": {"type": "INTEGER", "nullable": True, "description": "for laundry products: how many loads per container"},
        "size_value": {"type": "NUMBER", "nullable": True, "description": "package size numeric value"},
        "size_unit": {"type": "STRING", "nullable": True, "description": "fl oz | oz | g | mg | mL | L | ct | tablets | softgels"},
        "active_ingredient_pct": {"type": "STRING", "nullable": True, "description": "percentage of the headline active ingredient if disclosed (e.g. '0.5% retinol', '2% salicylic acid')"},
        "dispenser_type": {"type": "STRING", "nullable": True, "description": "pump | dropper | spray | airless pump | tube | jar | bottle | sachet — only if explicitly stated"},
        "age_warnings": {"type": "STRING", "nullable": True, "description": "age-related warnings or restrictions, verbatim if short"},
        "pregnancy_warning": {"type": "BOOLEAN", "nullable": True, "description": "true if any pregnancy/nursing warning is present"},
        "deposit_states": {"type": "ARRAY", "items": {"type": "STRING"}, "nullable": True, "description": "US state abbreviations where bottle deposit applies"},
        "application_initial": {"type": "STRING", "nullable": True, "description": "initial application frequency for skincare (e.g. 'every other night')"},
        "application_steady": {"type": "STRING", "nullable": True, "description": "steady-state application frequency"},
        "application_escalation_weeks": {"type": "INTEGER", "nullable": True},
        "primary_use": {"type": "STRING", "nullable": True, "description": "one-line plain-English description of what this product does"},
    },
}


# ---------- Helpers ----------

def build_client() -> genai.Client:
    return genai.Client(vertexai=True, project=PROJECT_ID, location=LOCATION)


def gather_text(p: dict) -> str:
    """Collect every free-text field worth scanning."""
    parts: list[str] = []
    if p.get("name"):
        parts.append(f"Product name: {p['name']}")
    if p.get("brand"):
        parts.append(f"Brand: {p['brand']}")
    if p.get("short_description"):
        parts.append(f"Summary: {p['short_description']}")
    if p.get("long_description"):
        parts.append(f"Description:\n{p['long_description']}")
    for a in (p.get("accordions") or []):
        text = (a.get("text") or "").strip()
        if not text:
            continue
        parts.append(f"[{a.get('id') or 'section'}] {(a.get('title') or '').strip()}\n{text}")
    blob = "\n\n".join(parts)
    # Keep input bounded to control cost.
    return blob[:12000]


PROMPT_HEADER = (
    "You are extracting product facts from an Amway product page for a retrieval system.\n"
    "Return ONLY values that are explicitly stated in the text. If a value is not present,"
    " return null for that field — do NOT guess, infer, or paraphrase generic claims as numbers.\n"
    "Field scoping rules (very important):\n"
    "- daily_dose_count / daily_dose_unit / daily_dose_frequency apply ONLY to ingestible products"
    " (supplements, vitamins, energy drinks, protein powders). For cleaning, laundry, skincare,"
    " cookware, water filters, or any non-ingestible item, leave these null.\n"
    "- load_count applies ONLY to laundry/dish products that explicitly state loads-per-container.\n"
    "- application_initial / application_steady / application_escalation_weeks apply ONLY to"
    " topical skincare with a usage ramp.\n"
    "- active_ingredient_pct: only fill if the page literally states a percentage of an active"
    " (e.g. '0.5% retinol'). Do not invent percentages.\n"
    "- dispenser_type: only fill if the page explicitly names the package type (pump, dropper, etc.).\n"
    "For ranges, return the higher number (e.g. '50-60 loads' -> 60).\n\n"
    "Product text:\n"
)


def extract_one(client: genai.Client, p: dict) -> dict:
    text = gather_text(p)
    if len(text) < 80:
        return {}
    cfg = types.GenerateContentConfig(
        temperature=0,
        max_output_tokens=600,
        response_mime_type="application/json",
        response_schema=RESPONSE_SCHEMA,
        thinking_config=types.ThinkingConfig(thinking_budget=0),
    )
    resp = client.models.generate_content(
        model=MODEL,
        contents=PROMPT_HEADER + text,
        config=cfg,
    )
    raw = resp.text or ""
    if not raw.strip():
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return {k: v for k, v in (data or {}).items() if v not in (None, "", [], {})}


# ---------- Driver ----------

def iter_targets(args_targets: list[str]) -> list[Path]:
    if args_targets:
        out: list[Path] = []
        for t in args_targets:
            d = SCRAPED / t
            if d.is_dir() and (d / "product.json").exists():
                out.append(d)
            else:
                print(f"[llm] skip {t}: not a scraped product dir", file=sys.stderr)
        return out
    return [d for d in sorted(SCRAPED.iterdir())
            if d.is_dir() and not d.name.startswith("_") and (d / "product.json").exists()]


def process(client: genai.Client, d: Path, force: bool) -> tuple[str, str, dict]:
    """Returns (pid, status, facts_llm)."""
    pj = d / "product.json"
    p = json.loads(pj.read_text())
    pid = p.get("product_id") or d.name

    if not force and isinstance(p.get("facts_llm"), dict) and p["facts_llm"].get("_extracted"):
        return pid, "cached", p["facts_llm"]

    try:
        facts = extract_one(client, p)
    except Exception as e:
        return pid, f"error: {type(e).__name__}: {e}", {}

    facts_with_meta = {**facts, "_extracted": True, "_model": MODEL}
    p["facts_llm"] = facts_with_meta
    pj.write_text(json.dumps(p, indent=2, ensure_ascii=False, default=str))
    return pid, f"ok({len(facts)} fields)", facts_with_meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="*", help="Specific product_ids; default = all")
    ap.add_argument("--force", action="store_true", help="Re-extract even if cached")
    ap.add_argument("--parallel", type=int, default=PARALLELISM)
    args = ap.parse_args()

    targets = iter_targets(args.targets)
    if not targets:
        print("[llm] no targets")
        return 1

    client = build_client()
    print(f"[llm] processing {len(targets)} products with {args.parallel} workers (model={MODEL})")
    t0 = time.perf_counter()

    ok = cached = err = 0
    field_counts: dict[str, int] = {}

    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        future_to_dir = {ex.submit(process, client, d, args.force): d for d in targets}
        for fut in as_completed(future_to_dir):
            d = future_to_dir[fut]
            try:
                pid, status, facts = fut.result()
            except Exception as e:
                pid, status, facts = d.name, f"crash: {e}", {}

            if status == "cached":
                cached += 1
            elif status.startswith("ok"):
                ok += 1
                for k in facts:
                    if not k.startswith("_"):
                        field_counts[k] = field_counts.get(k, 0) + 1
            else:
                err += 1
                print(f"  [llm] {pid}: {status}")

            done = ok + cached + err
            if done % 25 == 0:
                print(f"  [llm] progress: {done}/{len(targets)} ok={ok} cached={cached} err={err}")

    elapsed = time.perf_counter() - t0
    print(f"\n[llm] done in {elapsed:.1f}s — ok={ok} cached={cached} err={err}")
    print("[llm] field coverage across newly-extracted products:")
    for k in sorted(field_counts, key=lambda x: -field_counts[x]):
        print(f"        {field_counts[k]:>3}  {k}")
    return 0 if err == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
