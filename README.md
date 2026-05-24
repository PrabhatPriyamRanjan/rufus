# Rufus — Catalog-Scale RAG Chatbot

Rufus is an end-to-end Retrieval-Augmented Generation chatbot that answers natural-language questions about a real e-commerce catalog (Amway US, ~400 products) with grounded, citation-backed responses.

It scrapes every product page, every review, every linked PDF, OCRs supplement-fact images with a Flash-tier vision model, crawls policy / help / blog pages on the side, and indexes everything into 42,588 typed retrieval chunks — then answers questions over that corpus with hybrid BM25 + vector search and Gemini 2.5 Flash on Vertex AI.

```
> tell me about vitamin B dual action
Nutrilite™ Vitamin B Dual-Action is a bi-layer tablet that releases 8 essential B vitamins —
2 instantly and 6 more slowly over 8 hours [#5, #7, #8]. NSF, Halal and Kosher certified,
gluten-free, caffeine-free, non-GMO [#1, #2, #5]. Available in 30- and 120-tablet packs [#3, #4].
[rufus] 3.0s — 8 hits

> is it gluten free
Yes, Nutrilite™ Vitamin B Dual-Action is gluten free [#1, #3].
[rufus] 1.2s — 6 hits — focus=110171
```

---

## What it does

- **Catalog scraping** — anti-bot scraper using `curl_cffi` with chrome120 TLS fingerprint impersonation to bypass DataDome, with parallel fetches and persistent connection pools (<5s per product).
- **PDF text extraction** — every linked PDF (MSDS, owner's manuals, dilution charts) is downloaded and parsed with `pypdf`.
- **Multimodal image OCR** — supplement-fact panels and ingredient call-outs are transcribed by Gemini 2.5 Flash (vision) on Vertex AI, with `thinking_budget=0` for strict cost control.
- **Adjacent crawl** — help center articles, policy pages (DITTO, Amway Promise, returns, shipping), and Insider blog posts so the bot can answer non-product questions.
- **Structured-output extraction** — one Flash call per product against a JSON schema fills typed facts the regex layer misses (caffeine_mg, dosing, pregnancy warnings, primary use), with zero hallucinations on the audit set.
- **Hybrid retrieval** — SQLite FTS5/BM25 disambiguates the product, then FAISS vector search (sentence-transformers MiniLM) over typed chunks. Per-product `faiss.reconstruct_batch` for focused queries.
- **Question routing** — a keyword classifier steers retrieval by `chunk_type`: "gluten free" → badges, "vs Red Bull" → competitive tables, "supplement-fact panel" → image OCR chunks, "DITTO" → adjacent.
- **SQL fallback** for aggregation queries ("most-reviewed Nutrilite", "highest-rated Artistry") that vector search can't answer.
- **Multi-turn dialog** — pronoun carryover ("is *it* gluten free?") inherits the prior turn's product focus, sibling fanout for variant/flavor questions.

---

## Numbers (current corpus snapshot)

| | |
|---|---|
| Products indexed | **397** |
| Customer reviews | **34,502** |
| PDFs extracted | **48** |
| Images OCR'd | **2,160** (1,240 with text) |
| Help / policy / blog pages | **77** |
| Total retrieval chunks | **42,588** |
| Grounded-answer accuracy | **65% → 92.5%** on 20-question harness |
| End-to-end latency | **~3s** per question |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│  ETL                                                                │
├─────────────────────────────────────────────────────────────────────┤
│  scrape_amway.py        product PDPs + Yotpo reviews/Q&A            │
│  extract_pdfs.py        download + parse linked PDFs                │
│  extract_image_ocr.py   Gemini Flash vision OCR on PDP images       │
│  extract_facts_llm.py   Gemini Flash structured-output facts        │
│  extract_adjacent.py    help center / policy / blog crawl           │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│  Index build                                                        │
├─────────────────────────────────────────────────────────────────────┤
│  build_index.py         catalog.sqlite + FTS5 + chunks.jsonl        │
│  build_embeddings.py    FAISS vectors.faiss + vectors.meta.jsonl    │
└─────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────┐
│  Retrieval + answer                                                 │
├─────────────────────────────────────────────────────────────────────┤
│  rufus.py                                                           │
│    find_product_focus  →  FTS5/BM25 disambiguation                  │
│    route_question      →  chunk_type filter selection               │
│    detect_aggregation  →  SQL fallback for catalog queries          │
│    vector_search       →  FAISS + per-product reconstruct_batch     │
│    answer (Gemini 2.5 Flash, citation-required prompt)              │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Tech stack

**Python** · `asyncio` · `curl_cffi` (TLS fingerprint impersonation) · `BeautifulSoup` · `pypdf`
**Retrieval** · `FAISS` · `sentence-transformers` (all-MiniLM-L6-v2) · SQLite **FTS5/BM25**
**LLM** · Google **GenAI SDK** · **Vertex AI** · **Gemini 2.5 Flash** (text + vision, `thinking_budget=0`)
**Auth** · Google Application Default Credentials (no API keys)

---

## Setup

```bash
# 1. Clone + enter
git clone https://github.com/PrabhatPriyamRanjan/rufus.git
cd rufus

# 2. Python venv + deps
python3 -m venv venv
venv/bin/pip install -r requirements.txt

# 3. Config — copy template, fill in your GCP project
cp .env.example .env
# edit .env, set VERTEX_PROJECT_ID=<your-gcp-project>

# 4. Auth (Application Default Credentials — no API keys)
gcloud auth application-default login

# 5. Load env vars into the shell (or use direnv / dotenv-cli)
set -a; source .env; set +a
```

You need a GCP project with the Vertex AI API enabled and access to Gemini 2.5 Flash in `us-central1` (or whichever region you set in `.env`).

---

## Running

### Build the corpus (one-time / nightly)

Each step is idempotent — re-runs only fetch what isn't cached.

```bash
venv/bin/python scrape_amway.py --from-file product_urls.txt --parallel 5 --skip-existing
venv/bin/python extract_pdfs.py
venv/bin/python extract_image_ocr.py
venv/bin/python extract_facts_llm.py
venv/bin/python extract_adjacent.py
venv/bin/python build_index.py
venv/bin/python build_embeddings.py
```

Resulting artifacts:
- `scraped_data/<product_id>/product.json` + `reviews.json`
- `pdf_cache/<hash>.txt` + `index.json`
- `image_ocr_cache/<hash>.txt` + `index.json`
- `adjacent_cache/<hash>.txt` + `pages.jsonl`
- `index/catalog.sqlite`, `index/chunks.jsonl`, `index/vectors.faiss`, `index/vectors.meta.jsonl`

These directories are all gitignored — the repo ships the code that **builds** them, not the data itself.

### Ask questions

```bash
# One-shot
venv/bin/python rufus.py "How much caffeine is in XS Energy Drink?"

# Verbose retrieval trace
venv/bin/python rufus.py "Compare XS vs Red Bull" -v

# Full JSON result with citations
venv/bin/python rufus.py "What is DITTO?" --json

# Interactive REPL — model + index stay warm, ~1-3s per turn,
# pronoun carryover works ("tell me about X" → "is it gluten free?")
venv/bin/python rufus.py
```

---

## Design choices worth calling out

- **Cost discipline before model choice.** Flash-tier only, everywhere. `thinking_budget=0` on every call. Per-image/per-product caches mean re-runs cost ~$0.
- **Typed chunks beat better embeddings.** Each chunk has a `chunk_type` (`review`, `accordion`, `image_ocr`, `badges`, `allergens`, `claims`, `compatibility`, `adjacent`, …). A keyword router steers retrieval to the right type — does more for answer quality than another 10pt of embedding recall.
- **SQL where SQL belongs.** "Most-reviewed Nutrilite product" is a SQL `ORDER BY` query, not a vector-search problem. Aggregation questions get answered by SQL, with the result spliced into the LLM context as a synthetic chunk.
- **Per-product `reconstruct_batch`.** When focus is locked on one SKU, score *all* of its chunks directly instead of relying on FAISS top-K — fixes the failure mode where reviews drown out a single load-bearing fact chunk.
- **Pronoun carryover with hit-majority fallback.** REPL tracks the prior turn's focus; if the prior turn had no explicit focus but ≥half its hits clustered on one product, that product is carried forward.

---

## Project layout

```
rufus/
├── scrape_amway.py            # PDP + Yotpo scraper (curl_cffi)
├── extract_pdfs.py            # PDF text extraction
├── extract_image_ocr.py       # Gemini Flash vision OCR
├── extract_facts_llm.py       # Gemini Flash structured-output facts
├── extract_adjacent.py        # Help / policy / blog crawl
├── build_index.py             # SQLite + chunks.jsonl
├── build_embeddings.py        # FAISS + sentence-transformers
├── rufus.py                   # Retrieval + chat (CLI + REPL)
├── product_urls.txt           # Seed URL list
├── requirements.txt
├── .env.example               # Copy to .env, fill in GCP project
└── README.md
```

---

## Status

Active solo project. The pipeline runs end-to-end on the live catalog as of 2026-05; all numbers above are real.

## Disclaimer

This is an independent technical project built for educational and portfolio purposes. It uses publicly visible product information from a real e-commerce site to demonstrate retrieval-augmented-generation techniques. Not affiliated with or endorsed by Amway.
