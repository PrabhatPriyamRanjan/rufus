#!/usr/bin/env python3
"""Production scraper for Amway product pages.

Bypasses DataDome via curl_cffi's Chrome TLS fingerprint. Fetches:
  - Server-rendered product HTML (description, ingredients, supplement facts,
    certifications, FAQs, instructions, competitive info, resources, images, PDFs)
  - JSON-LD blocks (structured product data)
  - Meta tags (og:*, twitter:*)
  - All Yotpo reviews (paginated to the end)
  - All Yotpo Q&A
  - Recommended/related products

Output structure (per product):
  scraped_data/<product_id>/
    raw.html              -- full original HTML
    product.json          -- structured extract (the canonical artifact)
    reviews.json          -- every review, joined across pages
    questions.json        -- every Q&A
    related.json          -- recommended/similar products
    chunks.txt            -- plain-text chunks ready for embedding

Usage:
    venv/bin/python scrape_amway.py <product_url_or_id> [<product_url_or_id> ...]
    venv/bin/python scrape_amway.py --from-file product_urls.txt
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from html import unescape
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

from bs4 import BeautifulSoup
from curl_cffi import requests as cffi_requests

ROOT = Path(__file__).parent
OUT_ROOT = ROOT / "scraped_data"
OUT_ROOT.mkdir(exist_ok=True)

BASE = "https://www.amway.com"
PDP_PATH = "/en_US"

IMPERSONATE_PROFILES = ["chrome131", "chrome124", "chrome120", "safari17_0"]
HOMEPAGE = f"{BASE}/en_US"
DEFAULT_HEADERS = {
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Cache-Control": "no-cache",
    "Pragma": "no-cache",
    "Sec-Fetch-Dest": "document",
    "Sec-Fetch-Mode": "navigate",
    "Sec-Fetch-Site": "none",
    "Sec-Fetch-User": "?1",
    "Upgrade-Insecure-Requests": "1",
}

YOTPO_REVIEWS_PER_PAGE = 100
YOTPO_QUESTIONS_PER_PAGE = 100
YOTPO_REQUEST_PAUSE = 0.4
PDP_REQUEST_PAUSE = 1.0

# Constant across all Amway US PDPs — confirmed 2026-05-24 across 5+ products.
# Lets us fire the first Yotpo call in parallel with the PDP fetch.
YOTPO_APP_KEY_DEFAULT = "qN22jQSk8BgACPXMxQvNZNaIHCOSR4gXj9u8X10A"
YOTPO_PRODUCT_ID_TEMPLATE = "{code}_en_US"
YOTPO_PAGE_PARALLELISM = 6  # max concurrent Yotpo paged fetches per product


@dataclass
class Accordion:
    id: str
    title: str
    text: str
    html: str


@dataclass
class Sibling:
    """A sibling SKU reachable via the variant picker."""
    code: str
    label: str
    selected: bool = False


@dataclass
class TypedPdf:
    url: str
    title: str
    resource_type: str  # msds | demo_guide | guide | other
    language: str  # en | es | unknown


@dataclass
class TableData:
    """A parsed accordion <table>: headers + rows."""
    section: str           # accordion id (e.g. "ingredients", "competitiveInfo")
    headers: list[str]
    rows: list[list[str]]


@dataclass
class Product:
    product_id: str
    url: str
    name: str | None = None
    brand: str | None = None
    price: str | None = None
    currency: str | None = None
    availability: str | None = None
    sku: str | None = None
    short_description: str | None = None
    long_description: str | None = None
    breadcrumb: list[str] = field(default_factory=list)
    images: list[str] = field(default_factory=list)
    pdfs: list[str] = field(default_factory=list)
    accordions: list[Accordion] = field(default_factory=list)
    meta: dict[str, str] = field(default_factory=dict)
    jsonld: list[Any] = field(default_factory=list)
    yotpo_app_key: str | None = None
    yotpo_product_id: str | None = None
    rating_avg: float | None = None
    rating_count: int | None = None
    related_product_codes: list[str] = field(default_factory=list)
    # ---------- structured upgrades ----------
    siblings: list[Sibling] = field(default_factory=list)
    pdfs_typed: list[TypedPdf] = field(default_factory=list)
    badges: list[str] = field(default_factory=list)              # normalized SVG slugs
    badge_titles: list[str] = field(default_factory=list)        # human labels
    tables: list[TableData] = field(default_factory=list)
    ingredient_table: list[dict[str, str]] = field(default_factory=list)
    allergens: list[str] = field(default_factory=list)
    compatibility: dict[str, Any] = field(default_factory=dict)  # {compatible: [...], incompatible: [...]}
    facts: dict[str, Any] = field(default_factory=dict)          # caffeine_mg, calories, size, load_count, deposit_states, ...
    claims: list[str] = field(default_factory=list)              # FDA disclaimer + similar
    data_quality_warnings: list[dict[str, Any]] = field(default_factory=list)


# ---------- HTTP session with retries / fingerprint rotation ----------

class AmwaySession:
    def __init__(self):
        self.profile_idx = 0
        self.session = cffi_requests.Session(impersonate=IMPERSONATE_PROFILES[0])
        # Warm up so we have any cookies the homepage hands out
        try:
            self.session.get(HOMEPAGE, headers=DEFAULT_HEADERS, timeout=30)
        except Exception:
            pass

    def _rotate(self):
        self.profile_idx = (self.profile_idx + 1) % len(IMPERSONATE_PROFILES)
        prof = IMPERSONATE_PROFILES[self.profile_idx]
        print(f"  [session] rotating fingerprint to {prof}")
        self.session = cffi_requests.Session(impersonate=prof)

    def get(self, url: str, *, referer: str | None = None, max_retries: int = 4, timeout: int = 30):
        headers = dict(DEFAULT_HEADERS)
        if referer:
            headers["Referer"] = referer
            headers["Sec-Fetch-Site"] = "same-origin"
        for attempt in range(max_retries):
            try:
                r = self.session.get(url, headers=headers, timeout=timeout)
                if r.status_code == 200 and "captcha-delivery" not in r.text and "geo.captcha" not in r.text:
                    return r
                print(f"  [session] {url[-60:]} status={r.status_code} attempt={attempt+1}")
                if r.status_code in (403, 429) or "captcha-delivery" in r.text:
                    self._rotate()
                    time.sleep(2 + attempt * 2)
                    continue
                return r
            except Exception as e:
                print(f"  [session] error: {e} attempt={attempt+1}")
                self._rotate()
                time.sleep(2 + attempt * 2)
        return None


# ---------- HTML parsing ----------

def text_of(node) -> str:
    if node is None:
        return ""
    return re.sub(r"\s+", " ", node.get_text(" ", strip=True)).strip()


def extract_jsonld(soup: BeautifulSoup) -> list[Any]:
    blobs = []
    for tag in soup.find_all("script", attrs={"type": "application/ld+json"}):
        try:
            blobs.append(json.loads(tag.string or ""))
        except Exception:
            continue
    return blobs


def extract_meta(soup: BeautifulSoup) -> dict[str, str]:
    meta = {}
    for tag in soup.find_all("meta"):
        key = tag.get("property") or tag.get("name")
        val = tag.get("content")
        if key and val:
            meta[key] = unescape(val)
    return meta


def extract_breadcrumb(soup: BeautifulSoup) -> list[str]:
    crumbs = []
    for ol in soup.select("ol.breadcrumb, nav.breadcrumb ol, .breadcrumb"):
        for li in ol.find_all("li"):
            t = text_of(li)
            if t and t not in crumbs:
                crumbs.append(t)
        if crumbs:
            break
    return crumbs


def extract_images(soup: BeautifulSoup, base_url: str) -> list[str]:
    images = set()
    for img in soup.find_all("img"):
        for attr in ("src", "data-src", "data-large", "data-zoom", "data-image"):
            src = img.get(attr)
            if src and not src.startswith("data:"):
                images.add(urljoin(base_url, src))
    # Look for media URLs in <a> tags
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if "/medias/" in href and any(href.lower().endswith(ext) for ext in (".jpg", ".jpeg", ".png", ".webp")):
            images.add(urljoin(base_url, href))
    return sorted(images)


def extract_pdfs(soup: BeautifulSoup, base_url: str) -> list[str]:
    pdfs = set()
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if href.lower().endswith(".pdf") or ".pdf?" in href.lower():
            pdfs.add(urljoin(base_url, href))
    return sorted(pdfs)


def extract_accordions(soup: BeautifulSoup) -> list[Accordion]:
    """Pull every accordion panel — server-rendered but hidden by CSS."""
    out: list[Accordion] = []
    accordion_root = soup.select_one("#productPageAccordion")
    if not accordion_root:
        return out
    for panel in accordion_root.select(".panel.amw-accordion__panel"):
        heading = panel.select_one(".amw-accordion__heading")
        body = panel.select_one(".amw-accordion__body, .amw-accordion__collapse")
        if heading is None or body is None:
            continue
        # The id attribute on heading is the section id (details/ingredients/etc.)
        sec_id = heading.get("id") or ""
        # Title text — prefer a .amw-accordion__title child if present
        title_node = heading.select_one(".amw-accordion__title") or heading
        title = text_of(title_node)
        out.append(Accordion(
            id=sec_id,
            title=title,
            text=text_of(body),
            html=str(body),
        ))
    return out


def extract_product_basics(soup: BeautifulSoup, html: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    # Name
    h1 = soup.find("h1")
    if h1:
        out["name"] = text_of(h1)
    # SKU / product code from data attribute
    code_node = soup.find(attrs={"data-product-code": True})
    if code_node:
        out["sku"] = code_node["data-product-code"]
    # Yotpo identifiers
    m = re.search(r'yotpo\.com/v1/loader/([A-Za-z0-9]+)', html)
    if m:
        out["yotpo_app_key"] = m.group(1)
    m = re.search(r'yotpo-product-id=["\']([A-Za-z0-9_]+)["\']', html)
    if m:
        out["yotpo_product_id"] = m.group(1)
    # Price (yotpo-price attribute is reliable)
    m = re.search(r'yotpo-price=["\']\$?([\d,.]+)["\']', html)
    if m:
        out["price"] = m.group(1)
    m = re.search(r'yotpo-currency=["\']([A-Z]{3})["\']', html)
    if m:
        out["currency"] = m.group(1)
    # Brand: yotpo-name often "Brand | ProductName" but also explicit
    brand_node = soup.select_one(".amw-product-brand, .amw-page-pdp__brand-name, [class*='brand-name']")
    if brand_node:
        out["brand"] = text_of(brand_node)
    return out


def extract_short_description(soup: BeautifulSoup, meta: dict[str, str]) -> str | None:
    # Try a couple of likely containers
    for sel in [".amw-page-pdp__product-summary", ".amw-product-summary", ".product-summary"]:
        node = soup.select_one(sel)
        if node:
            return text_of(node)
    return meta.get("og:description") or meta.get("description")


def extract_related(soup: BeautifulSoup) -> list[str]:
    codes = set()
    for node in soup.select("[data-product-code]"):
        c = node.get("data-product-code")
        if c:
            codes.add(c)
    return sorted(codes)


# ---------- Variant / sibling SKU picker ----------

def extract_siblings(soup: BeautifulSoup) -> list[Sibling]:
    """Pull every flavor/size/shade option from the variant pair list.

    Authoritative source is `<input class="js-variant-pair">` which carries
    `data-variant1` (label) + `data-product-code` (sibling SKU). The picker
    `<a class="js-color-variant">` is just a UI mirror and is marked active
    via `js-active`.
    """
    out: list[Sibling] = []
    seen_codes: set[str] = set()
    # Determine the currently-selected label from picker (if any)
    active_label = None
    for a in soup.select("a.js-color-variant.js-active"):
        active_label = a.get("data-variant", "").strip()
        if active_label:
            break

    for inp in soup.select("input.js-variant-pair"):
        code = (inp.get("data-product-code") or "").strip()
        label = (inp.get("data-variant1") or "").strip()
        if not code or not label or code in seen_codes:
            continue
        seen_codes.add(code)
        out.append(Sibling(code=code, label=label, selected=(label == active_label)))
    return out


# ---------- PDF typing + language ----------

_MSDS_PAT = re.compile(r"(MSDS|SDS|safety[\s_-]*data)", re.I)
_DEMO_PAT = re.compile(r"demo[\s_-]*guide", re.I)
_GUIDE_PAT = re.compile(r"(guide|brochure|manual)", re.I)
_LANG_PAT = re.compile(r"_US([A-Z]{2})\.pdf", re.I)


def _classify_pdf(url: str, title: str) -> tuple[str, str]:
    blob = f"{url} {title}"
    if _MSDS_PAT.search(blob):
        rtype = "msds"
    elif _DEMO_PAT.search(blob):
        rtype = "demo_guide"
    elif _GUIDE_PAT.search(blob):
        rtype = "guide"
    else:
        rtype = "other"
    m = _LANG_PAT.search(url)
    if m:
        code = m.group(1).upper()
        lang = {"EN": "en", "ES": "es", "FR": "fr"}.get(code, code.lower())
    elif "english" in title.lower():
        lang = "en"
    elif "spanish" in title.lower():
        lang = "es"
    else:
        lang = "unknown"
    return rtype, lang


def extract_typed_pdfs(soup: BeautifulSoup, base_url: str) -> list[TypedPdf]:
    """Walk every PDF link, capture the human title (anchor text or nearest heading)."""
    out: list[TypedPdf] = []
    seen: set[str] = set()
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if not (href.lower().endswith(".pdf") or ".pdf?" in href.lower()):
            continue
        full = urljoin(base_url, href)
        if full in seen:
            continue
        seen.add(full)
        # Prefer .resources-item__title sibling, else anchor text
        title_node = a.select_one(".resources-item__title")
        title = text_of(title_node) if title_node else text_of(a)
        rtype, lang = _classify_pdf(full, title)
        out.append(TypedPdf(url=full, title=title, resource_type=rtype, language=lang))
    return out


# ---------- SVG badges ----------

_BADGE_FILENAME = re.compile(r"/medias/([A-Za-z][A-Za-z0-9]+?)\.svg", re.I)
# Slugs we ignore (UI chrome, not product claims)
_BADGE_BLOCKLIST = {"logo", "search", "cart", "menu", "close", "arrow", "icon"}


def _slug_to_norm(slug: str) -> str:
    """CamelCase / mixed acronym -> snake_case.

    'SugarFree' -> 'sugar_free'
    'NSFContents' -> 'nsf_contents'
    'HDPECertified' -> 'hdpe_certified'
    """
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", slug)
    s = re.sub(r"([a-z\d])([A-Z])", r"\1_\2", s)
    return s.lower()


def extract_badges(soup: BeautifulSoup) -> tuple[list[str], list[str]]:
    """Return (normalized slugs, human titles) for product-merchandising badges."""
    slugs: list[str] = []
    titles: list[str] = []
    seen_slugs: set[str] = set()

    for inner in soup.select(".amw-page-pdp__icon-container-inner"):
        img = inner.find("img")
        title_node = inner.select_one(".amw-page-pdp__icon-title, .product-merchandising-icon__title")
        slug = None
        if img and img.get("src"):
            m = _BADGE_FILENAME.search(img["src"])
            if m:
                raw = m.group(1)
                if raw.lower() not in _BADGE_BLOCKLIST:
                    slug = _slug_to_norm(raw)
        title = text_of(title_node) if title_node else None
        if slug and slug not in seen_slugs:
            seen_slugs.add(slug)
            slugs.append(slug)
            if title:
                titles.append(title)
    return slugs, titles


# ---------- Accordion table parser ----------

def extract_tables(accordions: list[Accordion]) -> list[TableData]:
    """Parse every <table> inside every accordion into headers + rows.

    Header detection: prefer `<thead>` or any `<th>` row; otherwise treat
    the first `<tr>` as the header (common Amway pattern for competitive /
    supplement-facts tables that omit `<thead>`).
    """
    out: list[TableData] = []
    for acc in accordions:
        sub = BeautifulSoup(acc.html, "lxml")
        for tbl in sub.find_all("table"):
            all_trs = tbl.find_all("tr")
            if not all_trs:
                continue
            headers: list[str] = []
            body_trs = list(all_trs)
            thead = tbl.find("thead")
            if thead:
                hdr_tr = thead.find("tr")
                if hdr_tr:
                    headers = [text_of(c) for c in hdr_tr.find_all(["th", "td"])]
                # Body = rows not in thead
                body_trs = [tr for tr in all_trs if tr not in thead.find_all("tr")]
            elif any(tr.find("th") for tr in all_trs):
                first_with_th = next(tr for tr in all_trs if tr.find("th"))
                headers = [text_of(c) for c in first_with_th.find_all(["th", "td"])]
                body_trs = [tr for tr in all_trs if tr is not first_with_th]
            else:
                # Fallback: assume first row is the header
                headers = [text_of(c) for c in all_trs[0].find_all(["th", "td"])]
                body_trs = all_trs[1:]

            rows: list[list[str]] = []
            for tr in body_trs:
                cells = [text_of(td) for td in tr.find_all(["td", "th"])]
                if not cells or (headers and cells == headers):
                    continue
                rows.append(cells)
            if rows:
                out.append(TableData(section=acc.id, headers=headers, rows=rows))
    return out


def extract_ingredient_table(tables: list[TableData]) -> list[dict[str, str]]:
    """Return ingredients table rows as {header: cell} dicts when present."""
    for t in tables:
        if t.section != "ingredients":
            continue
        if not t.headers:
            continue
        keys = [h.lower().replace(" ", "_").rstrip("#").rstrip("_") or f"col{i}" for i, h in enumerate(t.headers)]
        out = []
        for row in t.rows:
            if len(row) != len(keys):
                continue
            out.append({k: v for k, v in zip(keys, row)})
        if out:
            return out
    return []


# ---------- Allergen scan ----------

# Major US/EU allergens + Amway-relevant tags. Word-boundary patterns so "soy"
# matches "Soybean Oil" / "Soy Lecithin" but not "anchovy".
_ALLERGEN_PATTERNS: dict[str, re.Pattern] = {
    "soy":       re.compile(r"\b(soy|soya|soybean|soy lecithin)\b", re.I),
    "milk":      re.compile(r"\b(milk|dairy|whey|casein|lactose)\b", re.I),
    "wheat":     re.compile(r"\b(wheat|gluten)\b", re.I),
    "egg":       re.compile(r"\b(egg|albumin|ovalbumin)\b", re.I),
    "fish":      re.compile(r"\b(fish|cod|tilapia|salmon|tuna)\b", re.I),
    "shellfish": re.compile(r"\b(shellfish|shrimp|crab|lobster|prawn)\b", re.I),
    "tree_nuts": re.compile(r"\b(almond|cashew|hazelnut|pecan|walnut|pistachio|brazil nut)\b", re.I),
    "peanut":    re.compile(r"\b(peanut|groundnut|arachis)\b", re.I),
    "sesame":    re.compile(r"\b(sesame|tahini)\b", re.I),
    "gelatin":   re.compile(r"\b(gelatin|gelatine)\b", re.I),
    "coconut":   re.compile(r"\b(coconut)\b", re.I),
}


def extract_allergens(ingredients_text: str) -> list[str]:
    if not ingredients_text:
        return []
    found = []
    for tag, pat in _ALLERGEN_PATTERNS.items():
        if pat.search(ingredients_text):
            found.append(tag)
    return found


# ---------- Compatibility / restriction parsing ----------

# Phrases we look for. A real-world chatbot answer is "yes/no for X".
_COMPATIBILITY_FLAGS = {
    "he_compatible":      re.compile(r"\b(HE|high.?efficiency)\b.{0,40}(machine|washer|safe|compatible)", re.I),
    "septic_safe":        re.compile(r"\bseptic.{0,15}(safe|friendly|systems?)", re.I),
    "safe_on_colors":     re.compile(r"\bsafe.{0,15}colors?\b", re.I),
    "biodegradable":      re.compile(r"\bbiodegradable\b", re.I),
    "phosphate_free":     re.compile(r"\b(no phosphates?|phosphate.?free)\b", re.I),
    "chlorine_free":      re.compile(r"\bchlorine.?free\b", re.I),
    "dermatologist_tested": re.compile(r"\bdermatologist.?tested\b", re.I),
    "allergy_tested":     re.compile(r"\ballergy.?tested\b", re.I),
    "all_skin_types":     re.compile(r"\b(all|every)\s+skin\s+types?\b", re.I),
}

_RESTRICTION_PAT = re.compile(
    r"(?:do not|don't|avoid|not for use)\s+(?:use\s+)?(?:on\s+|with\s+|in\s+)?([^.;\n]{3,80})",
    re.I,
)


def extract_compatibility(*texts: str) -> dict[str, Any]:
    blob = " ".join(t for t in texts if t)
    if not blob:
        return {}
    flags = [k for k, pat in _COMPATIBILITY_FLAGS.items() if pat.search(blob)]
    restrictions: list[str] = []
    for m in _RESTRICTION_PAT.finditer(blob):
        snippet = m.group(0).strip()
        if 5 < len(snippet) < 120:
            restrictions.append(snippet)
    out: dict[str, Any] = {}
    if flags:
        out["flags"] = flags
    if restrictions:
        # de-dupe close matches
        seen = set()
        uniq = []
        for r in restrictions:
            k = r.lower()[:40]
            if k not in seen:
                seen.add(k)
                uniq.append(r)
        out["restrictions"] = uniq[:8]
    return out


# ---------- Numeric facts (caffeine, calories, size, load count, deposits) ----------

_US_STATE_2 = (
    "AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS "
    "MO MT NE NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC"
).split()


def extract_facts(p: Product) -> dict[str, Any]:
    """Pull quantitative facts out of long_description / accordion text using regex."""
    blobs = [p.long_description or "", p.short_description or ""]
    for a in p.accordions:
        blobs.append(a.text or "")
    blob = " \n ".join(blobs)
    facts: dict[str, Any] = {}

    m = re.search(r"(\d{1,4})\s*mg\s*(?:of\s*)?caffeine", blob, re.I)
    if m:
        facts["caffeine_mg"] = int(m.group(1))

    m = re.search(r"(\d{1,4})\s*calories?\b", blob, re.I)
    if m:
        facts["calories"] = int(m.group(1))

    m = re.search(r"(\d+(?:\.\d+)?)\s*g\s+(?:of\s+)?(?:added\s+)?sugar\b", blob, re.I)
    if m:
        facts["sugar_g"] = float(m.group(1))

    m = re.search(r"(\d+(?:[-–]\d+)?(?:\.\d+)?)\s*g\s+(?:of\s+)?carbs?\b", blob, re.I)
    if m:
        facts["carbs_g"] = m.group(1)

    _word_to_int = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
    m = re.search(
        r"(?:take\s+)?(\d+|one|two|three|four|five|six)\s+(softgels?|capsules?|tablets?|gummies?|pills?|chewables?|caplets?)\s+(?:daily|per day|each day|every day|a day)",
        blob, re.I,
    )
    if m:
        n_raw = m.group(1).lower()
        n = int(n_raw) if n_raw.isdigit() else _word_to_int.get(n_raw)
        if n:
            facts["daily_dose_count"] = n
            facts["daily_dose_form"] = m.group(2).lower().rstrip("s")

    m = re.search(r"up to\s+(\d+)\s+loads", blob, re.I)
    if m:
        facts["load_count"] = int(m.group(1))
    else:
        m = re.search(r"(\d+)\s+loads", blob, re.I)
        if m:
            facts["load_count"] = int(m.group(1))

    # size: "30 mL / 1.0 fl oz", "1 kg (2.2 lbs)", "12 oz"
    m = re.search(r"(\d+(?:\.\d+)?)\s*(mL|ml|L|oz|fl\.?\s*oz|kg|g|lbs?)", blob)
    if m:
        facts["size_value"] = float(m.group(1))
        facts["size_unit"] = m.group(2).lower().replace(" ", "").replace(".", "")

    m = re.search(r"(\d+)\s+(?:softgels?|capsules?|tablets?|cans?|servings?|count)", blob, re.I)
    if m:
        facts["count"] = int(m.group(1))

    # Deposit states ("CA, ME, VT, MA, NY, HI, IA, CT – 5¢ per can")
    state_to_cents: dict[str, int] = {}
    for m in re.finditer(r"((?:[A-Z]{2}(?:,\s*|\s+))+[A-Z]{2})\s*[–\-]\s*(\d+)\s*¢", blob):
        states = [s for s in re.findall(r"\b([A-Z]{2})\b", m.group(1)) if s in _US_STATE_2]
        cents = int(m.group(2))
        for st in states:
            # Highest cents wins on conflict (more conservative for the buyer)
            state_to_cents[st] = max(state_to_cents.get(st, 0), cents)
    if state_to_cents:
        # Group by cents value for compact output
        by_cents: dict[int, list[str]] = {}
        for st, c in state_to_cents.items():
            by_cents.setdefault(c, []).append(st)
        facts["bottle_deposits"] = [
            {"states": sorted(states), "cents_per_can": c}
            for c, states in sorted(by_cents.items())
        ]

    # Application-frequency phrases that show up on skincare products
    if re.search(r"every other night", blob, re.I):
        facts["application_initial"] = "every other night"
    if re.search(r"twice daily|twice a day", blob, re.I):
        facts["application_frequency"] = "twice daily"
    elif re.search(r"once daily|once a day|nightly", blob, re.I):
        facts["application_frequency"] = "once daily"
    if re.search(r"two[\s-]+weeks?|2[\s-]+weeks?", blob, re.I) and "every other night" in blob.lower():
        facts["application_escalation_weeks"] = 2

    return facts


# ---------- Claims / FDA disclaimer ----------

_CLAIM_PATTERNS = [
    re.compile(r"\bThis statement(?:s)? has[^.]+evaluated by the (?:U\.S\.\s*)?Food and Drug[^.]*\.", re.I),
    re.compile(r"\bThis product is not intended to diagnose[^.]*\.", re.I),
]


def extract_claims(p: Product, raw_html: str) -> list[str]:
    found: list[str] = []
    sources = [p.long_description or "", p.short_description or "", raw_html]
    for src in sources:
        for pat in _CLAIM_PATTERNS:
            for m in pat.finditer(src):
                txt = re.sub(r"\s+", " ", m.group(0)).strip()
                if txt and txt not in found:
                    found.append(txt)
    return found


# ---------- JSON-LD fallbacks ----------

def _walk_jsonld(blobs: list[Any]):
    """Yield every dict node inside JSON-LD blobs, recursively."""
    stack = list(blobs)
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            yield node
            for v in node.values():
                if isinstance(v, (dict, list)):
                    stack.append(v)
        elif isinstance(node, list):
            stack.extend(node)


def jsonld_pick_product(blobs: list[Any]) -> dict[str, Any]:
    """Find the schema.org Product node and return useful fields normalized."""
    out: dict[str, Any] = {}
    for node in _walk_jsonld(blobs):
        if node.get("@type") == "Product":
            for key in ("brand", "sku", "productID", "gtin", "mpn", "color"):
                v = node.get(key)
                if v and key not in out:
                    if key == "brand" and isinstance(v, dict):
                        out["brand"] = v.get("name")
                    else:
                        out[key] = v
        if node.get("@type") == "Offer":
            if "price" not in out and node.get("price"):
                out["price"] = str(node["price"])
            if "currency" not in out and node.get("priceCurrency"):
                out["currency"] = node["priceCurrency"]
            if "availability" not in out and node.get("availability"):
                avail = node["availability"]
                if isinstance(avail, str):
                    # "https://schema.org/InStock" -> "InStock"
                    out["availability"] = avail.split("/")[-1]
        if node.get("@type") == "AggregateRating":
            if node.get("ratingValue"):
                try:
                    out["rating_avg"] = float(node["ratingValue"])
                except Exception:
                    pass
            if node.get("ratingCount"):
                try:
                    out["rating_count"] = int(node["ratingCount"])
                except Exception:
                    pass
    return out


# ---------- Conflict detection ----------

def detect_conflicts(p: Product) -> list[dict[str, Any]]:
    warnings: list[dict[str, Any]] = []
    # load_count: long_description vs SKU label / size string
    blob = (p.long_description or "") + " " + (p.short_description or "")
    matches = sorted({int(m) for m in re.findall(r"(\d+)\s+loads", blob, re.I)})
    if len(matches) > 1:
        warnings.append({
            "field": "load_count",
            "values": matches,
            "note": "multiple load-count numbers present in description",
        })
    # daily_dose_count vs label
    return warnings


def parse_product_html(url: str, html: str) -> Product:
    soup = BeautifulSoup(html, "lxml")
    meta = extract_meta(soup)
    jsonld = extract_jsonld(soup)
    basics = extract_product_basics(soup, html)
    accordions = extract_accordions(soup)
    breadcrumb = extract_breadcrumb(soup)
    images = extract_images(soup, url)
    pdfs = extract_pdfs(soup, url)
    short_desc = extract_short_description(soup, meta)
    related = extract_related(soup)
    # product_id from URL: -p-XXXX
    m = re.search(r"-p-([A-Za-z0-9]+)", url)
    pid = m.group(1) if m else basics.get("sku") or "unknown"

    p = Product(
        product_id=pid,
        url=url,
        name=basics.get("name") or unescape(meta.get("og:title", "") or ""),
        brand=basics.get("brand"),
        price=basics.get("price"),
        currency=basics.get("currency"),
        sku=basics.get("sku"),
        short_description=short_desc,
        breadcrumb=breadcrumb,
        images=images,
        pdfs=pdfs,
        accordions=accordions,
        meta=meta,
        jsonld=jsonld,
        yotpo_app_key=basics.get("yotpo_app_key"),
        yotpo_product_id=basics.get("yotpo_product_id"),
        related_product_codes=[c for c in related if c != pid],
    )

    # Long description: prefer the 'details' accordion body
    for a in accordions:
        if a.id == "details":
            p.long_description = a.text
            break

    # ---------- structured upgrades ----------

    # JSON-LD fallback fills brand / availability / rating / gtin
    jl = jsonld_pick_product(jsonld)
    if not p.brand and jl.get("brand"):
        p.brand = jl["brand"]
    if not p.price and jl.get("price"):
        p.price = jl["price"]
    if not p.currency and jl.get("currency"):
        p.currency = jl["currency"]
    if not p.availability and jl.get("availability"):
        p.availability = jl["availability"]
    if not p.rating_avg and jl.get("rating_avg") is not None:
        p.rating_avg = jl["rating_avg"]
    if not p.rating_count and jl.get("rating_count") is not None:
        p.rating_count = jl["rating_count"]

    # Sibling SKUs from variant picker
    p.siblings = extract_siblings(soup)

    # Typed PDFs (resource_type + language)
    p.pdfs_typed = extract_typed_pdfs(soup, url)

    # Badges from SVG filenames
    p.badges, p.badge_titles = extract_badges(soup)

    # Tables inside accordions (ingredients, supplement-facts, competitive, etc.)
    p.tables = extract_tables(accordions)
    p.ingredient_table = extract_ingredient_table(p.tables)

    # Allergen scan over ingredients accordion text
    ingredients_text = ""
    for a in accordions:
        if a.id == "ingredients":
            ingredients_text = a.text
            break
    p.allergens = extract_allergens(ingredients_text or (p.long_description or ""))

    # Compatibility / restriction flags
    instr_text = ""
    faq_text = ""
    for a in accordions:
        if a.id == "instructions":
            instr_text = a.text
        elif a.id == "faqs":
            faq_text = a.text
    p.compatibility = extract_compatibility(p.long_description or "", instr_text, faq_text)

    # Numeric + structured facts
    p.facts = extract_facts(p)

    # Claims / disclaimers
    p.claims = extract_claims(p, html)

    # Data-quality warnings (conflicting numbers etc.)
    p.data_quality_warnings = detect_conflicts(p)

    return p


# ---------- Yotpo (reviews + Q&A) ----------
#
# Yotpo's public widget API isn't behind DataDome, so we use stdlib urllib here.
# That gives us threadsafety (curl_cffi sessions aren't safe to share) and lets
# us fan out paged fetches via a ThreadPoolExecutor.


def _yotpo_get_json(url: str, timeout: int = 20) -> dict | None:
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError, TimeoutError):
        return None


def _yotpo_reviews_url(app_key: str, product_id: str, page: int) -> str:
    return (
        f"https://api.yotpo.com/v1/widget/{app_key}/products/{product_id}/reviews.json"
        f"?per_page={YOTPO_REVIEWS_PER_PAGE}&page={page}&sort=date"
    )


def _yotpo_questions_url(app_key: str, product_id: str, page: int) -> str:
    return (
        f"https://api.yotpo.com/products/{app_key}/{product_id}/questions"
        f"?per_page={YOTPO_QUESTIONS_PER_PAGE}&page={page}"
    )


def fetch_yotpo_reviews_page(app_key: str, product_id: str, page: int) -> dict:
    """Fetch one Yotpo reviews page; returns the `response` dict (or {} on error)."""
    data = _yotpo_get_json(_yotpo_reviews_url(app_key, product_id, page))
    return ((data or {}).get("response") or {}) if data else {}


def fetch_yotpo_questions_page(app_key: str, product_id: str, page: int) -> dict:
    data = _yotpo_get_json(_yotpo_questions_url(app_key, product_id, page))
    return ((data or {}).get("response") or {}) if data else {}


def fetch_yotpo_reviews_all(app_key: str, product_id: str, page1: dict | None = None) -> tuple[list[dict], dict]:
    """Return (all_reviews, bottomline). If `page1` already fetched, reuse it."""
    resp1 = page1 if page1 is not None else fetch_yotpo_reviews_page(app_key, product_id, 1)
    bottomline = resp1.get("bottomline", {}) or {}
    reviews: list[dict] = list(resp1.get("reviews") or [])
    pagination = resp1.get("pagination") or {}
    total = pagination.get("total")
    per_page = pagination.get("per_page") or YOTPO_REVIEWS_PER_PAGE
    if not reviews or total is None:
        return reviews, bottomline
    if len(reviews) >= total:
        return reviews, bottomline
    last_page = min(200, (total + per_page - 1) // per_page)
    remaining_pages = list(range(2, last_page + 1))
    if not remaining_pages:
        return reviews, bottomline
    results: dict[int, list[dict]] = {}
    with ThreadPoolExecutor(max_workers=YOTPO_PAGE_PARALLELISM) as ex:
        future_to_page = {ex.submit(fetch_yotpo_reviews_page, app_key, product_id, p): p for p in remaining_pages}
        for fut in as_completed(future_to_page):
            p = future_to_page[fut]
            try:
                resp = fut.result()
            except Exception:
                resp = {}
            results[p] = list(resp.get("reviews") or [])
    for p in remaining_pages:
        reviews.extend(results.get(p, []))
    return reviews, bottomline


def fetch_yotpo_questions_all(app_key: str, product_id: str, page1: dict | None = None) -> list[dict]:
    resp1 = page1 if page1 is not None else fetch_yotpo_questions_page(app_key, product_id, 1)
    questions: list[dict] = list(resp1.get("questions") or [])
    total = resp1.get("total_questions") or len(questions)
    if not questions or len(questions) >= total:
        return questions
    last_page = min(50, (total + YOTPO_QUESTIONS_PER_PAGE - 1) // YOTPO_QUESTIONS_PER_PAGE)
    remaining_pages = list(range(2, last_page + 1))
    if not remaining_pages:
        return questions
    results: dict[int, list[dict]] = {}
    with ThreadPoolExecutor(max_workers=YOTPO_PAGE_PARALLELISM) as ex:
        future_to_page = {ex.submit(fetch_yotpo_questions_page, app_key, product_id, p): p for p in remaining_pages}
        for fut in as_completed(future_to_page):
            p = future_to_page[fut]
            try:
                resp = fut.result()
            except Exception:
                resp = {}
            results[p] = list(resp.get("questions") or [])
    for p in remaining_pages:
        questions.extend(results.get(p, []))
    return questions


def derive_yotpo_product_id_from_url(url: str) -> str | None:
    """Extract product code from a PDP URL and produce the Yotpo product_id."""
    m = re.search(r"/p-p-([A-Za-z0-9]+)", url)
    if not m:
        m = re.search(r"-p-([A-Za-z0-9]+)(?:[/?#]|$)", url)
    if not m:
        return None
    return YOTPO_PRODUCT_ID_TEMPLATE.format(code=m.group(1))


# ---------- Chunk emitter for embedding ----------

def emit_chunks(p: Product, reviews: list[dict], questions: list[dict]) -> list[str]:
    chunks: list[str] = []
    if p.name:
        head = [f"Product: {p.name}"]
        if p.brand:
            head.append(f"Brand: {p.brand}")
        if p.sku:
            head.append(f"SKU: {p.sku}")
        if p.price:
            head.append(f"Price: {p.price} {p.currency or ''}".strip())
        if p.availability:
            head.append(f"Availability: {p.availability}")
        if p.breadcrumb:
            head.append("Category: " + " > ".join(p.breadcrumb))
        chunks.append("\n".join(head))
    if p.short_description:
        chunks.append(f"Summary: {p.short_description}")
    if p.badges:
        chunks.append("Badges: " + ", ".join(p.badge_titles or p.badges))
    if p.allergens:
        chunks.append("Contains allergens: " + ", ".join(p.allergens))
    if p.compatibility:
        parts = []
        if p.compatibility.get("flags"):
            parts.append("Flags: " + ", ".join(p.compatibility["flags"]))
        if p.compatibility.get("restrictions"):
            parts.append("Restrictions: " + " | ".join(p.compatibility["restrictions"]))
        if parts:
            chunks.append("Compatibility/Restrictions:\n" + "\n".join(parts))
    if p.facts:
        fact_lines = [f"{k}: {v}" for k, v in p.facts.items()]
        chunks.append("Key facts:\n" + "\n".join(fact_lines))
    if p.siblings:
        sib_lines = [f"- {s.label} (code {s.code}){' [selected]' if s.selected else ''}" for s in p.siblings]
        chunks.append(f"Sibling variants ({len(p.siblings)}):\n" + "\n".join(sib_lines))
    if p.pdfs_typed:
        pdf_lines = [f"- [{t.resource_type}/{t.language}] {t.title}: {t.url}" for t in p.pdfs_typed]
        chunks.append("Resources (PDFs):\n" + "\n".join(pdf_lines))
    if p.ingredient_table:
        rows = [", ".join(f"{k}={v}" for k, v in row.items()) for row in p.ingredient_table]
        chunks.append("Ingredients table:\n" + "\n".join(rows))
    for tbl in p.tables:
        if tbl.section in {"ingredients"}:
            continue  # already emitted as ingredient_table when applicable
        if not tbl.rows:
            continue
        header_str = " | ".join(tbl.headers) if tbl.headers else ""
        row_lines = [" | ".join(r) for r in tbl.rows]
        body = (header_str + "\n" + "\n".join(row_lines)).strip()
        chunks.append(f"Table [{tbl.section}]:\n{body}")
    if p.claims:
        chunks.append("Disclaimers/Claims:\n" + "\n".join(p.claims))
    for a in p.accordions:
        if a.text and len(a.text) > 30:
            chunks.append(f"[{a.title or a.id}]\n{a.text}")
    if p.rating_avg is not None and p.rating_count:
        chunks.append(f"Customer rating: {p.rating_avg:.2f}/5 from {p.rating_count} reviews")
    for r in reviews:
        title = (r.get("title") or "").strip()
        content = (r.get("content") or "").strip()
        score = r.get("score")
        if not content and not title:
            continue
        chunks.append(
            f"Review (★{score}): {title}\n{content}".strip()
        )
    for q in questions:
        qtext = (q.get("content") or q.get("question") or "").strip()
        for a in q.get("answers", []) or []:
            atext = (a.get("content") or a.get("answer") or "").strip()
            if qtext and atext:
                chunks.append(f"Q: {qtext}\nA: {atext}")
    return chunks


# ---------- Driver ----------

def normalize_input(token: str) -> str:
    """Accepts a full URL or a bare product code (e.g. A4300) and returns a URL."""
    if token.startswith("http"):
        return token
    # treat as product code; the URL slug doesn't actually matter for the server
    return f"{BASE}{PDP_PATH}/p-p-{token}"


def scrape_one(session: AmwaySession, raw_input: str) -> dict | None:
    url = normalize_input(raw_input)
    print(f"\n[scrape] {url}")
    t0 = time.perf_counter()

    # Derive Yotpo identifiers from the URL itself so we can fire the first
    # reviews + Q&A pages in parallel with the PDP fetch — saving ~one round trip.
    guessed_yotpo_pid = derive_yotpo_product_id_from_url(url)

    pdp_result: dict[str, Any] = {}
    yotpo_reviews_page1: dict = {}
    yotpo_questions_page1: dict = {}

    def _do_pdp():
        r = session.get(url, referer=HOMEPAGE)
        pdp_result["response"] = r

    def _do_reviews_page1():
        if guessed_yotpo_pid:
            return fetch_yotpo_reviews_page(YOTPO_APP_KEY_DEFAULT, guessed_yotpo_pid, 1)
        return {}

    def _do_questions_page1():
        if guessed_yotpo_pid:
            return fetch_yotpo_questions_page(YOTPO_APP_KEY_DEFAULT, guessed_yotpo_pid, 1)
        return {}

    with ThreadPoolExecutor(max_workers=3) as ex:
        f_pdp = ex.submit(_do_pdp)
        f_rev1 = ex.submit(_do_reviews_page1)
        f_q1 = ex.submit(_do_questions_page1)
        f_pdp.result()
        try:
            yotpo_reviews_page1 = f_rev1.result() or {}
        except Exception:
            yotpo_reviews_page1 = {}
        try:
            yotpo_questions_page1 = f_q1.result() or {}
        except Exception:
            yotpo_questions_page1 = {}

    r = pdp_result.get("response")
    if r is None or r.status_code != 200:
        print(f"  [scrape] failed: status={getattr(r,'status_code',None)}")
        return None
    html = r.text
    if "captcha-delivery" in html or "geo.captcha" in html:
        print("  [scrape] hit captcha shell — aborting this product")
        return None
    final_url = str(r.url)
    # Detect login / discontinued-product redirects — Amway sends these to
    # account2.amwayglobal.com or to a SSO landing page, where there's no
    # product to extract. Skip cleanly so we don't pollute scraped_data/unknown/.
    if (
        "/p-" not in final_url
        and "amway.com" not in final_url.lower()
    ) or "account2.amwayglobal.com" in final_url or "amwayglobal.com/?jansKey" in final_url:
        print(f"  [scrape] redirected to non-PDP url ({final_url[:80]}) — likely IBO/auth-gated; skipping")
        return None
    # If still on amway.com but the PDP code is missing from the final URL
    # (e.g. canonical rewrite stripped it), parse using the input URL so we
    # don't fall back to the literal "unknown" bucket.
    parse_url = final_url if re.search(r"-p-[A-Za-z0-9]+", final_url) else url
    p = parse_product_html(parse_url, html)
    if p.product_id == "unknown":
        print(f"  [scrape] could not derive product_id from {url[:80]} — skipping")
        return None
    print(f"  [scrape] product_id={p.product_id} name={(p.name or '')[:80]!r}")
    print(f"  [scrape] accordions={[a.id for a in p.accordions]}")
    print(f"  [scrape] images={len(p.images)} pdfs={len(p.pdfs)} related={len(p.related_product_codes)}")

    out_dir = OUT_ROOT / p.product_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "raw.html").write_text(html, encoding="utf-8")

    # Yotpo: if our URL-derived identifiers match the page's, reuse the
    # already-fetched page-1 results; otherwise refetch with the page's IDs.
    reviews: list[dict] = []
    questions: list[dict] = []
    app_key = p.yotpo_app_key or YOTPO_APP_KEY_DEFAULT
    pid = p.yotpo_product_id or guessed_yotpo_pid
    if app_key and pid:
        same_ids = (app_key == YOTPO_APP_KEY_DEFAULT and pid == guessed_yotpo_pid)
        rev_page1 = yotpo_reviews_page1 if same_ids else None
        q_page1 = yotpo_questions_page1 if same_ids else None
        print(f"  [yotpo] app={app_key[:10]}.. pid={pid} (page-1 prefetch: {same_ids})")

        # Fan out remaining pages concurrently for both reviews and Q&A.
        with ThreadPoolExecutor(max_workers=2) as ex:
            f_rev = ex.submit(fetch_yotpo_reviews_all, app_key, pid, rev_page1)
            f_q = ex.submit(fetch_yotpo_questions_all, app_key, pid, q_page1)
            try:
                reviews, bottomline = f_rev.result()
            except Exception as e:
                print(f"  [yotpo] reviews error: {e}")
                reviews, bottomline = [], {}
            try:
                questions = f_q.result()
            except Exception as e:
                print(f"  [yotpo] Q&A error: {e}")
                questions = []

        print(f"  [yotpo] reviews={len(reviews)} (claimed total: {bottomline.get('total_review')}) Q&A={len(questions)}")
        if bottomline:
            p.rating_avg = bottomline.get("average_score")
            p.rating_count = bottomline.get("total_review")
    else:
        print("  [yotpo] no Yotpo identifiers found on page — skipping reviews")

    (out_dir / "product.json").write_text(
        json.dumps(asdict(p), indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    (out_dir / "reviews.json").write_text(
        json.dumps(reviews, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    (out_dir / "questions.json").write_text(
        json.dumps(questions, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )

    chunks = emit_chunks(p, reviews, questions)
    (out_dir / "chunks.txt").write_text("\n\n---\n\n".join(chunks), encoding="utf-8")

    elapsed = time.perf_counter() - t0
    print(f"  [scrape] wrote {out_dir} ({len(chunks)} chunks) in {elapsed:.2f}s")
    return {
        "product_id": p.product_id,
        "name": p.name,
        "accordions": [a.id for a in p.accordions],
        "reviews": len(reviews),
        "questions": len(questions),
        "chunks": len(chunks),
        "elapsed_s": round(elapsed, 2),
    }


import threading

_thread_local = threading.local()


def _get_session() -> AmwaySession:
    sess = getattr(_thread_local, "session", None)
    if sess is None:
        sess = AmwaySession()
        _thread_local.session = sess
    return sess


def _target_to_product_code(token: str) -> str | None:
    if token.startswith("http"):
        m = re.search(r"-p-([A-Za-z0-9]+)(?:[/?#]|$)", token)
        return m.group(1) if m else None
    return token


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="*", help="Product URLs or product codes (e.g. A4300)")
    ap.add_argument("--from-file", help="Path to a text file of URLs/codes (one per line)")
    ap.add_argument("--parallel", type=int, default=1, help="Number of products to scrape in parallel (default 1)")
    ap.add_argument("--skip-existing", action="store_true", help="Skip products that already have product.json in scraped_data/")
    args = ap.parse_args()

    targets: list[str] = list(args.targets)
    if args.from_file:
        with open(args.from_file) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    targets.append(line)
    if not targets:
        ap.error("Provide at least one URL or product code, or use --from-file")

    if args.skip_existing:
        before = len(targets)
        kept = []
        for t in targets:
            code = _target_to_product_code(t)
            if code and (OUT_ROOT / code / "product.json").exists():
                continue
            kept.append(t)
        targets = kept
        print(f"[main] skip-existing: {before - len(targets)} already scraped, {len(targets)} remaining")
        if not targets:
            print("[main] nothing to do")
            sys.exit(0)

    results: list[dict] = []
    failures: list[str] = []
    lock = threading.Lock()

    def _worker(tgt: str) -> dict | None:
        try:
            res = scrape_one(_get_session(), tgt)
            time.sleep(PDP_REQUEST_PAUSE)
            return res
        except Exception as e:
            print(f"  [scrape] EXCEPTION on {tgt}: {e}")
            return None

    if args.parallel <= 1:
        for tgt in targets:
            res = _worker(tgt)
            if res:
                results.append(res)
            else:
                failures.append(tgt)
    else:
        print(f"[main] running with {args.parallel} parallel workers across {len(targets)} targets")
        with ThreadPoolExecutor(max_workers=args.parallel) as ex:
            future_to_tgt = {ex.submit(_worker, t): t for t in targets}
            for fut in as_completed(future_to_tgt):
                tgt = future_to_tgt[fut]
                res = fut.result()
                with lock:
                    if res:
                        results.append(res)
                    else:
                        failures.append(tgt)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for r in sorted(results, key=lambda x: x.get("elapsed_s", 0), reverse=True):
        print(f"  {r['product_id']:>10}  {r.get('elapsed_s', 0):>6.2f}s  acc={len(r['accordions'])}  reviews={r['reviews']:>4}  Q&A={r['questions']:>3}  chunks={r['chunks']:>4}  {(r['name'] or '')[:60]}")
    print(f"\n{len(results)}/{len(targets)} scraped successfully")
    if failures:
        fail_path = OUT_ROOT / "_failures.txt"
        fail_path.write_text("\n".join(failures), encoding="utf-8")
        print(f"[main] {len(failures)} failures written to {fail_path}")
    sys.exit(0 if results else 1)


if __name__ == "__main__":
    main()
