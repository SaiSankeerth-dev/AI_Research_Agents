"""
fetch.py — OPTIONAL online corpus fetcher (the one module that uses internet).

Downloads LEGAL open-access PDFs only, from:
  1. arXiv API            — preprints/author manuscripts (math.NA is rich
                            for numerical analysis topics)
  2. Semantic Scholar API  — its openAccessPdf field points to publisher OA
                            or author-archived copies of journal papers

No API keys, no accounts. Pure stdlib (urllib).

HONEST LIMITS:
- Cannot fetch paywalled papers; will never try.
- Cannot verify journal quartile automatically. Filenames embed venue+year;
  YOU check venues on scimagojr.com and delete weak ones before generating.
- arXiv versions may differ slightly from the journal version of record —
  fine for gap analysis, but cite the published version in your manuscript.
"""

import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

CORPUS_DIR = Path(__file__).parent / "corpus"
UA = {"User-Agent": "research-agents/1.0 (academic literature collection)"}

ARXIV_API = "http://export.arxiv.org/api/query"
S2_API = "https://api.semanticscholar.org/graph/v1/paper/search"


def _get(url, timeout=40, binary=False):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
    return data if binary else data.decode("utf-8", errors="replace")


def _safe_name(s, maxlen=40):
    s = re.sub(r"[^a-zA-Z0-9]+", "_", s).strip("_").lower()
    return s[:maxlen] or "paper"


# ----------------------------------------------------------------------
def search_arxiv(query, limit=10):
    url = (f"{ARXIV_API}?search_query=all:{urllib.parse.quote(query)}"
           f"&start=0&max_results={limit}&sortBy=relevance")
    try:
        xml = _get(url)
    except Exception as e:
        print(f"  arXiv search failed: {e}")
        return []
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for entry in ET.fromstring(xml).findall("a:entry", ns):
        title = (entry.findtext("a:title", "", ns) or "").strip()
        year = (entry.findtext("a:published", "", ns) or "")[:4]
        authors = [a.findtext("a:name", "", ns)
                   for a in entry.findall("a:author", ns)]
        pdf = None
        for link in entry.findall("a:link", ns):
            if link.get("title") == "pdf" or \
                    link.get("type") == "application/pdf":
                pdf = link.get("href")
        if pdf and title:
            out.append({"title": re.sub(r"\s+", " ", title), "year": year,
                        "first_author": (authors[0].split()[-1]
                                         if authors else "anon"),
                        "venue": "arxiv", "pdf": pdf, "src": "arxiv"})
    return out


def search_semanticscholar(query, limit=10):
    url = (f"{S2_API}?query={urllib.parse.quote(query)}&limit={limit}"
           f"&fields=title,year,venue,authors,openAccessPdf,"
           f"externalIds,citationCount&openAccessPdf")
    try:
        data = json.loads(_get(url))
    except Exception as e:
        print(f"  Semantic Scholar search failed: {e} "
              "(rate-limited? wait a minute and retry)")
        return []
    out = []
    for p in data.get("data", []):
        oa = p.get("openAccessPdf") or {}
        if not oa.get("url"):
            continue
        authors = p.get("authors") or []
        out.append({
            "title": p.get("title", ""),
            "year": str(p.get("year") or ""),
            "first_author": (authors[0]["name"].split()[-1]
                             if authors else "anon"),
            "venue": p.get("venue") or "unknown_venue",
            "pdf": oa["url"],
            "citations": p.get("citationCount", 0),
            "src": "s2",
        })
    return out


# ----------------------------------------------------------------------
def _download(item, idx):
    venue_tag = _safe_name(item["venue"], 24)
    fname = (f"{item['src']}_{_safe_name(item['first_author'],12)}"
             f"{item['year']}_{venue_tag}_{_safe_name(item['title'],28)}.pdf")
    dest = CORPUS_DIR / fname
    if dest.exists():
        print(f"  [{idx}] already have: {fname}")
        return True
    try:
        data = _get(item["pdf"], timeout=90, binary=True)
        if not data[:5].startswith(b"%PDF"):
            print(f"  [{idx}] not a direct PDF (landing page?) — skipped: "
                  f"{item['title'][:60]}")
            return False
        dest.write_bytes(data)
        print(f"  [{idx}] saved {fname} ({len(data)//1024} KB)")
        return True
    except Exception as e:
        print(f"  [{idx}] download failed ({e}): {item['title'][:60]}")
        return False


def fetch_corpus(queries, per_query=6, target=14):
    """Run all queries against both sources, dedupe by title, download OA
    PDFs into corpus/ until `target` files exist. Returns count on disk."""
    CORPUS_DIR.mkdir(exist_ok=True)
    seen_titles = set()
    candidates = []
    for q in queries:
        q = q.strip().strip('"')
        if not q:
            continue
        print(f'\nSearching: "{q}"')
        results = search_arxiv(q, per_query) + \
            search_semanticscholar(q, per_query)
        time.sleep(1.5)  # be polite to free APIs
        for r in results:
            key = re.sub(r"\W+", "", r["title"].lower())[:60]
            if key and key not in seen_titles:
                seen_titles.add(key)
                candidates.append(r)
        print(f"  {len(results)} hits, {len(candidates)} unique so far")

    # Prefer journal-venue S2 results and cited papers, then arXiv
    candidates.sort(key=lambda r: (r["src"] != "s2",
                                   -r.get("citations", 0)))
    got = len(list(CORPUS_DIR.glob("*.pdf")))
    for i, item in enumerate(candidates, 1):
        if got >= target:
            break
        if _download(item, i):
            got = len(list(CORPUS_DIR.glob("*.pdf")))
        time.sleep(1.0)

    print(f"\nCorpus now contains {got} PDF(s) in {CORPUS_DIR}")
    if got:
        print("REVIEW BEFORE GENERATING: open each PDF, delete anything "
              "off-topic,\nand check venues on scimagojr.com — the fetcher "
              "cannot judge quality.")
    return got
