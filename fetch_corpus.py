"""
fetch_corpus.py — OPTIONAL online corpus fetcher. Zero cost, zero accounts:
uses two free, legal, no-key APIs:

  - arXiv API      (export.arxiv.org)  — preprints, strong for math/CS/physics
  - OpenAlex API   (api.openalex.org)  — scholarly index with open-access
                                         PDF locations and venue metadata

It downloads ONLY open-access copies. It cannot bypass paywalls and will not
try. Quartiles: OpenAlex does not expose Scimago quartiles, so results are
ranked by citation count and recency as a proxy — verify venues yourself at
scimagojr.com before trusting a paper with a load-bearing claim.

Honest limitation: an auto-fetched corpus is keyword-matched, not judgment-
matched. Review what lands in corpus/ and delete the off-topic ones before
approving the corpus.
"""

import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

CORPUS_DIR = Path(__file__).parent / "corpus"
UA = {"User-Agent": "local-research-pipeline/1.0 (personal academic use)"}

ARXIV_API = "http://export.arxiv.org/api/query"
OPENALEX_API = "https://api.openalex.org/works"


def _http_json(url, timeout=30):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _http_bytes(url, timeout=60):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _slug(text, maxlen=40):
    s = re.sub(r"[^a-zA-Z0-9]+", "_", text.lower()).strip("_")
    return s[:maxlen].rstrip("_") or "untitled"


def _safe_name(author, year, title):
    return f"{_slug(author or 'anon', 18)}{year or 'nd'}_{_slug(title, 35)}.pdf"


# ----------------------------------------------------------------------
def search_arxiv(topic, max_results=8):
    """Return [{title, authors, year, pdf_url, source}] from arXiv."""
    q = urllib.parse.urlencode({
        "search_query": f"all:{topic}",
        "start": 0, "max_results": max_results,
        "sortBy": "relevance",
    })
    req = urllib.request.Request(f"{ARXIV_API}?{q}", headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        feed = r.read().decode("utf-8")
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in ET.fromstring(feed).findall("a:entry", ns):
        title = (e.findtext("a:title", "", ns) or "").strip().replace("\n", " ")
        year = (e.findtext("a:published", "", ns) or "")[:4]
        first_author = e.find("a:author/a:name", ns)
        author = (first_author.text or "").split()[-1] if first_author is not None else "anon"
        pdf = None
        for link in e.findall("a:link", ns):
            if link.get("title") == "pdf" or link.get("type") == "application/pdf":
                pdf = link.get("href")
        if pdf:
            out.append({"title": title, "author": author, "year": year,
                        "pdf_url": pdf, "venue": "arXiv preprint",
                        "cites": 0, "origin": "arxiv"})
    return out


def search_openalex(topic, max_results=15, from_year=2019):
    """Return open-access works from OpenAlex with direct PDF URLs."""
    params = urllib.parse.urlencode({
        "search": topic,
        "filter": (f"open_access.is_oa:true,"
                   f"from_publication_date:{from_year}-01-01,"
                   f"type:article"),
        "sort": "relevance_score:desc",
        "per-page": max_results,
    })
    data = _http_json(f"{OPENALEX_API}?{params}")
    out = []
    for w in data.get("results", []):
        loc = w.get("best_oa_location") or {}
        pdf = loc.get("pdf_url")
        if not pdf:
            continue
        first = (w.get("authorships") or [{}])[0].get("author", {})
        author = (first.get("display_name") or "anon").split()[-1]
        venue = ((w.get("primary_location") or {}).get("source") or {}) \
            .get("display_name") or "unknown venue"
        out.append({
            "title": w.get("title") or "untitled",
            "author": author,
            "year": str(w.get("publication_year") or "nd"),
            "pdf_url": pdf,
            "venue": venue,
            "cites": w.get("cited_by_count", 0),
            "origin": "openalex",
        })
    return out


# ----------------------------------------------------------------------
def fetch(topic, target=12, include_arxiv=True, verbose=True):
    """
    Search both APIs, dedupe by title, rank (citations + recency),
    download up to `target` PDFs into corpus/. Returns list of saved files.
    """
    CORPUS_DIR.mkdir(exist_ok=True)
    candidates = []
    try:
        candidates += search_openalex(topic, max_results=target * 2)
    except Exception as e:
        print(f"  OpenAlex search failed ({e}) — continuing with arXiv only.")
    if include_arxiv:
        try:
            candidates += search_arxiv(topic, max_results=target)
        except Exception as e:
            print(f"  arXiv search failed ({e}).")

    if not candidates:
        print("  No open-access candidates found. Check your internet "
              "connection, or broaden the topic phrasing.")
        return []

    # Dedupe by normalized title
    seen, unique = set(), []
    for c in candidates:
        key = _slug(c["title"], 60)
        if key not in seen:
            seen.add(key)
            unique.append(c)

    # Rank: published-venue first, then citations, then recency
    def score(c):
        venue_bonus = 0 if c["origin"] == "arxiv" else 1000
        try:
            yr = int(c["year"])
        except ValueError:
            yr = 0
        return venue_bonus + min(c["cites"], 500) + (yr - 2000) * 2
    unique.sort(key=score, reverse=True)

    saved = []
    for c in unique:
        if len(saved) >= target:
            break
        fname = _safe_name(c["author"], c["year"], c["title"])
        dest = CORPUS_DIR / fname
        if dest.exists():
            continue
        try:
            if verbose:
                print(f"  downloading: {c['title'][:70]}...")
                print(f"     venue: {c['venue']} ({c['year']}, "
                      f"{c['cites']} citations)")
            blob = _http_bytes(c["pdf_url"])
            if not blob[:5].startswith(b"%PDF"):
                if verbose:
                    print("     skipped: link did not return a real PDF.")
                continue
            dest.write_bytes(blob)
            saved.append(fname)
            time.sleep(1.0)  # be polite to free APIs
        except Exception as e:
            if verbose:
                print(f"     skipped ({e})")

    if verbose:
        print(f"\n  Saved {len(saved)} PDFs to {CORPUS_DIR}")
        if saved:
            print("  REVIEW THEM: delete off-topic papers, check venues on "
                  "scimagojr.com, and add any key paywalled papers you can "
                  "obtain legitimately. The machine matched keywords; "
                  "judgment is yours.")
    return saved


if __name__ == "__main__":
    import sys
    topic = " ".join(sys.argv[1:]) or input("Topic > ").strip()
    fetch(topic)
