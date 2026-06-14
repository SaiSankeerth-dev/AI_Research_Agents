"""
corpus.py — Ingest the Q1/Q2 papers YOU downloaded into corpus/ as PDFs.
Extracts text (pypdf), chunks it, and provides BM25 retrieval implemented
in pure Python so the system stays dependency-light and fully offline.

Reality check: this system cannot fetch journals for you. Scopus / Web of
Science / publisher access is your job. Garbage corpus in = garbage paper out.
"""

import json
import math
import os
import re
from collections import Counter
from pathlib import Path

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

CORPUS_DIR = Path(__file__).parent / "corpus"
CACHE_FILE = Path(__file__).parent / "output" / "corpus_cache.json"

_TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z\-]+")
_STOP = set("""a an the and or of to in on for with by is are was were be been
this that these those it its as at from we our their his her which who whom
not no but if then than can may might will would should could have has had
do does did such also more most other into over under between""".split())


def _tokens(text):
    return [t.lower() for t in _TOKEN_RE.findall(text)
            if t.lower() not in _STOP and len(t) > 2]


def _chunk(text, target_words=350, overlap=60):
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunks.append(" ".join(words[i:i + target_words]))
        i += target_words - overlap
    return [c for c in chunks if len(c.split()) > 40]


def ingest(force=False):
    """Extract and chunk every PDF in corpus/. Caches to JSON."""
    if PdfReader is None:
        raise RuntimeError("pip install pypdf")
    if CACHE_FILE.exists() and not force:
        cached = json.loads(CACHE_FILE.read_text())
        on_disk = sorted(p.name for p in CORPUS_DIR.glob("*.pdf"))
        if cached.get("files") == on_disk:
            return cached["chunks"]

    pdfs = sorted(CORPUS_DIR.glob("*.pdf"))
    if not pdfs:
        raise RuntimeError(
            f"No PDFs found in {CORPUS_DIR}.\n"
            "Download 8-20 Q1/Q2 papers on your topic (Scopus, Web of Science,\n"
            "publisher sites, or open-access copies) and place them there first."
        )

    chunks = []
    for pdf in pdfs:
        try:
            reader = PdfReader(str(pdf))
            text = "\n".join((page.extract_text() or "") for page in reader.pages)
            text = re.sub(r"\s+", " ", text)
            for j, ch in enumerate(_chunk(text)):
                chunks.append({"source": pdf.name, "chunk_id": j, "text": ch})
            print(f"  ingested {pdf.name}: {len(reader.pages)} pages")
        except Exception as e:
            print(f"  WARNING: failed to read {pdf.name}: {e}")

    if not chunks:
        raise RuntimeError("Extraction produced no usable text. Are these scanned "
                           "PDFs? Run OCR first (e.g. ocrmypdf) and retry.")

    CACHE_FILE.parent.mkdir(exist_ok=True)
    CACHE_FILE.write_text(json.dumps(
        {"files": [p.name for p in pdfs], "chunks": chunks}))
    return chunks


class BM25:
    """Minimal BM25 (Okapi) retriever. Pure Python, offline."""

    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [_tokens(c["text"]) for c in chunks]
        self.doc_len = [len(d) for d in self.docs]
        self.avg_len = sum(self.doc_len) / max(1, len(self.doc_len))
        self.tf = [Counter(d) for d in self.docs]
        df = Counter()
        for d in self.docs:
            df.update(set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5))
                    for t, f in df.items()}

    def search(self, query, k=6):
        q = _tokens(query)
        scores = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            for t in q:
                if t not in tf:
                    continue
                idf = self.idf.get(t, 0.0)
                num = tf[t] * (self.k1 + 1)
                den = tf[t] + self.k1 * (1 - self.b +
                                         self.b * self.doc_len[i] / self.avg_len)
                s += idf * num / den
            scores.append((s, i))
        scores.sort(reverse=True)
        return [self.chunks[i] for s, i in scores[:k] if s > 0]


def sources_list():
    return sorted(p.name for p in CORPUS_DIR.glob("*.pdf"))
