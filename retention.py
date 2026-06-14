"""
retention.py — Delete corpus PDFs older than a retention window (default
48 hours), so source papers don't pile up on disk. It ONLY ever touches
files inside corpus/ with a .pdf extension. It never deletes anything in
output/ — your manuscript.docx, manuscript.tex, figures, and reports are
permanent until you remove them yourself.

How "age" is measured: file modification time (when the PDF landed in the
folder). Runs automatically at the start of every `python main.py`, and can
also be run on its own:  python retention.py
"""

import time
from pathlib import Path

CORPUS_DIR = Path(__file__).parent / "corpus"
CACHE_FILE = Path(__file__).parent / "output" / "corpus_cache.json"
RETENTION_HOURS = 48


def purge(hours=RETENTION_HOURS, verbose=True):
    """Delete corpus PDFs older than `hours`. Returns list of removed names."""
    if not CORPUS_DIR.exists():
        return []
    cutoff = time.time() - hours * 3600
    removed = []
    for pdf in CORPUS_DIR.glob("*.pdf"):
        try:
            if pdf.stat().st_mtime < cutoff:
                pdf.unlink()
                removed.append(pdf.name)
        except OSError as e:
            if verbose:
                print(f"  retention: could not delete {pdf.name}: {e}")
    if removed:
        # The ingest cache references files that no longer exist; drop it so
        # the next run re-ingests cleanly. (Outputs are untouched.)
        try:
            CACHE_FILE.unlink(missing_ok=True)
        except OSError:
            pass
        if verbose:
            print(f"  retention: deleted {len(removed)} corpus PDF(s) older "
                  f"than {hours}h (outputs kept):")
            for n in removed:
                print(f"     - {n}")
    return removed


def time_until_next_purge(hours=RETENTION_HOURS):
    """Hours until the oldest remaining PDF will be purged (for messaging)."""
    pdfs = list(CORPUS_DIR.glob("*.pdf")) if CORPUS_DIR.exists() else []
    if not pdfs:
        return None
    oldest = min(p.stat().st_mtime for p in pdfs)
    remaining = hours - (time.time() - oldest) / 3600
    return max(0.0, remaining)


if __name__ == "__main__":
    n = purge()
    if not n:
        print("Nothing to purge — no corpus PDFs older than "
              f"{RETENTION_HOURS}h.")
