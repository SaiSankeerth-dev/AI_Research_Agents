"""
similarity.py — Local overlap check between the draft and YOUR corpus.

WHAT THIS IS:   an 8-gram fingerprint scan that flags verbatim or
                near-verbatim reuse from the PDFs in corpus/, so you can
                rewrite before submission.
WHAT THIS ISN'T: a Turnitin/iThenticate score. Those compare against
                millions of paywalled documents no offline tool can see.
                The "<10% similarity" requirement can only be verified by
                your institution's checker at submission time. Anyone
                claiming an offline tool guarantees a percentage is wrong.
"""

import re
from collections import defaultdict

_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z\-']*")
N = 8  # n-gram size; 8 words verbatim is a defensible "copy" signal


def _ngrams(text, n=N):
    words = [w.lower() for w in _WORD_RE.findall(text)]
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}, words


def build_index(chunks):
    index = defaultdict(set)
    for c in chunks:
        grams, _ = _ngrams(c["text"])
        for g in grams:
            index[g].add(c["source"])
    return index


def scan(manuscript_md, index):
    """Returns (flagged_passages, overlap_ratio_vs_corpus)."""
    grams, words = _ngrams(manuscript_md)
    if not grams:
        return [], 0.0
    hits = {g: index[g] for g in grams if g in index}
    ratio = len(hits) / len(grams)

    # Reconstruct flagged spans for the report
    flagged = []
    text_words = [w.lower() for w in _WORD_RE.findall(manuscript_md)]
    i = 0
    while i <= len(text_words) - N:
        g = " ".join(text_words[i:i + N])
        if g in hits:
            j = i
            while j <= len(text_words) - N and \
                    " ".join(text_words[j:j + N]) in hits:
                j += 1
            span = " ".join(text_words[i:j + N - 1])
            srcs = set()
            for k in range(i, j):
                srcs |= hits.get(" ".join(text_words[k:k + N]), set())
            flagged.append({"text": span[:300], "sources": sorted(srcs)})
            i = j + N
        else:
            i += 1
    return flagged, ratio


def report(flagged, ratio):
    lines = [
        "LOCAL SIMILARITY SCAN (vs. your corpus only — NOT a Turnitin score)",
        f"8-gram overlap with corpus: {ratio:.1%}",
        f"Flagged verbatim spans: {len(flagged)}",
        "",
    ]
    for f in flagged[:30]:
        lines.append(f"- from {', '.join(f['sources'])}:")
        lines.append(f'    "{f["text"]}..."')
    if len(flagged) > 30:
        lines.append(f"... and {len(flagged) - 30} more.")
    lines += [
        "",
        "Before submission you MUST still run iThenticate/Turnitin via your",
        "institution. This scan only covers the PDFs you supplied.",
    ]
    return "\n".join(lines)
