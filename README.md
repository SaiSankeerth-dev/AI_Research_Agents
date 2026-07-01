# Local Research-Manuscript Agent Pipeline

![License](https://img.shields.io/github/license/SaiSankeerth-dev/AI_Research_Agents) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![Offline](https://img.shields.io/badge/runs-100%25%20offline-brightgreen)

A multi-agent system that runs **entirely on your machine**: no API keys, no
cloud, no subscription. Agents formulate a research question from your corpus,
draft an examiner-robust gap statement, write related work, draft and
structurally edit a manuscript, scan it for verbatim overlap with your corpus,
and build **.docx + LaTeX** via Pandoc with journal-style figure templates.

You stay in command: the pipeline halts at checkpoints (research question, gap
statement) and only proceeds on your approval or your revision instructions.

---

## What this honestly does NOT do

Read this before you rely on it.

1. **It cannot fetch Q1/Q2 journals.** Nothing offline can. You download
   8–20 relevant papers yourself (Scopus / Web of Science / publisher sites /
   open-access repositories) and drop the PDFs into `corpus/`.
2. **It cannot certify "<10% plagiarism."** Similarity percentages come from
   Turnitin/iThenticate databases. The built-in scan flags verbatim 8-word
   overlaps **against your own corpus only** — useful for catching accidental
   copying, not a substitute for the institutional check.
3. **It will not fabricate results.** Results sections and figures are
   scaffolds with `[AUTHOR: ...]` placeholders and demo data clearly marked
   `[REPLACE]`. Submitting invented data to a journal is fraud.
4. **It does not evade AI detectors.** Major publishers (Elsevier, Springer
   Nature, IEEE, Wiley) require disclosure of AI assistance. The StyleAgent
   improves readability; disclosure is still your obligation.
5. **Local models are weaker than frontier models.** Expect a strong
   structured draft that needs your expertise, not a submit-ready paper.

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com/download) (free, local)
- [Pandoc](https://pandoc.org/installing.html) (free, local)
- RAM: 16 GB → use `qwen2.5:7b` or `llama3.1:8b`;
  24–32 GB → `qwen2.5:14b` (recommended); 48 GB+ → `qwen2.5:32b`
- Optional: a TeX distribution (TeX Live / MiKTeX) if you want PDF from the
  generated `.tex`; Zotero (free) for offline BibTeX export.

## Setup

```bash
ollama pull qwen2.5:14b        # one-time model download, then fully offline
pip install pypdf matplotlib   # the only Python dependencies
```

Put your downloaded papers in `corpus/` as PDFs (text-based; OCR scanned ones
with `ocrmypdf` first). Name files informatively, e.g.
`smith2024_federated_health.pdf` — filenames become citation placeholders.

## Run

```bash
python main.py --topic "your precise topic here"
```

Flags: `--model <ollama tag>`, `--auto` (skip checkpoints — not recommended),
`--skip-style`.

## Pipeline

| Stage | Agent | Output |
|------|-------|--------|
| 1 | Corpus ingest + BM25 index | `output/corpus_cache.json` |
| 2 | ScoutAgent | themes, methods, author-admitted limitations |
| 3 | RQAgent ⏸ checkpoint | 3 candidate RQs, underexplored intersection, methodological direction, feasibility risks |
| 4 | GapAgent ⏸ checkpoint | 3-sentence gap statement + examiner attack test |
| 5 | RelatedWorkAgent | thematic related work with `[@file]` citations |
| 6 | WriterAgent | Intro / Methodology / Results-scaffold / Discussion / Conclusion |
| 7 | EditorAgent + StyleAgent | structural fixes (gap clarity, transitions, RQ↔conclusion alignment, de-duplication) + changelog; readability pass |
| 8 | Similarity scan + Pandoc | `similarity_report.txt`, `manuscript.docx`, `manuscript.tex`, figures (PDF+PNG, 600 dpi, serif, single-column sizing) |

## Citations

Drafts cite as `[@filename]`. Export your library from Zotero as `refs.bib`
(works offline), map placeholders to BibTeX keys, then:

```bash
pandoc output/manuscript.md --citeproc --bibliography refs.bib \
  --csl your-journal.csl -o output/manuscript.docx
```

## Pre-submission checklist (the system prints this too)

1. Replace every `[AUTHOR: ...]` placeholder and all demo figure/table data.
2. Run institutional iThenticate/Turnitin.
3. Verify each citation against the actual paper — local models can
   misattribute claims.
4. Disclose AI assistance per the target journal's policy.
