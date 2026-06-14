#!/usr/bin/env python3
"""
main.py — Interactive orchestrator. Just run:

    python main.py

It will ASK you for the topic, validate it, check your corpus, and — if the
corpus is empty — generate topic-specific Google Scholar search strings with
your local model, then wait while you download papers and re-check when you
press Enter. Nothing advances past a checkpoint without your approval.

Command-line flags still work and skip the corresponding prompts:
    python main.py --topic "..." --model qwen3:14b [--auto] [--skip-style]
"""

import argparse
import json
import sys
import time as _time
from pathlib import Path

import corpus
import similarity
import build
from agents import (ScoutAgent, RQAgent, GapAgent, RelatedWorkAgent,
                    WriterAgent, EditorAgent, StyleAgent)
from llm import ask, OllamaError

ROOT = Path(__file__).parent
OUT = ROOT / "output"

PLACEHOLDERS = {
    "your precise research topic", "your topic", "your actual topic",
    "topic", "test", "your precise research topic here",
    "your actual topic written out in full",
}


# ----------------------------------------------------------------------
# Interactive startup
# ----------------------------------------------------------------------
def ask_topic(cli_topic):
    """Prompt for the topic; reject placeholders and too-vague strings.
    A valid topic supplied via --topic is accepted without confirmation."""
    from_cli = bool(cli_topic and cli_topic.strip())
    topic = (cli_topic or "").strip()
    while True:
        if not topic:
            print("\n" + "=" * 70)
            print("STEP 1 — YOUR RESEARCH TOPIC")
            print("=" * 70)
            print("Write it as a full phrase, not one word.")
            print('  Bad : "AI"   "machine learning"   "education"')
            print('  Good: "federated learning for early sepsis prediction')
            print('         in resource-constrained ICUs"')
            topic = input("\nEnter your research topic > ").strip()

        low = topic.lower().strip('"\' ')
        if low in PLACEHOLDERS:
            print("\nThat is the placeholder text, not a topic. Type the "
                  "actual subject of YOUR research.")
            topic = ""
            from_cli = False
            continue
        if len(topic.split()) < 3:
            print(f'\n"{topic}" is too vague to drive literature retrieval '
                  "or a research question. Add the specific context, method, "
                  "or population (aim for 5-15 words).")
            topic = ""
            from_cli = False
            continue

        if from_cli:
            print(f'\nTopic (from command line): "{topic}"')
            return topic
        print(f'\nTopic locked: "{topic}"')
        ok = input("Correct? [y to continue / anything else to retype] > ")
        if ok.strip().lower() == "y":
            return topic
        topic = ""


def ask_context():
    """Five optional questions. Enter skips any of them. Answering them is
    the cheapest quality upgrade in the whole pipeline."""
    print("\n" + "=" * 70)
    print("STEP 1b — OPTIONAL CONTEXT (press Enter to skip any question)")
    print("=" * 70)
    print("Skipping all of these still works; answering sharpens the output.")
    qs = [
        ("angle", "Your specific angle/slice within the topic"),
        ("journal", "Target journal (name or 'Q1 numerical analysis' etc.)"),
        ("have", "What you already have (scheme/proofs/numerics/nothing)"),
        ("method", "Method commitment, if any"),
        ("paper_type", "Paper type (new method / comparison / survey / "
                       "application)"),
    ]
    ctx = {}
    for key, prompt in qs:
        a = input(f"  {prompt} > ").strip()
        if a:
            ctx[key] = a
    if not ctx:
        print("  No context given — agents will choose the most conventional "
              "angle themselves.")
    return ctx


def context_str(ctx):
    if not ctx:
        return ""
    lines = "\n".join(f"  - {k}: {v}" for k, v in ctx.items())
    return ("\n\nAUTHOR CONTEXT (binding constraints — the research question, "
            "gap, and draft MUST align with these):\n" + lines)


def ask_model(cli_model):
    if cli_model:
        return cli_model
    print("\n" + "=" * 70)
    print("STEP 2 — LOCAL MODEL")
    print("=" * 70)
    print("Must be a model shown by `ollama list`.")
    print("Recommended on CPU/laptop: qwen3:8b (faster).")
    print("Better writing if you have a GPU or 32GB+ RAM: qwen3:14b.")
    m = input("Model [press Enter for qwen3:8b] > ").strip()
    return m or "qwen3:8b"


def suggest_search_strings(topic, model):
    """Use the local model to propose literature search queries."""
    try:
        out = ask(
            "You help a researcher find literature. Given a topic, produce "
            "6 Google Scholar search strings: 2 broad, 2 narrow/specific, "
            "1 targeting review/survey papers, 1 targeting methods papers. "
            "One per line, no numbering, no commentary.",
            f"Topic: {topic}", model=model, temperature=0.5)
        return [l.strip() for l in out.splitlines() if l.strip()][:6]
    except Exception:
        return [topic, f"{topic} review", f"{topic} survey",
                f"{topic} systematic review", f"{topic} methods"]


def ensure_corpus(topic, model, auto_fetch=True):
    """
    Ensure corpus/ has PDFs. If empty and auto_fetch is on, automatically
    pull open-access papers from arXiv + OpenAlex (free, no login) so the
    user only had to give the topic. Falls back to the manual guidance loop
    if auto-fetch finds nothing or the user wants to curate.

    Honest limit: auto-fetch only reaches the OPEN-ACCESS slice of the
    literature. It cannot search 'the entire internet' or paywalled
    databases (Scopus/WoS/ScienceDirect) without a login no tool can fake.
    """
    did_auto = False
    first = True
    while True:
        pdfs = corpus.sources_list()
        if pdfs:
            print(f"\nCorpus found: {len(pdfs)} PDF(s)")
            for i, p in enumerate(pdfs, 1):
                print(f"   {i:2d}. {p}")
            print("\nReview the list: auto-fetched papers can be keyword "
                  "collisions\n(off-topic papers that merely share words with "
                  "your topic).")
            sel = input("Numbers to DELETE (e.g. 3 5 7), or Enter to keep all"
                        " > ").strip()
            if sel:
                for tok in sel.replace(",", " ").split():
                    try:
                        idx = int(tok) - 1
                        if 0 <= idx < len(pdfs):
                            (corpus.CORPUS_DIR / pdfs[idx]).unlink()
                            print(f"   deleted: {pdfs[idx]}")
                    except (ValueError, OSError):
                        pass
                pdfs = corpus.sources_list()
                print(f"   {len(pdfs)} papers remain.")
            if len(pdfs) < 8:
                print(f"\nWARNING: only {len(pdfs)} papers. A credible related-"
                      "work section and gap statement need 8-20. You can "
                      "continue, but the output will be thinner.")
                if input("Continue anyway? [y/N] > ").strip().lower() != "y":
                    first = False
                    self_wait()
                    continue
            return

        # Auto-fetch once, immediately, so "topic only" works.
        if auto_fetch and not did_auto:
            did_auto = True
            print("\n" + "=" * 70)
            print("STEP 3 — AUTO-FETCHING OPEN-ACCESS PAPERS")
            print("=" * 70)
            print("Searching arXiv + OpenAlex (free, no login) for your topic.")
            print("NOTE: this reaches only the OPEN-ACCESS slice of the")
            print("literature — not paywalled Scopus/WoS papers. Review what")
            print("it grabs and add key paywalled papers manually if needed.")
            try:
                import fetch_corpus
                fetch_corpus.fetch(topic, target=12)
            except Exception as e:
                print(f"  Auto-fetch failed ({e}). Falling back to manual mode.")
            continue  # re-check corpus now that fetch ran

        print("\n" + "=" * 70)
        print("STEP 3b — CORPUS STILL EMPTY")
        print("=" * 70)
        print(f"Folder: {corpus.CORPUS_DIR}")
        print("Auto-fetch found no usable open-access PDFs (common for very")
        print("new, niche, or heavily paywalled topics). Add papers manually:")
        print("\n  No-login sources:")
        print("   - scholar.google.com  (use [PDF] links / 'All versions')")
        print("   - doaj.org, core.ac.uk, semanticscholar.org, arxiv.org")
        print("   - Check journal quartile at scimagojr.com")
        print("\n  Save 8-20 PDFs into the folder above, named like:")
        print("   q1_kumar2024_shortname.pdf   q3_rao2024_shortname.pdf")

        if first:
            print("\nSearch strings for your topic (from the local model):")
            for s in suggest_search_strings(topic, model):
                print(f'   -> {s}')
            first = False

        print("\nOPTION: type  f  to retry the online auto-fetch.")
        cmd = input("\n[f]etch online / press Enter after adding PDFs manually"
                    " / [q]uit > ").strip().lower()
        if cmd == "q":
            sys.exit("Stopped at your command.")
        if cmd == "f":
            import fetch_corpus
            n = input("How many papers to fetch? [Enter for 12] > ").strip()
            try:
                target = max(4, min(20, int(n)))
            except ValueError:
                target = 12
            print(f"\nFetching up to {target} open-access papers for: {topic}")
            fetch_corpus.fetch(topic, target=target)

def self_wait():
    cmd = input("\nAdd PDFs to the corpus folder, then press Enter to "
                "re-check (or type q to quit) > ").strip().lower()
    if cmd == "q":
        sys.exit("Stopped at your command. Your topic is not saved; "
                 "rerun when the corpus is ready.")


# ----------------------------------------------------------------------
# Checkpoints
# ----------------------------------------------------------------------
def checkpoint(label, payload_text, auto):
    print("\n" + "=" * 70)
    print(f"CHECKPOINT — {label}")
    print("=" * 70)
    print(payload_text)
    if auto:
        print("[--auto] continuing without approval.")
        return None
    while True:
        cmd = input("\n[a]pprove / [r]evise (type instructions) / [q]uit > ").strip()
        if cmd.lower() == "a":
            return None
        if cmd.lower() == "q":
            sys.exit("Stopped at your command.")
        if cmd:
            return cmd


def revise_json(agent_output, instructions, model, required_keys=None):
    """Revise an artifact per instructions. If the model returns malformed or
    incomplete JSON, keep the ORIGINAL artifact (never replace a good one with
    an error blob) and tell the user the revision didn't take."""
    fixed = ask(
        "You revise structured research artifacts per the supervisor's "
        "instructions. Return the SAME JSON schema with all original keys, "
        "updated per the instructions. JSON only, no commentary.",
        f"Current artifact:\n{json.dumps(agent_output, indent=2)}\n\n"
        f"Supervisor instructions:\n{instructions}",
        model=model, temperature=0.4)
    from llm import _strip_fences
    try:
        obj = json.loads(_strip_fences(fixed))
    except json.JSONDecodeError:
        print("  (Revision could not be parsed — keeping the current version. "
              "Try rephrasing your instruction more simply.)")
        return agent_output
    keys = required_keys or list(agent_output.keys())
    if not isinstance(obj, dict) or not all(k in obj for k in keys):
        print("  (Revision dropped required fields — keeping the current "
              "version. Try a simpler instruction.)")
        return agent_output
    return obj


PIPELINE_VERSION = "v7"


# ----------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--skip-style", action="store_true")
    ap.add_argument("--fast", action="store_true",
                    help="Smaller prompts, 3 related-work themes, no style "
                         "pass. Roughly 2-3x faster; slightly thinner output.")
    args = ap.parse_args()

    print(f"research-agents pipeline {PIPELINE_VERSION}"
          f"{'  [FAST MODE]' if args.fast else ''}")
    if args.fast:
        import agents as _agents
        _agents.FAST_MODE = True
        args.skip_style = True

    OUT.mkdir(exist_ok=True)

    # Retention: delete corpus PDFs older than 48h (outputs are never touched).
    import retention
    retention.purge()

    topic = ask_topic(args.topic)
    ctx = {} if args.auto else ask_context()
    model = ask_model(args.model)
    print(f"\nTopic: {topic}\nModel: {model}")
    # Agents receive the topic with binding author context appended; BM25
    # retrieval and file naming keep using the clean topic string.
    agent_topic = topic + context_str(ctx)

    try:
        ensure_corpus(topic, model)

        print("\n[1/8] Ingesting corpus...")
        chunks = corpus.ingest()
        bm25 = corpus.BM25(chunks)
        print(f"  {len(chunks)} chunks from {len(corpus.sources_list())} papers.")

        t0 = _time.time()
        print("[2/8] ScoutAgent: synthesizing literature...")
        scout = ScoutAgent().run(agent_topic, bm25, model)
        print(f"   ({_time.time()-t0:.0f}s)")
        if scout.get("thin_evidence_warning"):
            print(f"  SCOUT WARNING: {scout['thin_evidence_warning']}")
            print("  (Your PDFs may be off-topic for this research topic.)")

        print("[3/8] RQAgent: formulating research questions...")
        rq = RQAgent().run(agent_topic, scout, model)
        while True:
            instr = checkpoint("RESEARCH QUESTION",
                               json.dumps(rq, indent=2), args.auto)
            if instr is None:
                break
            rq = revise_json(rq, instr, model,
                             required_keys=["recommended_rq",
                                            "underexplored_intersection",
                                            "methodological_direction"])

        print("[4/8] GapAgent: drafting gap statement...")
        gap = GapAgent().run(agent_topic, rq, scout, model)
        while True:
            instr = checkpoint("GAP STATEMENT (3 sentences + examiner test)",
                               json.dumps(gap, indent=2), args.auto)
            if instr is None:
                break
            gap = revise_json(gap, instr, model,
                              required_keys=["gap_statement",
                                             "examiner_attack_test"])

        print("[5/8] RelatedWorkAgent: writing thematic related work...")
        related = RelatedWorkAgent().run(agent_topic, rq, bm25, scout, model)

        print("[6/8] WriterAgent: drafting manuscript sections...")
        writer = WriterAgent()
        sections = {}
        for sec in ["Introduction", "Methodology", "Results",
                    "Discussion", "Conclusion"]:
            print(f"   - {sec}")
            sections[sec] = writer.run(sec, agent_topic, rq, gap,
                                       related, bm25, model)

        fig_names = build.make_figures()
        fig_md = "\n\n".join(
            f"![Caption for {n} — REPLACE with a self-contained caption."
            f"](figures/{n}.png){{#fig:{n} width=80%}}" for n in fig_names)

        manuscript = "\n\n".join([
            f"# {topic}",
            "## Introduction", sections["Introduction"],
            "## Related Work", related,
            "## Methodology", sections["Methodology"],
            "## Results", sections["Results"], build.TABLES_MD, fig_md,
            "## Discussion", sections["Discussion"],
            "## Conclusion", sections["Conclusion"],
            "## References",
            "*Map [@filename] placeholders to your reference manager "
            "(Zotero exports BibTeX offline) and rebuild with "
            "`pandoc --citeproc --bibliography refs.bib`.*",
        ])

        print("[7/8] EditorAgent: structural edit pass...")
        manuscript, changelog = EditorAgent().run(manuscript, rq, model)
        (OUT / "editor_changelog.txt").write_text(changelog, encoding="utf-8")

        if not args.skip_style:
            print("        StyleAgent: readability pass...")
            manuscript = StyleAgent().run(manuscript, model)

        print("[8/8] Similarity scan vs your corpus...")
        idx = similarity.build_index(chunks)
        flagged, ratio = similarity.scan(manuscript, idx)
        (OUT / "similarity_report.txt").write_text(
            similarity.report(flagged, ratio), encoding="utf-8")
        print(f"   corpus 8-gram overlap: {ratio:.1%} "
              f"({len(flagged)} flagged spans)")

        md_path = OUT / "manuscript.md"
        md_path.write_text(manuscript, encoding="utf-8")
        docx, tex = build.pandoc_build(md_path, topic)

        (OUT / "rq_and_gap.json").write_text(json.dumps(
            {"research_question_pack": rq, "gap_pack": gap,
             "scout_synthesis": scout}, indent=2), encoding="utf-8")

        print("\nDONE. Outputs in ./output/:")
        print(f"  {docx.name}  (Word)")
        print(f"  {tex.name}   (LaTeX)")
        print("  manuscript.md, rq_and_gap.json, editor_changelog.txt, "
              "similarity_report.txt")
        print("\nNON-NEGOTIABLE before submission:")
        print("  1. Replace every [AUTHOR: ...] placeholder and demo "
              "figure/table data.")
        print("  2. Run institutional iThenticate/Turnitin — this tool cannot.")
        print("  3. Verify every citation against the actual paper.")
        print("  4. Disclose AI assistance per your target journal's policy.")

        print("\nRETENTION: the source PDFs in corpus/ will be auto-deleted on")
        print("a future run once they are older than 48h. Your outputs in")
        print("output/ (Word, LaTeX, figures, reports) are kept permanently.")

    except OllamaError as e:
        sys.exit(f"\nLLM ERROR: {e}")
    except ValueError as e:
        sys.exit(f"\nAGENT ERROR: {e}\n\n"
                 "Your corpus PDFs are still saved. Rerun with a general "
                 "instruct model (e.g. qwen3:14b), not a coder model, and "
                 "ensure at least 8 on-topic papers are in corpus/.")


if __name__ == "__main__":
    main()
