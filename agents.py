"""
agents.py — The agent team. Each agent is a focused prompt + a local LLM call.
Sequential pipeline with deliberate roles, not a swarm: for single-machine
inference, an orchestrated pipeline beats "chatty" multi-agent frameworks
(CrewAI/AutoGen) on speed, reproducibility, and RAM.

Agents:
  ScoutAgent      — synthesizes themes/methods/limitations from your corpus
  RQAgent         — research questions + underexplored intersection + methodology
  GapAgent        — examiner-robust 3-sentence gap statement
  RelatedWorkAgent— thematic related-work section grounded in corpus chunks
  WriterAgent     — drafts each manuscript section against retrieved evidence
  EditorAgent     — structural edit: gap clarity, transitions, RQ-conclusion
                    alignment, repetition removal
  StyleAgent      — readability/flow pass (NOT an AI-detector evader; journals
                    require AI-use disclosure — read your target journal policy)
"""

import json
from llm import ask, ask_json, ask_json_validated


FAST_MODE = False  # set by main.py --fast


def _ctx(chunks, limit=6, max_chars=1100):
    if FAST_MODE:
        limit, max_chars = min(limit, 4), 800
    blocks = []
    for c in chunks[:limit]:
        blocks.append(f"[{c['source']} #{c['chunk_id']}]\n"
                      f"{c['text'][:max_chars]}")
    return "\n\n---\n\n".join(blocks)


# ----------------------------------------------------------------------
class ScoutAgent:
    SYSTEM = (
        "You are a literature analyst for a high-impact journal manuscript. "
        "You only state what the provided excerpts support. If evidence is "
        "thin, say so explicitly rather than inventing findings."
    )

    def run(self, topic, bm25, model):
        chunks = bm25.search(topic, k=8)
        user = (
            f"Topic: {topic}\n\nExcerpts from Q1/Q2 papers in the user's corpus:\n"
            f"{_ctx(chunks, 6)}\n\n"
            "Produce JSON with keys:\n"
            '  "themes": [5-8 recurring research themes],\n'
            '  "methods": [methodologies used across these papers],\n'
            '  "limitations": [limitations/future-work the authors themselves admit],\n'
            '  "datasets_or_contexts": [datasets, populations, or settings studied],\n'
            '  "thin_evidence_warning": string or null  (set if excerpts are too '
            "sparse/off-topic to support solid analysis)"
        )
        return ask_json(self.SYSTEM, user, model=model, temperature=0.3)


# ----------------------------------------------------------------------
class RQAgent:
    SYSTEM = (
        "You are a senior methodologist who formulates research questions for "
        "Q1 journals. A good RQ is precise (named constructs, named context), "
        "answerable with a stated method, and sits at a genuinely underexplored "
        "intersection — not a vague 'more research is needed' restatement."
    )

    def run(self, topic, scout_report, model):
        user = (
            f"Topic: {topic}\n\nLiterature synthesis:\n"
            f"{json.dumps(scout_report, indent=2)}\n\n"
            "Produce JSON with keys:\n"
            '  "candidate_rqs": [3 precise research questions, each with a one-line '
            'rationale tied to a limitation above],\n'
            '  "recommended_rq": the strongest one (full text),\n'
            '  "underexplored_intersection": one sentence naming the intersection '
            'of two-three areas that the corpus shows is underexplored,\n'
            '  "methodological_direction": {"design": str, "data": str, '
            '"analysis": str, "why_appropriate": str},\n'
            '  "feasibility_risks": [2-3 honest risks]'
        )
        return ask_json_validated(
            self.SYSTEM, user,
            required_keys=["candidate_rqs", "recommended_rq",
                           "underexplored_intersection",
                           "methodological_direction", "feasibility_risks"],
            model=model, temperature=0.5)


# ----------------------------------------------------------------------
class GapAgent:
    SYSTEM = (
        "You write gap statements that survive peer review and viva examiners. "
        "Structure: Sentence 1 = what is established (with hedged, accurate "
        "scope). Sentence 2 = what remains unknown/unresolved, stated "
        "specifically. Sentence 3 = why closing this gap matters and what this "
        "study contributes. No filler ('In recent years...'), no overclaiming "
        "('no study has ever...') unless the corpus genuinely supports it."
    )

    def run(self, topic, rq_pack, scout_report, model):
        rq_text = rq_pack.get("recommended_rq") or \
            (rq_pack.get("candidate_rqs") or ["(no RQ produced)"])[0]
        intersection = rq_pack.get("underexplored_intersection", "(unspecified)")
        user = (
            f"Topic: {topic}\n"
            f"Recommended RQ: {rq_text}\n"
            f"Underexplored intersection: {intersection}\n"
            f"Author-admitted limitations in corpus: "
            f"{json.dumps(scout_report.get('limitations', []))}\n\n"
            "Produce JSON:\n"
            '  "gap_statement": exactly three sentences,\n'
            '  "examiner_attack_test": [3 likely examiner objections and one-line '
            'defenses, so the user can pre-check robustness]'
        )
        return ask_json_validated(
            self.SYSTEM, user,
            required_keys=["gap_statement", "examiner_attack_test"],
            model=model, temperature=0.4)


# ----------------------------------------------------------------------
class RelatedWorkAgent:
    SYSTEM = (
        "You write the Related Work section of a journal article. Organize "
        "thematically (never paper-by-paper lists). Every claim must be "
        "attributable to a cited source from the provided corpus, cited as "
        "[@filename] placeholders the user will map to BibTeX keys. End each "
        "theme by noting what it does NOT resolve, building toward the gap. "
        "Never fabricate citations: only cite files that appear in the excerpts."
    )

    def run(self, topic, rq_pack, bm25, scout_report, model):
        sections = []
        n_themes = 3 if FAST_MODE else 4
        for theme in scout_report.get("themes", [])[:n_themes]:
            chunks = bm25.search(f"{topic} {theme}", k=4)
            user = (
                f"Theme: {theme}\nResearch question: {rq_pack['recommended_rq']}\n\n"
                f"Evidence excerpts:\n{_ctx(chunks, 4)}\n\n"
                "Write 150-220 words on this theme. Cite as [@<pdf filename "
                "without .pdf>]. Close with one sentence on what remains "
                "unresolved relative to the RQ."
            )
            sections.append("### " + theme + "\n\n" +
                            ask(self.SYSTEM, user, model=model, temperature=0.4))
        return "\n\n".join(sections)


# ----------------------------------------------------------------------
class WriterAgent:
    SYSTEM = (
        "You draft sections of a Q1-journal manuscript. Academic register, "
        "active voice where natural, varied sentence structure, no bullet "
        "spam, no marketing language. Ground every empirical claim in the "
        "provided excerpts with [@filename] citations; where the manuscript "
        "would need the user's own results, insert an explicit placeholder "
        "like **[AUTHOR: insert results for X]** instead of inventing data. "
        "Fabricated results end careers — never simulate findings."
    )

    SECTION_BRIEFS = {
        "Introduction": (
            "Open with the concrete problem (no 'In today's world'). Establish "
            "context in 2 paragraphs, integrate the gap statement verbatim where "
            "provided, state the RQ explicitly, preview contributions as prose, "
            "end with a roadmap sentence. 450-600 words."
        ),
        "Methodology": (
            "Justify the design from the methodological_direction JSON. Cover "
            "design, data/sampling, instruments/measures, analysis plan, "
            "validity/reliability or rigor strategy, ethics. Use AUTHOR "
            "placeholders for specifics only the user knows. 500-700 words."
        ),
        "Results": (
            "Provide a results SCAFFOLD: subsection structure, the table/figure "
            "callouts (Table 1, Figure 1...), and AUTHOR placeholders for every "
            "number. Do not invent any value. 250-400 words of scaffold."
        ),
        "Discussion": (
            "Interpret expected findings against each related-work theme, state "
            "theoretical and practical implications, honest limitations, future "
            "work. Tie every paragraph back to the RQ. 450-600 words."
        ),
        "Conclusion": (
            "Answer the research question(s) directly in the first two "
            "sentences (use AUTHOR placeholders where results are needed), "
            "summarize contributions, close without clichés. 150-250 words."
        ),
    }

    def run(self, section, topic, rq_pack, gap_pack, related_work, bm25, model):
        chunks = bm25.search(f"{topic} {rq_pack.get('recommended_rq', topic)}", k=4)
        user = (
            f"Section to write: {section}\n"
            f"Brief: {self.SECTION_BRIEFS[section]}\n\n"
            f"Topic: {topic}\n"
            f"RQ: {rq_pack['recommended_rq']}\n"
            f"Gap statement (use verbatim in Introduction): "
            f"{gap_pack['gap_statement']}\n"
            f"Methodological direction: "
            f"{json.dumps(rq_pack['methodological_direction'])}\n\n"
            f"Related-work themes already written (do not repeat content):\n"
            f"{related_work[:1800]}\n\n"
            f"Evidence excerpts:\n{_ctx(chunks, 4)}\n\n"
            f"Write the {section} section now. Markdown, start directly with "
            "prose (heading is added by the orchestrator)."
        )
        return ask(self.SYSTEM, user, model=model, temperature=0.5)


# ----------------------------------------------------------------------
class EditorAgent:
    SYSTEM = (
        "You are a structural editor for high-impact journals. You check and "
        "FIX, returning the corrected full manuscript, then a change log. "
        "Checklist: (1) Introduction states problem AND gap explicitly; "
        "(2) every section opens with a transition linking to the previous "
        "one; (3) Conclusion answers the stated RQ(s) directly; (4) repeated "
        "information removed (keep the best instance); (5) no orphan claims "
        "without citation or AUTHOR placeholder; (6) consistent terminology."
    )

    def run(self, manuscript_md, rq_pack, model):
        user = (
            f"Research question(s): {rq_pack['recommended_rq']}\n\n"
            f"MANUSCRIPT:\n{manuscript_md}\n\n"
            "Return the full corrected manuscript in markdown, then a line "
            "'=====CHANGELOG=====' followed by a concise change log."
        )
        out = ask(self.SYSTEM, user, model=model, temperature=0.3,
                  num_ctx=12288 if not FAST_MODE else 8192)
        if "=====CHANGELOG=====" in out:
            ms, log = out.split("=====CHANGELOG=====", 1)
            return ms.strip(), log.strip()
        return out.strip(), "(editor returned no changelog)"


# ----------------------------------------------------------------------
class StyleAgent:
    SYSTEM = (
        "You improve readability and flow of academic prose: vary sentence "
        "length, remove nominalization chains, cut hedging stacks, prefer "
        "concrete verbs. PRESERVE all citations, placeholders, headings, and "
        "technical claims exactly. You do not exist to disguise authorship; "
        "the author must still disclose AI assistance per journal policy."
    )

    def run(self, manuscript_md, model):
        # Process per-section to stay inside local-model context limits.
        parts = manuscript_md.split("\n## ")
        polished = [parts[0]]
        for p in parts[1:]:
            out = ask(self.SYSTEM,
                      "Polish this section. Return only the revised text, "
                      "keep the heading line intact:\n\n## " + p,
                      model=model, temperature=0.4)
            polished.append(out.lstrip("# ").replace("## ", "", 1)
                            if out.startswith("## ") else out)
        # Reassemble defensively
        body = polished[0]
        for p in polished[1:]:
            p = p.strip()
            if not p.startswith("##"):
                p = "## " + p
            body += "\n" + p
        return body
