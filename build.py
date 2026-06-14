"""
build.py — Publication-quality figure templates (matplotlib) and the
Pandoc build to .docx and LaTeX (.tex). Fully local; Pandoc and a TeX
distribution (for PDF, optional) run on your machine.

Figures: these are TEMPLATES wired to placeholder data. A Q1 journal will
desk-reject fabricated data — replace `demo_*` arrays with your real
results before submission. Styling follows common journal specs:
vector PDF + 600-dpi PNG, serif fonts, no chartjunk.
"""

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / "output"
FIG = ROOT / "figures"

RC = {
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 600,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.4,
    "lines.linewidth": 1.2,
}


def make_figures():
    """Two journal-style figure templates with placeholder data."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update(RC)
    FIG.mkdir(exist_ok=True)

    # Figure 1: grouped comparison (replace with your real measurements)
    demo_groups = ["Baseline", "Method A", "Method B", "Proposed"]
    demo_means = np.array([0.61, 0.68, 0.71, 0.79])
    demo_err = np.array([0.03, 0.025, 0.03, 0.02])
    fig, ax = plt.subplots(figsize=(3.3, 2.4))  # single-column width
    x = np.arange(len(demo_groups))
    ax.bar(x, demo_means, yerr=demo_err, capsize=3,
           color=["#9aa5b1", "#7b8794", "#616e7c", "#2d3748"],
           edgecolor="black", linewidth=0.5)
    ax.set_xticks(x, demo_groups)
    ax.set_ylabel("Performance metric [REPLACE]")
    ax.set_ylim(0, 1)
    for xi, m in zip(x, demo_means):
        ax.text(xi, m + 0.04, f"{m:.2f}", ha="center", fontsize=8)
    fig.savefig(FIG / "fig1_comparison.pdf")
    fig.savefig(FIG / "fig1_comparison.png")
    plt.close(fig)

    # Figure 2: trend with confidence band (replace with your real data)
    rng = np.random.default_rng(7)
    t = np.linspace(0, 10, 60)
    y = 0.5 + 0.04 * t + rng.normal(0, 0.02, t.size).cumsum() * 0.05
    band = 0.05 + 0.01 * t
    fig, ax = plt.subplots(figsize=(3.3, 2.4))
    ax.plot(t, y, color="#2d3748")
    ax.fill_between(t, y - band, y + band, color="#2d3748", alpha=0.15,
                    label="95% CI [REPLACE]")
    ax.set_xlabel("Independent variable [REPLACE]")
    ax.set_ylabel("Outcome [REPLACE]")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(FIG / "fig2_trend.pdf")
    fig.savefig(FIG / "fig2_trend.png")
    plt.close(fig)

    return ["fig1_comparison", "fig2_trend"]


TABLES_MD = """
Table: Summary of reviewed studies (replace rows with your corpus details). {#tbl:litsummary}

| Study | Context / dataset | Method | Key finding | Stated limitation |
|-------|-------------------|--------|-------------|-------------------|
| [@source1] | [AUTHOR] | [AUTHOR] | [AUTHOR] | [AUTHOR] |
| [@source2] | [AUTHOR] | [AUTHOR] | [AUTHOR] | [AUTHOR] |

Table: Planned analysis matrix (edit to your design). {#tbl:analysis}

| Research question | Data | Analysis | Validity strategy |
|-------------------|------|----------|-------------------|
| RQ1 | [AUTHOR] | [AUTHOR] | [AUTHOR] |
"""


def pandoc_build(md_path, title, author="[AUTHOR NAME]"):
    """markdown -> .docx and .tex via Pandoc. Returns produced paths."""
    if shutil.which("pandoc") is None:
        raise RuntimeError("Pandoc not found. Install from https://pandoc.org "
                           "(no account needed, fully offline).")
    OUT.mkdir(exist_ok=True)
    docx = OUT / "manuscript.docx"
    tex = OUT / "manuscript.tex"
    meta = ["-M", f"title={title}", "-M", f"author={author}",
            "-M", "documentclass=article", "-M", "fontsize=11pt",
            "-M", "geometry=margin=1in", "-M", "numbersections=true"]
    base = ["pandoc", str(md_path), "--standalone",
            "--resource-path", f"{ROOT}:{FIG}"]
    subprocess.run(base + meta + ["-o", str(docx)], check=True)
    subprocess.run(base + meta + ["-o", str(tex)], check=True)
    return docx, tex
