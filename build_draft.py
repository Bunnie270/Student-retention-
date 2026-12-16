"""Assemble THESIS_DRAFT.md from the chapter files:  python build_draft.py

Edit ABSTRACT.md, INTRODUCTION.md, METHODOLOGY.md, RESULTS.md and DISCUSSION.md, never THESIS_DRAFT.md.
"""
from pathlib import Path

ROOT = Path(__file__).parent
read = lambda name: (ROOT / name).read_text(encoding="utf-8")

abstract, sources = read("ABSTRACT.md").split("\n---\n", 1)
method, references = read("METHODOLOGY.md").split("\n---\n", 1)
chapter_2 = ("# Chapter 2. Literature review\n\nNot drafted yet. Planned sections: dropout prediction in higher education; "
             "time-to-event and landmark framing; interpretable models; fairness in educational prediction; "
             "counterfactual recourse; decision support and capacity.")
parts = [
    "# STRIDE: A Fairness-Aware, Explainable Decision-Support System for Student Retention\n\n"
    "Draft assembled by `build_draft.py` from the chapter files; edit those and rebuild.\n"
    "Figures are linked from `results/figures/` and `results/screenshots/`.",
    abstract.replace("# Abstract", "## Abstract", 1).strip(),
    read("INTRODUCTION.md").strip(), chapter_2, method.strip(), read("RESULTS.md").strip(), read("DISCUSSION.md").strip(),
    references.strip().replace("## References cited in this chapter", "## References"),
    sources.strip().replace("## Where each figure comes from", "## Appendix A. Source of each figure in the abstract").replace("## Wording notes", "### Notes on wording"),
]
text = "\n\n---\n\n".join(parts) + "\n"
(ROOT / "THESIS_DRAFT.md").write_text(text, encoding="utf-8", newline="\n")
print(f"THESIS_DRAFT.md: {len(text.split())} words")
