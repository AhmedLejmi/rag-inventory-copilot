"""Steps 1 & 2 of the RAG pipeline - Loading and Parsing/Preprocessing.

Public functions (referenced in the Fiche-réponse):
    * :func:`load_documents`        - Step 1: read every PDF of ``data/corpus``
      with PyMuPDF and keep page-level raw text.
    * :func:`parse_and_clean_text`  - Step 2: clean the raw page texts
      (normalisation, de-hyphenation, whitespace collapsing and removal of
      repeated page headers/footers detected across pages).

Run ``python -m src.ingest`` to print the loaded documents and a
before/after cleaning sample (useful for the Fiche-réponse captures).
"""

from __future__ import annotations

import argparse
import logging
import math
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import pymupdf

from . import config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Cleaning helpers
# ---------------------------------------------------------------------------

# Typographic ligatures that PyMuPDF sometimes returns as single glyphs.
_LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
}

# Invisible / formatting characters that carry no meaning in plain text.
_INVISIBLE = {
    "\u00ad": "",   # soft hyphen
    "\u200b": "",   # zero-width space
    "\u200c": "",
    "\u200d": "",
    "\ufeff": "",   # BOM
    "\u00a0": " ",  # non-breaking space
    "\u2007": " ",
    "\u202f": " ",
    "\u2212": "-",  # mathematical minus sign
}

# Line-break hyphenation: "inven-\ntory" -> "inventory", but a compound such
# as "multi-\nechelon", "Z-\nclass" or "class-\nbased" keeps its hyphen.
# Only unambiguous compound prefixes / second elements are listed: short
# prefixes like "in", "de" or "re" are usually just a word broken by the line
# wrap ("in-\ntricacies" -> "intricacies", "de-\nmand" -> "demand").
_COMPOUND_PREFIXES = {
    "multi", "non", "semi", "cross", "self", "sub", "pre", "post", "inter",
    "intra", "anti", "auto", "micro", "macro", "ultra", "end", "mid", "up",
}

_COMPOUND_SUFFIXES = {
    "based", "related", "specific", "level", "oriented", "driven", "wide",
    "free", "like", "side", "term", "time", "class", "classes", "goods",
    "end", "box", "form", "off", "hand", "agent", "echelon", "structured",
    "associated", "only", "stationary", "comparison", "optimisation",
    "optimization", "handling", "service", "control", "uncertainty",
    "variability", "aware", "focused", "sensitive", "dependent", "proof",
    "ready",
}

_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z0-9]+)-\n\s*([a-z][A-Za-z]*)")
_PAGE_NUMBER_RE = re.compile(
    r"^(?:page\s*)?\d{1,4}(?:\s*(?:/|of)\s*\d{1,4})?$", re.IGNORECASE
)
_WHITESPACE_RE = re.compile(r"[ \t\f\v]+")

# A line holding ONLY a bibliography heading (e.g. "REFERENCES", "7. References").
# Everything from that line to the end of the document is the reference list:
# it is cut so that citation-only chunks never pollute the vector index.
_REFERENCE_HEADING_RE = re.compile(
    r"^(?:\d+\.?\s+)?(?:references|bibliography|works\s+cited|literature\s+cited)$",
    re.IGNORECASE,
)


def _line_signature(line: str) -> str:
    """Digit-insensitive signature of a line (``p. 206`` -> ``p. #``)."""
    return re.sub(r"\d+", "#", " ".join(line.split())).lower()


def _truncate_reference_sections(raw_pages: list[str]) -> tuple[list[str], int]:
    """Cut each document at its bibliography heading.

    Returns ``(pages, removed_chars)``. Pages keep their position (pages after
    the heading become empty strings) so that 1-indexed page citations stay
    exact. ``removed_chars`` counts raw characters that belonged to the
    reference list.
    """
    pages: list[str] = []
    removed_chars = 0
    in_references = False
    for raw_page in raw_pages:
        if in_references:
            pages.append("")
            removed_chars += len(raw_page)
            continue
        lines = raw_page.splitlines()
        heading_index = None
        for index, line in enumerate(lines):
            if _REFERENCE_HEADING_RE.match(line.strip()):
                heading_index = index
                break
        if heading_index is None:
            pages.append(raw_page)
            continue
        kept = "\n".join(lines[:heading_index])
        dropped = "\n".join(lines[heading_index:])
        pages.append(kept)
        removed_chars += len(dropped)
        in_references = True
    return pages, removed_chars


def detect_boilerplate(
    pages: list[str], min_pages: int = 4, min_ratio: float = 0.5, min_length: int = 25
) -> set[str]:
    """Detect running headers/footers repeated across the pages of a document.

    A line signature is considered boilerplate when it appears on at least
    ``min_ratio`` of the pages (and at least twice). Digits are normalised so
    headers that only differ by their page number are still recognised.
    """
    if len(pages) < min_pages:
        return set()
    counts: Counter[str] = Counter()
    for page in pages:
        signatures = {
            _line_signature(line)
            for line in page.splitlines()
            if len(line.strip()) >= min_length
        }
        counts.update(signatures)
    threshold = max(2, math.ceil(len(pages) * min_ratio))
    return {sig for sig, count in counts.items() if count >= threshold}


def clean_text(text: str, boilerplate: set[str] | None = None) -> str:
    """Clean the raw text extracted from one PDF page.

    Processing order:
      1. ligatures and invisible characters are normalised;
      2. control / non-printable characters are stripped (newlines and tabs kept);
      3. words hyphenated across a line break are re-joined;
      4. repeated header/footer lines and standalone page numbers are dropped;
      5. lines are re-flowed into one paragraph and whitespace is collapsed.
    """
    if not text:
        return ""

    # 1. Unicode normalisation (ligatures, compatibility forms, nbsp...)
    text = unicodedata.normalize("NFKC", text)
    for src, dst in _LIGATURES.items():
        text = text.replace(src, dst)
    for src, dst in _INVISIBLE.items():
        text = text.replace(src, dst)

    # 2. Strip null bytes, control characters and other non-printable chars
    text = "".join(
        ch
        for ch in text
        if ch in ("\n", "\t") or unicodedata.category(ch)[0] != "C"
    )
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 3. De-hyphenate words broken at the end of a line. The hyphen is kept
    #    for class labels / acronyms ("Z-class", "RL-based") and for known
    #    compound prefixes or second elements ("class-based").
    def _join_hyphen(match: re.Match[str]) -> str:
        left, right = match.group(1), match.group(2)
        is_label_or_acronym = bool(re.fullmatch(r"[A-Z0-9]{1,4}", left))
        if (
            is_label_or_acronym
            or left.lower() in _COMPOUND_PREFIXES
            or right.lower() in _COMPOUND_SUFFIXES
        ):
            return f"{left}-{right}"
        return f"{left}{right}"

    text = _HYPHEN_BREAK_RE.sub(_join_hyphen, text)

    # 4. Drop boilerplate lines; then drop standalone page numbers, but only
    #    when they sit at the very top or bottom of the page (numbers inside
    #    tables must be kept).
    non_empty: list[str] = []
    for raw_line in text.split("\n"):
        line = _WHITESPACE_RE.sub(" ", raw_line).strip()
        if not line:
            continue
        if boilerplate and _line_signature(line) in boilerplate:
            continue
        non_empty.append(line)

    kept_lines: list[str] = []
    total_lines = len(non_empty)
    for position, line in enumerate(non_empty):
        is_margin = position < 2 or position >= total_lines - 2
        if is_margin and _PAGE_NUMBER_RE.match(line):
            continue
        kept_lines.append(line)

    # 5. Re-flow the page into a single clean paragraph
    cleaned = " ".join(kept_lines)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


# ---------------------------------------------------------------------------
# Step 1 - Loading
# ---------------------------------------------------------------------------


def load_documents(corpus_dir: str | Path = config.CORPUS_DIR) -> list[dict]:
    """Step 1 (Loading): read every PDF of ``corpus_dir`` with PyMuPDF.

    Returns a list of dictionaries, one per document::

        {"source": "file.pdf", "path": "...", "page_count": 17,
         "raw_pages": ["raw text of page 1", ...]}
    """
    corpus_path = Path(corpus_dir)
    pdf_paths = sorted(corpus_path.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found in {corpus_path}")

    documents: list[dict] = []
    for pdf_path in pdf_paths:
        with pymupdf.open(pdf_path) as pdf:
            raw_pages = [(page.get_text("text") or "") for page in pdf]
            page_count = pdf.page_count
        documents.append(
            {
                "source": pdf_path.name,
                "path": str(pdf_path),
                "page_count": page_count,
                "raw_pages": raw_pages,
            }
        )
        logger.info("Loaded %-42s %2d pages", pdf_path.name, page_count)
    return documents


# ---------------------------------------------------------------------------
# Step 2 - Parsing & Preprocessing
# ---------------------------------------------------------------------------


def _clean_pages(raw_pages: list[str]) -> tuple[list[str], dict]:
    """Shared implementation of Step 2; returns ``(cleaned_pages, info)``."""
    truncated_pages, reference_chars = _truncate_reference_sections(raw_pages)
    boilerplate = detect_boilerplate(truncated_pages)
    if boilerplate:
        logger.info("  -> %d repeated header/footer pattern(s) detected", len(boilerplate))
    if reference_chars:
        logger.info("  -> bibliography section removed (%d raw chars)", reference_chars)
    cleaned = [clean_text(page, boilerplate=boilerplate) for page in truncated_pages]
    reference_pages = sum(1 for raw, cut in zip(raw_pages, truncated_pages) if len(raw) > len(cut))
    info = {
        "boilerplate_patterns": len(boilerplate),
        "chars_removed_references": reference_chars,
        "pages_truncated_by_references": reference_pages,
    }
    return cleaned, info


def parse_and_clean_text(raw_pages: list[str]) -> list[str]:
    """Step 2 (Parsing & Preprocessing): clean the raw text of every page.

    Takes the list of raw page texts of ONE document (as produced by
    :func:`load_documents`) and returns the list of cleaned page texts, in the
    same order (index ``i`` still corresponds to PDF page ``i + 1``, so page
    citations remain exact).

    Cleaning steps (see :func:`clean_text`): Unicode normalisation, removal of
    control characters, de-hyphenation, removal of repeated running
    headers/footers, removal of the bibliography section and whitespace
    collapsing. Pages that only held the reference list become empty strings
    and are skipped later by the chunker.
    """
    cleaned, _ = _clean_pages(raw_pages)
    return cleaned


def clean_documents(documents: list[dict]) -> list[dict]:
    """Apply :func:`parse_and_clean_text` to every loaded document.

    Returns a new list where each document dict gains a ``"pages"`` key (the
    cleaned text of each page) and a ``"stats"`` key.
    """
    cleaned_docs: list[dict] = []
    for doc in documents:
        raw_chars = sum(len(p) for p in doc["raw_pages"])
        pages, info = _clean_pages(doc["raw_pages"])
        cleaned_chars = sum(len(p) for p in pages)
        empty_pages = sum(1 for p in pages if len(p) < config.MIN_PAGE_CHARS)
        cleaned = {
            **doc,
            "pages": pages,
            "stats": {
                "raw_chars": raw_chars,
                "cleaned_chars": cleaned_chars,
                "empty_or_tiny_pages": empty_pages,
                **info,
            },
        }
        cleaned_docs.append(cleaned)
    return cleaned_docs


# ---------------------------------------------------------------------------
# CLI helpers
# ---------------------------------------------------------------------------


def _print_loaded_documents(documents: list[dict]) -> None:
    print("\n=== STEP 1 - LOADED DOCUMENTS ===")
    print(f"{'#':<3}{'Document':<44}{'Pages':>6}{'Raw chars':>12}")
    print("-" * 65)
    for i, doc in enumerate(documents, start=1):
        raw_chars = sum(len(p) for p in doc["raw_pages"])
        print(f"{i:<3}{doc['source']:<44}{doc['page_count']:>6}{raw_chars:>12}")
    print("-" * 65)
    print(
        f"TOTAL: {len(documents)} documents | "
        f"{sum(d['page_count'] for d in documents)} pages | "
        f"{sum(sum(len(p) for p in d['raw_pages']) for d in documents)} raw characters"
    )


def _print_cleaning_sample(documents: list[dict], cleaned_docs: list[dict]) -> None:
    print("\n=== STEP 2 - PARSING & CLEANING ===")
    for raw_doc, clean_doc in zip(documents, cleaned_docs):
        stats = clean_doc["stats"]
        print(
            f"- {clean_doc['source']}: raw={stats['raw_chars']} chars -> "
            f"cleaned={stats['cleaned_chars']} chars | "
            f"boilerplate patterns removed={stats['boilerplate_patterns']} | "
            f"bibliography removed={stats['chars_removed_references']} raw chars | "
            f"skipped pages (<{config.MIN_PAGE_CHARS} chars)={stats['empty_or_tiny_pages']}"
        )

    sample_doc = cleaned_docs[0]
    sample_page_idx = 0
    print(f"\nBEFORE (raw, {sample_doc['source']} - page {sample_page_idx + 1}, first 600 chars):")
    print(repr(sample_doc["raw_pages"][sample_page_idx][:600]))
    print(f"\nAFTER (cleaned, {sample_doc['source']} - page {sample_page_idx + 1}, first 600 chars):")
    print(repr(sample_doc["pages"][sample_page_idx][:600]))

    print("\nCLEANED SAMPLE - full page 9 of abc_xyz_qr_warehouse_policy_2026.pdf (first 700 chars):")
    for doc in cleaned_docs:
        if doc["source"].startswith("abc_xyz") and len(doc["pages"]) >= 9:
            print(doc["pages"][8][:700])


def main() -> None:
    parser = argparse.ArgumentParser(description="Steps 1 & 2: load and clean the corpus PDFs.")
    parser.add_argument("--corpus-dir", default=str(config.CORPUS_DIR))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stdout)
    documents = load_documents(args.corpus_dir)
    cleaned_docs = clean_documents(documents)
    _print_loaded_documents(documents)
    _print_cleaning_sample(documents, cleaned_docs)


if __name__ == "__main__":
    main()
