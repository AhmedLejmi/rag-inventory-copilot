"""Step 3 of the RAG pipeline - Chunking & Metadata.

Public functions (referenced in the Fiche-réponse):
    * :func:`chunk_with_metadata` - split the cleaned text of ONE document
      into overlapping chunks with LangChain's ``RecursiveCharacterTextSplitter``
      and attach ``chunk_id``, ``source`` and ``page`` to every chunk.
    * :func:`chunk_corpus`        - apply it to every cleaned document.

Run ``python -m src.chunking`` to print the chunk count and two real chunks.
"""

from __future__ import annotations

import json
import logging
import re
import sys

from langchain_text_splitters import RecursiveCharacterTextSplitter

from . import config, ingest

logger = logging.getLogger(__name__)

# Recursive splitting order: paragraphs, lines, sentence ends, words, characters.
SEPARATORS = ["\n\n", "\n", ". ", "; ", " ", ""]

MIN_CHUNK_CHARS = 20

# Separators kept at the beginning of a split piece (because keep_separator=True)
# are removed so that chunks start on a real word / number.
_LEADING_SEPARATORS_RE = re.compile(r"^[\s.;:,•·\-–—]+")


def chunk_with_metadata(
    cleaned_pages: list[str],
    source: str,
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
    start_index: int = 0,
) -> list[dict]:
    """Step 3 (Chunking & Metadata) for one document.

    Parameters
    ----------
    cleaned_pages:
        Output of :func:`src.ingest.parse_and_clean_text` (one string per PDF
        page, index ``i`` == PDF page ``i + 1``).
    source:
        PDF filename stored in the ``source`` metadata of every chunk.
    chunk_size / chunk_overlap:
        Character-based parameters of ``RecursiveCharacterTextSplitter``.
    start_index:
        Number of chunks already created for previous documents (keeps
        ``chunk_id`` values unique across the whole corpus).

    Returns
    -------
    list of dicts ``{"chunk_id", "source", "page", "text"}``.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=SEPARATORS,
        keep_separator=True,
    )

    chunks: list[dict] = []
    for page_index, page_text in enumerate(cleaned_pages):
        page_number = page_index + 1  # 1-indexed PDF page
        text = (page_text or "").strip()
        if len(text) < config.MIN_PAGE_CHARS:
            # Cover pages / "Questions?" pages carry no usable content.
            continue
        for piece in splitter.split_text(text):
            piece = _LEADING_SEPARATORS_RE.sub("", piece).strip()
            if len(piece) < MIN_CHUNK_CHARS:
                continue
            chunks.append(
                {
                    "chunk_id": f"C{start_index + len(chunks) + 1:04d}",
                    "source": source,
                    "page": page_number,
                    "text": piece,
                }
            )
    return chunks


def chunk_corpus(
    cleaned_docs: list[dict],
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
) -> list[dict]:
    """Step 3 applied to every cleaned document of the corpus."""
    all_chunks: list[dict] = []
    for doc in cleaned_docs:
        doc_chunks = chunk_with_metadata(
            doc["pages"],
            source=doc["source"],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            start_index=len(all_chunks),
        )
        logger.info("  %-42s -> %3d chunks", doc["source"], len(doc_chunks))
        all_chunks.extend(doc_chunks)
    return all_chunks


def _print_chunk_samples(chunks: list[dict], n: int = 2) -> None:
    print("\n=== STEP 3 - CHUNKING & METADATA ===")
    print(
        f"chunk_size={config.CHUNK_SIZE} chars | chunk_overlap={config.CHUNK_OVERLAP} chars "
        f"| total chunks={len(chunks)}"
    )
    # Pick two chunks from different documents for a representative sample.
    samples: list[dict] = []
    seen_sources: set[str] = set()
    for chunk in chunks:
        if chunk["source"] not in seen_sources and chunk["page"] > 1:
            samples.append(chunk)
            seen_sources.add(chunk["source"])
        if len(samples) == n:
            break
    for chunk in samples:
        meta = {"chunk_id": chunk["chunk_id"], "source": chunk["source"], "page": chunk["page"]}
        print("\nMETADATA:", json.dumps(meta))
        print(f"TEXT ({len(chunk['text'])} chars): {chunk['text']}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stdout)
    documents = ingest.clean_documents(ingest.load_documents())
    chunks = chunk_corpus(documents)
    _print_chunk_samples(chunks)


if __name__ == "__main__":
    main()
