"""End-to-end diagnostic runner for the RAG pipeline and the evaluation test bank.

It prints, in order:
  * Step 1 - loaded documents (filename, page count, characters);
  * Step 2 - cleaning statistics + a before/after sample;
  * Step 3 - chunking parameters, total chunk count and real chunk samples;
  * Steps 4 & 5 - embedding model, vector count and dimension;
  * Steps 6-8 - the five evaluation questions T1-T5 with the Top-k retrieved
    chunks and the final grounded answer.

Everything printed here is meant to be reused in the Fiche-réponse.

Usage:
    python -m src.diagnostics                # full run (uses the cached index)
    python -m src.diagnostics --rebuild      # rebuild the index first
    python -m src.diagnostics --tests-only   # only the T1-T5 test bank
    python -m src.diagnostics --extractive   # force the offline extractive mode
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from . import chunking, config, ingest
from .index import build_or_load_vectorstore, get_embedding_model, vectorstore_summary
from .rag import answer_question, build_prompt

TEST_BANK = [
    ("T1", "explicite", "What is the definition of a Reorder Point (ROP)?"),
    ("T2", "explicite", "What is the role of safety stock in inventory management?"),
    (
        "T3",
        "multi-passages",
        "How do demand variability and lead time together influence safety stock and stockout risk?",
    ),
    (
        "T4",
        "reformulation",
        "How can a warehouse avoid running out of slow-moving items without over-investing in stock?",
    ),
    (
        "T5",
        "absente",
        "What is the current live unit price and SKU stock count for Supplier X in our ERP?",
    ),
]


def _banner(title: str) -> None:
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def print_steps(bundle: dict, force_rebuild: bool = False) -> dict:
    """Run/print Steps 1-5 and return the (possibly rebuilt) vector-store bundle."""
    documents = ingest.load_documents()
    _banner("STEP 1 - LOADING (src/ingest.py::load_documents)")
    print(f"{'#':<3}{'Document':<44}{'Pages':>6}{'Raw chars':>12}")
    print("-" * 66)
    for index, doc in enumerate(documents, start=1):
        print(f"{index:<3}{doc['source']:<44}{doc['page_count']:>6}{sum(len(p) for p in doc['raw_pages']):>12}")
    print("-" * 66)
    print(
        f"TOTAL: {len(documents)} documents | {sum(d['page_count'] for d in documents)} pages | "
        f"{sum(sum(len(p) for p in d['raw_pages']) for d in documents)} raw characters"
    )

    cleaned_docs = ingest.clean_documents(documents)
    _banner("STEP 2 - PARSING & CLEANING (src/ingest.py::parse_and_clean_text)")
    for raw_doc, clean_doc in zip(documents, cleaned_docs):
        stats = clean_doc["stats"]
        print(
            f"- {clean_doc['source']}: raw={stats['raw_chars']} -> cleaned={stats['cleaned_chars']} chars | "
            f"boilerplate patterns removed={stats['boilerplate_patterns']} | "
            f"bibliography removed={stats['chars_removed_references']} raw chars | "
            f"pages skipped (<{config.MIN_PAGE_CHARS} chars)={stats['empty_or_tiny_pages']}"
        )
    first = cleaned_docs[0]
    print(f"\nBEFORE (raw, {first['source']} p.1, 420 chars):")
    print(repr(first["raw_pages"][0][:420]))
    print(f"\nAFTER  (clean, {first['source']} p.1, 420 chars):")
    print(repr(first["pages"][0][:420]))

    chunks = chunking.chunk_corpus(cleaned_docs)
    _banner("STEP 3 - CHUNKING & METADATA (src/chunking.py::chunk_with_metadata)")
    per_doc: dict[str, int] = {}
    for chunk in chunks:
        per_doc[chunk["source"]] = per_doc.get(chunk["source"], 0) + 1
    print(f"chunk_size={config.CHUNK_SIZE} chars | chunk_overlap={config.CHUNK_OVERLAP} chars | unit=characters")
    print(f"TOTAL CHUNKS: {len(chunks)}")
    for source, count in per_doc.items():
        print(f"  - {source}: {count} chunks")
    samples: list[dict] = []
    seen: set[str] = set()
    for chunk in chunks:
        if chunk["source"] not in seen and chunk["page"] > 1:
            samples.append(chunk)
            seen.add(chunk["source"])
        if len(samples) == 3:
            break
    for chunk in samples[:2]:
        print("\nSAMPLE CHUNK METADATA:", json.dumps({k: chunk[k] for k in ("chunk_id", "source", "page")}))
        print(f"TEXT ({len(chunk['text'])} chars): {chunk['text']}")

    _banner("STEPS 4 & 5 - EMBEDDINGS, INDEXING & STORAGE (src/index.py)")
    bundle = build_or_load_vectorstore(chunks=chunks, force_rebuild=force_rebuild, verbose=True)
    summary = vectorstore_summary(bundle)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return bundle


def run_test_bank(bundle: dict, embedding_model, force_extractive: bool | None, show_prompt: bool) -> list[dict]:
    """Run T1-T5 and print the retrieved chunks, the answer and the sources."""
    results: list[dict] = []
    for test_id, kind, question in TEST_BANK:
        _banner(f"{test_id} ({kind}) - QUESTION: {question}")
        result = answer_question(
            question,
            k=config.TOP_K,
            bundle=bundle,
            embedding_model=embedding_model,
            force_extractive=force_extractive,
        )
        print(f"--- STEP 6: Top-{len(result['retrieved'])} retrieved chunks (cosine similarity) ---")
        for chunk in result["retrieved"]:
            print(
                f"#{chunk['rank']} score={chunk['score']:.4f} | {chunk['chunk_id']} | "
                f"{chunk['source']} | page {chunk['page']}"
            )
            print("    " + chunk["text"][:300].replace("\n", " ") + ("..." if len(chunk["text"]) > 300 else ""))
        if show_prompt:
            print("\n--- STEP 7: prompt messages ---")
            for message in build_prompt(question, result["retrieved"]):
                print(f"[{message['role']}]\n{message['content']}\n")
        print(f"\n--- STEP 8: final answer (mode={result['mode']}, model={result.get('model')}) ---")
        print(result["answer"])
        print(
            "SOURCES:",
            ", ".join(f"{s['source']} p.{s['page']}" for s in result["sources"]) or "(none)",
        )
        if result.get("abstained"):
            print(f"ABSTAINED: yes | reason={result.get('reason')}")
        if result.get("invalid_citations"):
            print("IGNORED CITATIONS (not in retrieved chunks):", result["invalid_citations"])
        results.append(
            {
                "test_id": test_id,
                "kind": kind,
                "question": question,
                "answer": result["answer"],
                "sources": result["sources"],
                "abstained": result["abstained"],
                "reason": result.get("reason"),
                "mode": result["mode"],
                "model": result.get("model"),
                "retrieved": [
                    {
                        "rank": c["rank"],
                        "score": round(c["score"], 4),
                        "chunk_id": c["chunk_id"],
                        "source": c["source"],
                        "page": c["page"],
                        "text": c["text"],
                    }
                    for c in result["retrieved"]
                ],
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnostic runner for the RAG pipeline and T1-T5 test bank.")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuilding the FAISS index before the tests.")
    parser.add_argument("--tests-only", action="store_true", help="Skip Steps 1-5 printout; run only T1-T5.")
    parser.add_argument("--extractive", action="store_true", help="Force the offline extractive mode.")
    parser.add_argument("--show-prompt", action="store_true", help="Print the full prompt for every test question.")
    parser.add_argument(
        "--json-out",
        default=str(config.PROJECT_ROOT / "results" / "eval_results.json"),
        help="Where to save the test-bank results as JSON.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s", stream=sys.stdout)
    force_extractive = True if args.extractive else None

    if args.tests_only:
        bundle = build_or_load_vectorstore(force_rebuild=args.rebuild, verbose=True)
    else:
        bundle = print_steps(None, force_rebuild=args.rebuild)  # type: ignore[arg-type]
    embedding_model = get_embedding_model(bundle["model_name"])

    results = run_test_bank(bundle, embedding_model, force_extractive, args.show_prompt)

    out_path = Path(args.json_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": results[0]["mode"] if results else None,
        "top_k": config.TOP_K,
        "embedding_model": bundle["model_name"],
        "vectorstore": vectorstore_summary(bundle),
        "tests": results,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved test-bank results to {out_path}")


if __name__ == "__main__":
    main()
