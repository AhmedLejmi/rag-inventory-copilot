"""Steps 4 & 5 of the RAG pipeline - Embeddings, Indexing & Storage.

Public functions (referenced in the Fiche-réponse):
    * :func:`embed_chunks`              - Step 4: encode chunk texts with
      ``sentence-transformers/all-MiniLM-L6-v2`` (384-dimensional, L2-normalised).
    * :func:`build_or_load_vectorstore` - Step 5: build (or reload) the FAISS
      index, persist it in ``vectorstore/`` and report vector count/dimension.

Run ``python -m src.index`` (or ``python -m src.index --rebuild``) to build the
index from the corpus and print its statistics.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np

from . import chunking, config, ingest

logger = logging.getLogger(__name__)

INDEX_TYPE = "FAISS IndexFlatIP (exact inner product = cosine similarity on L2-normalised vectors)"


# ---------------------------------------------------------------------------
# Step 4 - Embeddings
# ---------------------------------------------------------------------------


@lru_cache(maxsize=2)
def get_embedding_model(model_name: str = config.EMBEDDING_MODEL):
    """Load (and cache) the SentenceTransformer model locally on CPU.

    The local Hugging Face cache is tried first (``local_files_only=True``) so
    that a cached model loads instantly without any network call; on a fresh
    machine the model is downloaded once from the Hugging Face Hub.
    """
    from sentence_transformers import SentenceTransformer

    logger.info("Loading embedding model %s ...", model_name)
    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:  # noqa: BLE001 - not cached yet -> download it
        return SentenceTransformer(model_name)


def embed_chunks(
    chunks: list[dict],
    model=None,
    model_name: str = config.EMBEDDING_MODEL,
    batch_size: int = config.EMBEDDING_BATCH_SIZE,
) -> np.ndarray:
    """Step 4 (Embeddings): encode the ``text`` of every chunk.

    Returns a ``float32`` array of shape ``(len(chunks), 384)``. Vectors are
    L2-normalised, so the dot product stored by FAISS equals cosine similarity.
    """
    if not chunks:
        raise ValueError("embed_chunks() received an empty chunk list")
    model = model or get_embedding_model(model_name)
    texts = [chunk["text"] for chunk in chunks]
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return np.ascontiguousarray(vectors, dtype=np.float32)


def embed_query(
    query: str,
    model=None,
    model_name: str = config.EMBEDDING_MODEL,
) -> np.ndarray:
    """Encode a single query with the same model (shape ``(1, 384)``)."""
    model = model or get_embedding_model(model_name)
    vector = model.encode(
        [query],
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return np.ascontiguousarray(vector, dtype=np.float32)


# ---------------------------------------------------------------------------
# Step 5 - Indexing & Storage
# ---------------------------------------------------------------------------


def _paths(persist_dir: Path) -> tuple[Path, Path, Path]:
    return (
        persist_dir / config.FAISS_INDEX_FILE,
        persist_dir / config.CHUNKS_FILE,
        persist_dir / config.MANIFEST_FILE,
    )


def _build_chunks_from_corpus(
    chunk_size: int, chunk_overlap: int, corpus_dir: Path
) -> tuple[list[dict], dict]:
    """Run Steps 1-3 and return ``(chunks, corpus_summary)``."""
    documents = ingest.load_documents(corpus_dir)
    cleaned_docs = ingest.clean_documents(documents)
    chunks = chunking.chunk_corpus(
        cleaned_docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    corpus_summary = {
        doc["source"]: {
            "pages": doc["page_count"],
            "covered_pages": sorted({c["page"] for c in chunks if c["source"] == doc["source"]}),
        }
        for doc in documents
    }
    return chunks, corpus_summary


def _corpus_summary_from_chunks(chunks: list[dict]) -> dict:
    """Build the corpus summary (pages, covered pages) from chunks + sources.json."""
    page_counts: dict[str, int] = {}
    if config.SOURCES_JSON.exists():
        try:
            sources = json.loads(config.SOURCES_JSON.read_text(encoding="utf-8"))
            page_counts = {d["filename"]: int(d["pages"]) for d in sources.get("documents", [])}
        except Exception:  # noqa: BLE001 - metadata file is optional here
            page_counts = {}

    summary: dict[str, dict] = {}
    covered: dict[str, set[int]] = {}
    for chunk in chunks:
        covered.setdefault(chunk["source"], set()).add(int(chunk["page"]))
    for source, pages in covered.items():
        summary[source] = {
            "pages": page_counts.get(source),
            "covered_pages": sorted(pages),
        }
    return summary


def _try_load_from_disk(
    persist_dir: Path,
    model_name: str,
    chunk_size: int,
    chunk_overlap: int,
) -> dict | None:
    """Return the persisted bundle if it exists and matches the configuration."""
    index_path, chunks_path, manifest_path = _paths(persist_dir)
    if not (index_path.exists() and chunks_path.exists() and manifest_path.exists()):
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        compatible = (
            manifest.get("embedding_model") == model_name
            and manifest.get("chunk_size") == chunk_size
            and manifest.get("chunk_overlap") == chunk_overlap
        )
        if not compatible:
            return None
        index = faiss.read_index(str(index_path))
        chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        if index.ntotal != len(chunks) or index.d != manifest.get("dimension"):
            return None
    except Exception as exc:  # corrupted/incomplete store -> rebuild
        logger.warning("Could not reload vector store (%s); rebuilding.", exc)
        return None

    return {
        "index": index,
        "chunks": chunks,
        "dimension": int(index.d),
        "num_vectors": int(index.ntotal),
        "model_name": manifest["embedding_model"],
        "index_type": manifest.get("index_type", INDEX_TYPE),
        "built_at": manifest.get("built_at"),
        "manifest": manifest,
        "persist_dir": str(persist_dir),
        "loaded_from_disk": True,
    }


def build_or_load_vectorstore(
    chunks: list[dict] | None = None,
    persist_dir: str | Path = config.VECTORSTORE_DIR,
    force_rebuild: bool = False,
    model_name: str = config.EMBEDDING_MODEL,
    chunk_size: int = config.CHUNK_SIZE,
    chunk_overlap: int = config.CHUNK_OVERLAP,
    corpus_dir: str | Path = config.CORPUS_DIR,
    verbose: bool = True,
) -> dict:
    """Step 5 (Indexing & Storage): build or reload the persisted FAISS index.

    * If a compatible index already exists in ``persist_dir`` it is reloaded.
    * Otherwise the corpus is loaded/cleaned/chunked (unless ``chunks`` is
      given), embedded, added to a ``faiss.IndexFlatIP`` and persisted as
      ``index.faiss`` + ``chunks.json`` + ``manifest.json``.

    Returns a bundle dict with ``index``, ``chunks``, ``dimension``,
    ``num_vectors``, ``model_name``, ``index_type``, ``built_at``...
    """
    persist_path = Path(persist_dir)
    persist_path.mkdir(parents=True, exist_ok=True)

    if not force_rebuild:
        bundle = _try_load_from_disk(persist_path, model_name, chunk_size, chunk_overlap)
        if bundle is not None:
            if verbose:
                print(
                    f"[INDEX] Loaded existing vector store: {bundle['num_vectors']} vectors | "
                    f"dimension={bundle['dimension']} | type=IndexFlatIP | model={bundle['model_name']}"
                )
            return bundle

    if chunks is None:
        chunks, corpus_summary = _build_chunks_from_corpus(chunk_size, chunk_overlap, Path(corpus_dir))
    else:
        chunks = list(chunks)
        corpus_summary = _corpus_summary_from_chunks(chunks)
    if not chunks:
        raise RuntimeError("No chunks available to index - is data/corpus/ populated?")

    model = get_embedding_model(model_name)
    vectors = embed_chunks(chunks, model=model, model_name=model_name)
    num_vectors, dimension = int(vectors.shape[0]), int(vectors.shape[1])

    index = faiss.IndexFlatIP(dimension)
    index.add(vectors)

    built_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest = {
        "embedding_model": model_name,
        "dimension": dimension,
        "num_vectors": num_vectors,
        "index_type": INDEX_TYPE,
        "metric": "cosine similarity (inner product on normalised vectors)",
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "chunk_size_unit": "characters",
        "built_at": built_at,
        "corpus": corpus_summary,
        "total_pages": sum(entry["pages"] or 0 for entry in corpus_summary.values()),
    }

    index_path, chunks_path, manifest_path = _paths(persist_path)
    faiss.write_index(index, str(index_path))
    chunks_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    if verbose:
        print(
            f"[INDEX] Built new FAISS index: {num_vectors} vectors | dimension={dimension} | "
            f"type=IndexFlatIP | model={model_name} | chunk_size={chunk_size} | chunk_overlap={chunk_overlap}"
        )
        print(f"[INDEX] Saved index.faiss, chunks.json and manifest.json to {persist_path}")

    return {
        "index": index,
        "chunks": chunks,
        "dimension": dimension,
        "num_vectors": num_vectors,
        "model_name": model_name,
        "index_type": INDEX_TYPE,
        "built_at": built_at,
        "manifest": manifest,
        "persist_dir": str(persist_path),
        "loaded_from_disk": False,
    }


def vectorstore_summary(bundle: dict) -> dict:
    """Small JSON-serialisable summary used by the Streamlit sidebar."""
    return {
        "index_type": bundle["index_type"],
        "embedding_model": bundle["model_name"],
        "dimension": bundle["dimension"],
        "num_vectors": bundle["num_vectors"],
        "built_at": bundle.get("built_at"),
        "chunks": len(bundle["chunks"]),
        "sources": sorted({c["source"] for c in bundle["chunks"]}),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Steps 4 & 5: embed the chunks and build/load the FAISS index.")
    parser.add_argument("--rebuild", action="store_true", help="Force rebuilding the index from data/corpus.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stdout)
    bundle = build_or_load_vectorstore(force_rebuild=args.rebuild)
    print("\n=== STEP 4 & 5 - INDEX SUMMARY ===")
    print(f"Embedding model : {bundle['model_name']}")
    print(f"Vector dimension: {bundle['dimension']}")
    print(f"Vectors indexed : {bundle['num_vectors']}")
    print(f"Vector store    : FAISS ({bundle['index_type']})")
    print(f"Persisted in    : {bundle['persist_dir']}")
    print(f"Built at (UTC)  : {bundle['built_at']}")
    print(f"Chunks metadata : {len(bundle['chunks'])} records with chunk_id, source, page, text")


if __name__ == "__main__":
    main()
