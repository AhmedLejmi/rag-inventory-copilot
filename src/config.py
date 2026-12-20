"""Central configuration for the Inventory & Supply-Chain RAG Copilot.

Every tunable parameter of the pipeline lives here so the behaviour of the
application can be inspected (and reported in the Fiche-réponse) from one place.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load GROQ_API_KEY (and optional overrides) from a local .env file if present.
# The .env file is git-ignored: secrets never live in the source code.
load_dotenv()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"
SOURCES_JSON = DATA_DIR / "sources.json"
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"

# Persisted vector store filenames
FAISS_INDEX_FILE = "index.faiss"
CHUNKS_FILE = "chunks.json"
MANIFEST_FILE = "manifest.json"

# ---------------------------------------------------------------------------
# Step 3 - Chunking
# ---------------------------------------------------------------------------
CHUNK_SIZE = 800        # characters
CHUNK_OVERLAP = 150     # characters
MIN_PAGE_CHARS = 40     # pages with fewer cleaned characters are skipped

# ---------------------------------------------------------------------------
# Step 4 & 5 - Embeddings and vector store
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
EMBEDDING_BATCH_SIZE = 32

# ---------------------------------------------------------------------------
# Step 6 - Retrieval
# ---------------------------------------------------------------------------
TOP_K = int(os.getenv("RAG_TOP_K", "4"))

# ---------------------------------------------------------------------------
# Step 8 - Answer generation
# ---------------------------------------------------------------------------
# Groq LLM (used when GROQ_API_KEY is set). If a model is unavailable on the
# account (e.g. decommissioned), the next candidate is tried automatically.
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_FALLBACK_MODELS = [
    "llama-3.3-70b-versatile",
    "openai/gpt-oss-120b",
    "llama-3.1-8b-instant",
]
GROQ_TEMPERATURE = 0.0
GROQ_TIMEOUT_SECONDS = 60

# The exact refusal sentence required by the grounding prompt. It is also the
# answer returned when the application abstains (no source is cited then).
ABSTAIN_MESSAGE = (
    "I do not have sufficient information in the provided documents to answer this question."
)

# Minimum cosine similarity between the question and the best retrieved chunk
# for the LLM to be called at all. Below this value the question is considered
# out of scope and the application abstains immediately.
MIN_RETRIEVAL_SCORE = float(os.getenv("RAG_MIN_RETRIEVAL_SCORE", "0.25"))

# Offline extractive fallback (used when GROQ_API_KEY is missing, or when
# RAG_FORCE_EXTRACTIVE=1 is set). A sentence unit must reach this cosine
# similarity with the (rewritten) search query to be quoted, and its combined
# score must be at least EXTRACTIVE_RELATIVE_CUTOFF x the best unit's score.
EXTRACTIVE_MIN_SCORE = float(os.getenv("RAG_EXTRACTIVE_MIN_SCORE", "0.42"))
EXTRACTIVE_RELATIVE_CUTOFF = float(os.getenv("RAG_EXTRACTIVE_RELATIVE_CUTOFF", "0.62"))
EXTRACTIVE_MAX_SENTENCES = 3

# Force the deterministic extractive mode even if a Groq key is configured.
FORCE_EXTRACTIVE = os.getenv("RAG_FORCE_EXTRACTIVE", "0").strip().lower() in {"1", "true", "yes"}

# Domain query rewrite: informal question words are mapped to corpus
# vocabulary before embedding (deterministic thesaurus, see src/rag.py).
ENABLE_QUERY_REWRITE = os.getenv("RAG_QUERY_REWRITE", "1").strip().lower() not in {"0", "false", "no"}
