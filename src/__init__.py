"""Inventory & Supply-Chain RAG Copilot - core package.

Pipeline modules (one module per group of mandatory RAG steps):

* ``src.ingest``   - Steps 1 & 2 : load_documents(), parse_and_clean_text()
* ``src.chunking`` - Step 3      : chunk_with_metadata()
* ``src.index``    - Steps 4 & 5 : embed_chunks(), build_or_load_vectorstore()
* ``src.rag``      - Steps 6-8   : retrieve_top_k(), build_prompt(), generate_answer()
"""

__version__ = "1.0.0"
