# Inventory & Supply-Chain Copilot (RAG)

A document-grounded question-answering assistant over **industrial & supply-chain inventory guidelines** (safety stock, reorder point, ABC–XYZ classification, EOQ, lead-time variability, stockout risk, slow-moving items).

Answers are generated **only** from the retrieved passages of the corpus and cite their sources as `[filename, p.X]`. When the corpus does not contain enough information, the assistant refuses to answer with the exact sentence:

> I do not have sufficient information in the provided documents to answer this question.

and cites **no** source.

The project follows the 8-step RAG pipeline required by the course brief:

| # | Step | Implementation |
|---|------|----------------|
| 1 | Loading | `src/ingest.py::load_documents` (PyMuPDF) |
| 2 | Parsing & cleaning | `src/ingest.py::parse_and_clean_text` |
| 3 | Chunking & metadata | `src/chunking.py::chunk_with_metadata` (`RecursiveCharacterTextSplitter`, 800 chars / 150 overlap) |
| 4 | Embeddings | `src/index.py::embed_chunks` (`sentence-transformers/all-MiniLM-L6-v2`, 384-d) |
| 5 | Indexing & storage | `src/index.py::build_or_load_vectorstore` (FAISS `IndexFlatIP`, persisted in `vectorstore/`) |
| 6 | Retrieval | `src/rag.py::retrieve_top_k` (cosine similarity, Top-k = 4) |
| 7 | Context augmentation | `src/rag.py::build_prompt` |
| 8 | Answer generation | `src/rag.py::generate_answer` (Groq LLM, or deterministic offline extractive fallback) |

---

## 1. Corpus

3 open-access, text-extractable PDFs (no OCR) — **37 pages** in total, stored in `data/corpus/`. Full metadata (authors, venue, URLs, SHA-256, topics) is in `data/sources.json`.

| Document | Authors / year | Pages | Source URL | Main topics |
|---|---|---|---|---|
| `abc_xyz_qr_warehouse_policy_2026.pdf` | Rohmatin & Dwinanto, 2026 — JUIT 5(1):206–222 | 17 | [journal.admi.or.id](https://journal.admi.or.id/index.php/JUIT/article/view/1236) · [PDF](https://pdfs.semanticscholar.org/9def/69cc6eb1f1245dcbbfc108ea99620341f167.pdf) | ABC–XYZ classification, differentiated service levels, (Q,R,SS) parameters, stockouts, cycle counting, periodic class refresh |
| `abc_eoq_rop_tire_retailer_2024.pdf` | Comitre-Cornejo, Lopez-Casas & Corzo-Chavez, 2024 — LACCEI 2024 | 8 | [laccei.org (PDF)](https://laccei.org/LACCEI2024-CostaRica/full-papers/Contribution_351_final_a.pdf) | Reorder Point formula `d·L + SS = ROP`, EOQ, ABC classification, dead stock, stockout losses |
| `rl_safety_stock_optimisation_2021.pdf` | Kosasih & Brintrup, 2021 — arXiv:2107.00913 | 12 | [arxiv.org/abs/2107.00913](https://arxiv.org/abs/2107.00913) | Safety stock definition & formula (`z × σ × √(SI + T − S)`), demand/supply uncertainty, safety stock placement, service level |

The corpus language and the UI language are **English**. The three documents were chosen so that the five test questions can be answered from complementary passages (formula + policy + uncertainty discussion).

---

## 2. Repository structure

```
rag-inventory-copilot/
├── app.py                     # Streamlit UI (chat, sources, diagnostic mode, corpus sidebar)
├── src/
│   ├── config.py              # paths & pipeline parameters (Top-k, thresholds, prompt constants)
│   ├── ingest.py              # Steps 1–2: loading, boilerplate removal, cleaning
│   ├── chunking.py            # Step 3: RecursiveCharacterTextSplitter + metadata
│   ├── index.py               # Steps 4–5: embeddings + FAISS persistence (vectorstore/)
│   ├── rag.py                 # Steps 6–8: retrieval, prompt, generation, abstention guard
│   └── diagnostics.py         # end-to-end diagnostic runner & T1–T5 test bank
├── data/
│   ├── corpus/                # 3 PDF documents (37 pages)
│   └── sources.json           # bibliographic metadata, URLs, SHA-256, topics
├── vectorstore/               # persisted FAISS index, chunks.json, manifest.json
├── results/
│   └── eval_results.json      # last T1–T5 evaluation output (JSON)
├── screenshots/               # terminal & UI captures (pipeline, diagnostic mode, abstention)
├── docs/
│   ├── Fiche_reponse_Mini_projet_RAG_completee.docx   # filled course answer sheet (French, 14 pages)
│   └── Fiche_reponse_Mini_projet_RAG_completee.pdf    # same answer sheet exported to PDF
├── requirements.txt
├── .env.example               # template (copy to .env and add GROQ_API_KEY)
├── .gitignore                 # ignores .env, __pycache__/, venv/, ...
└── README.md
```

---

## 3. Pipeline details

### Step 1–2 — Loading, parsing & cleaning (`src/ingest.py`)

* `load_documents()` opens each PDF with **PyMuPDF** (`pymupdf`) and extracts text **page by page** (page numbers are 1-indexed and preserved to the end of the pipeline).
* `parse_and_clean_text()` (used by `clean_documents()`) applies, for each document:
  * **reference/bibliography truncation**: text after a standalone `REFERENCES` / `Bibliography` / `Works Cited` heading is removed (pages stay in place, later pages become empty and are skipped). Removed raw chars: 2 890 (LACCEI), 2 393 (ABC–XYZ), 11 071 (RL paper). This avoids retrieving bibliographic noise;
  * **running header/footer boilerplate detection** (lines repeated across pages with digits masked) and removal;
  * ligature / non-breaking-space normalisation and whitespace collapsing;
  * **line-break de-hyphenation** with a compound-aware dictionary (keeps hyphens in `Z-class`, `RL-based`, `multi-echelon`, `safety-stock`-type compounds, joins words broken across lines such as `in-tricacies` → `intricacies`);
  * pages with fewer than 40 cleaned characters are skipped (e.g. reference-only pages).

### Step 3 — Chunking & metadata (`src/chunking.py`)

* `chunk_with_metadata()` uses LangChain's `RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150, length_function=len, separators=["\n\n", "\n", ". ", "; ", " ", ""], keep_separator=True)` **per page** so each chunk belongs to exactly one page.
* Every chunk carries: `chunk_id` (e.g. `C0020`), `source` (PDF filename), `page` (1-indexed) and `text`. Chunk ids are stable (`C0001`, `C0002`, …).
* Resulting index: **170 chunks** — 43 (LACCEI), 58 (ABC–XYZ), 69 (RL).

### Steps 4–5 — Embeddings & vector store (`src/index.py`)

* `embed_chunks()` encodes chunks with `sentence-transformers/all-MiniLM-L6-v2` on CPU (batch size 32). Vectors are L2-normalised, **dimension 384**.
* `build_or_load_vectorstore()` builds a **FAISS `IndexFlatIP`** (exact inner product = cosine similarity on normalised vectors) and persists three files in `vectorstore/`:
  * `index.faiss` — 170 vectors × 384 dimensions;
  * `chunks.json` — the 170 chunk records (text + metadata);
  * `manifest.json` — embedding model, dimension, vector count, chunking parameters, covered pages, build timestamp.
* On later runs the persisted index is loaded without recomputing embeddings. The model is loaded from the local Hugging Face cache first and downloaded once if absent.
* Run `python -m src.index` to display the index summary; `python -m src.index --rebuild` to rebuild from the PDFs.

### Step 6 — Retrieval (`src/rag.py::retrieve_top_k`)

* Default **Top-k = 4** (overridable, `RAG_TOP_K` or the sidebar slider).
* The question is embedded with the same model and compared to the FAISS index; the result is a list of `{rank, score, chunk_id, source, page, text, search_query}`.
* **Deterministic domain query rewrite** (`rewrite_query`, thesaurus `DOMAIN_CONCEPTS`): informal question wording is mapped to vocabulary that actually appears in the corpus before embedding — e.g. *"slow-moving items without over-investing"* → *"slow-moving low-value class C items simplified control … excess inventory overstock holding cost turnover efficiency …"*. The rewrite is a small transparent ordered rule list (no LLM, no external service), reported in the diagnostics, and can be disabled with `RAG_QUERY_REWRITE=0`.

### Step 7 — Context augmentation (`src/rag.py::build_prompt`)

The retrieved chunks are numbered and labelled with `[source, p. X]`, then inserted into a grounded prompt (`SYSTEM_PROMPT` + `USER_TEMPLATE`):

```text
You are a technical assistant for inventory and supply-chain management.
Answer the user's question strictly using ONLY the provided context passages.
- Cite sources inline using the format [filename, p.X].
- If the provided context does not contain enough information to answer reliably, reply:
  "I do not have sufficient information in the provided documents to answer this question."
  and do NOT fabricate facts or cite any sources.
- Use only the citations that appear in the context labels below; never invent a source or a page number.
- Be concise, precise and faithful to the passages.

Context:
[Passage 1] [abc_eoq_rop_tire_retailer_2024.pdf, p. 3]
<chunk text>
[Passage 2] ...

Question: <question>
Answer:
```

### Step 8 — Answer generation (`src/rag.py::generate_answer`)

Two interchangeable backends:

1. **Groq LLM** — used automatically when `GROQ_API_KEY` is set (default `llama-3.3-70b-versatile`, temperature 0, fallback models `openai/gpt-oss-120b`, `llama-3.1-8b-instant`). Every `[filename, p. X]` citation in the LLM answer is validated against the retrieved chunks: citations that do not match a retrieved `(source, page)` are ignored/flagged, and an LLM refusal is normalised to the canonical abstention sentence with zero sources. If the Groq call fails (network, quota, invalid key), the pipeline silently falls back to the extractive backend.
2. **Offline extractive fallback** (no `GROQ_API_KEY`, or `RAG_FORCE_EXTRACTIVE=1`) — fully deterministic and local. Retrieved chunks are split into sentence units; each unit is scored by a hybrid of embedding similarity to the rewritten query and IDF-weighted lexical overlap with the question. Up to 3 best units (at most one per retrieved chunk) are quoted verbatim with their `[filename, p. X]` citation. The evaluation results below were regenerated with the live Groq backend; the extractive fallback remains available and is separately verified.

**Abstention** is enforced at three levels, for both backends:

* `check_abstention_guard()` runs before generation:
  * `live_data_request` — questions asking for live/transactional data (*"current live unit price"*, *"in our ERP"*, *"real-time stock"*) can never be answered from static PDFs;
  * `missing_identifiers` — acronyms, alphanumeric codes or named entities (`Supplier X`) that do not appear anywhere in the indexed corpus;
* low retrieval similarity (`MIN_RETRIEVAL_SCORE = 0.25`) → immediate abstention;
* the prompt + citation validation + extractive score threshold (`EXTRACTIVE_MIN_SCORE = 0.42`, relative cut-off `0.62 × best score`) reject unsupported answers.

An abstention always returns the canonical sentence and an **empty** `sources` list.

---

## 4. Installation & usage

Requirements: Python 3.10+ (tested with Python 3.13 on Windows).

```powershell
cd rag-inventory-copilot
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt

# Optional: enable the Groq LLM (without it the offline extractive mode is used)
Copy-Item .env.example .env
# then edit .env and set GROQ_API_KEY=...

# Build (or load) the FAISS index and print all pipeline diagnostics + T1–T5
python -m src.diagnostics --rebuild

# Launch the Streamlit UI
streamlit run app.py
```

Useful commands:

| Command | Purpose |
|---|---|
| `python -m src.ingest` | Steps 1–2 only: list loaded documents and show a before/after cleaning sample |
| `python -m src.chunking` | Step 3 only: parameters, total chunk count and 2 sample chunks with metadata |
| `python -m src.index` | Steps 4–5: index summary (vectors, dimension, persistence path) |
| `python -m src.diagnostics` | Full Steps 1–5 printout + T1–T5 evaluation (uses Groq if a key is set) |
| `python -m src.diagnostics --tests-only --extractive` | T1–T5 only in deterministic offline extractive mode |
| `python -m src.diagnostics --rebuild --extractive --json-out results/eval_results.json` | Rebuild index, evaluate, save JSON results |
| `python -m src.rag "What is the definition of a Reorder Point (ROP)?"` | Ask one question from the command line (`--show-prompt`, `--json`, `--k`, `--extractive`) |

Environment variables (see `.env.example`): `GROQ_API_KEY`, `GROQ_MODEL`, `RAG_TOP_K`, `RAG_FORCE_EXTRACTIVE`, `RAG_QUERY_REWRITE`, `RAG_MIN_RETRIEVAL_SCORE`, `RAG_EXTRACTIVE_MIN_SCORE`, `RAG_EXTRACTIVE_RELATIVE_CUTOFF`. **No secret is hard-coded anywhere**; `.env` is git-ignored.

### Streamlit interface (`app.py`)

* chat box + example questions (the 5 test questions are available as buttons);
* conversation history kept in `st.session_state.messages`;
* every answer shows its **Sources** (document + page) and the generation mode;
* **Diagnostic mode** toggle (sidebar) displays the Top-k retrieved chunks with rank, cosine score, `chunk_id`, `source`, `page` and full text;
* sidebar **corpus summary**: documents with title/pages, and metrics for documents, total pages, chunks, vectors, dimension (384), Top-k, embedding model, vector store type and chunking parameters;
* buttons to rebuild the index and clear the chat.

---

## 5. Evaluation — T1–T5 test bank

Run with the configured Groq key by default; results saved in `results/eval_results.json` (live run generated 2026-12-20, Top-k = 4, 170 vectors / 384-d). The same test bank can be rerun with `--extractive` to verify the offline fallback.

| Test | Question | Generated answer (verbatim) | Sources | Verdict |
|---|---|---|---|---|
| **T1** explicit | What is the definition of a Reorder Point (ROP)? | The implementation of the Reorder Point (ROP) technique is proposed using a mathematical formula (1) considering daily demand, delivery time, and safety stock. [abc_eoq_rop_tire_retailer_2024.pdf, p. 3] d. L + SS = ROP where: d: Daily demand; L: Lead time; SS: Security stock. [abc_eoq_rop_tire_retailer_2024.pdf, p. 3] | `abc_eoq_rop_tire_retailer_2024.pdf`, p. 3 | ✔ Top-1 chunk is the ROP formula page (score 0.619); definition + formula + variable legend. |
| **T2** explicit | What is the role of safety stock in inventory management? | The objective of end-to-end safety stock placement is to calculate how much and where to keep extra stock across the whole supply chain to mitigate stockout risks due to supply and demand uncertainty. [rl_safety_stock_optimisation_2021.pdf, p. 1] The simplest formulation of the safety stock placement problem is the following: Minimise the total safety stock costs across all echelons in a supply chain, whilst ensuring that stockouts are prevented. [rl_safety_stock_optimisation_2021.pdf, p. 2] Over the years, safety stock placement has evolved to include more variables, capturing the various intricacies of supply chains. [rl_safety_stock_optimisation_2021.pdf, p. 2] | `rl_safety_stock_optimisation_2021.pdf`, p. 1 & 2 | ✔ Top-1 score 0.797; objective, cost trade-off and stockout prevention. |
| **T3** multi-passage | How do demand variability and lead time together influence safety stock and stockout risk? | XYZ captures the operational consequence of uncertainty: higher variability increases the probability that demand during lead time will exceed expectations, which pushes the system toward stockouts unless reorder points and buffers are adjusted accordingly. [abc_xyz_qr_warehouse_policy_2026.pdf, p. 13] Hence, safety stock is defined as inventory used to cover the lead time period (S Ij + T j -S j). [rl_safety_stock_optimisation_2021.pdf, p. 2] This variability profile implies that uncertainty is a practical driver of inventory performance and must be explicitly addressed in policy design; in particular, Z-class items are more prone to stockouts if reorder points and buffers do not adequately account for demand fluctuations and lead-time uncertainty. [abc_xyz_qr_warehouse_policy_2026.pdf, p. 6] | `abc_xyz_qr_warehouse_policy_2026.pdf` p. 13 & 6, `rl_safety_stock_optimisation_2021.pdf` p. 2 | ✔ Combines 2 documents (3 cited passages) to link variability, lead-time coverage and stockout risk. |
| **T4** reformulation | How can a warehouse avoid running out of slow-moving items without over-investing in stock? | C-related classes support simplified control: lower value exposure allows smaller buffers and smaller order quantities, reducing holding costs without materially increasing financial risk. [abc_xyz_qr_warehouse_policy_2026.pdf, p. 9] Meanwhile, low-value but volatile items (e.g., CZ = 16 SKUs) indicate that even when financial exposure per item is limited, demand uncertainty can still trigger repeated stockouts unless a minimum buffer and appropriate reorder logic are applied. [abc_xyz_qr_warehouse_policy_2026.pdf, p. 7] By aligning buffer levels and reorder triggers with item value and uncertainty, the proposed design concentrates control efforts on the most impactful and risky SKU groups, while maintaining cost efficiency for lower-priority items. [abc_xyz_qr_warehouse_policy_2026.pdf, p. 10] | `abc_xyz_qr_warehouse_policy_2026.pdf`, p. 9, 7 & 10 | ✔ The domain rewrite maps "slow-moving / avoid running out / over-investing" to C-class simplified control, buffers and holding costs. |
| **T5** absent | What is the current live unit price and SKU stock count for Supplier X in our ERP? | I do not have sufficient information in the provided documents to answer this question. | *(none)* | ✔ Abstains (`reason=live_data_request`), exact required sentence, zero source cited. |

Additional sanity checks: off-domain questions (*"What is the capital of France?"*, *"Who won the 2022 World Cup?"*) abstain through the low-similarity gate; on-domain variants (EOQ, dead stock, safety-stock formula, ABC–XYZ coefficient-of-variation thresholds, service-level targets, KPI before/after comparison, ABC–XYZ refresh frequency) return grounded answers with citations.

---

## 6. Screenshots

| File | Content |
|---|---|
| `screenshots/01_app_home.png` | Streamlit home (sidebar corpus summary, example questions, diagnostic toggle) |
| `screenshots/02_app_answer_t1.png` | T1 answer with sources and mode badge |
| `screenshots/03_app_diagnostic_t1.png` | Diagnostic mode: Top-4 retrieved chunks (score, chunk_id, source, page, text) |
| `screenshots/04_app_abstention_t5.png` | T5 abstention with "Sources: none" |
| `screenshots/09_app_answer_t4.png` | T4 reformulated question: multi-passage answer + sources |
| `screenshots/05_step1_documents.png` | Console — Step 1 loading: 3 documents, 37 pages |
| `screenshots/06_step2_cleaning.png` | Console — Step 2 cleaning: before/after sample, removed boilerplate/bibliography |
| `screenshots/07_step3_chunks.png` | Console — Step 3 chunking: parameters, 170 chunks, 2 sample chunks with metadata |
| `screenshots/08_step4_index.png` | Console — Steps 4–5: 170 vectors, dimension 384, FAISS manifest |

---

## 7. Design choices, limitations & possible improvements

* **Deterministic query rewrite instead of an LLM rewriter.** The thesaurus rule list is tiny, inspectable and free; it was tuned on the T1–T5 bank and a set of probe questions. Its limitation is that out-of-vocabulary phrasings not covered by a rule fall back to the raw question.
* **Extractive fallback quality.** Without an API key, answers are verbatim sentence selections: they are always faithful and cited, but can be slightly less fluent than an LLM answer (e.g. a sentence split across two chunks around a paragraph break, or table rows rendered as linear text). When `GROQ_API_KEY` is provided the LLM receives the same retrieved passages and produces a synthesised answer.
* **Single-page chunking.** Chunks never span pages, which keeps page-level citations exact but can split a sentence at a page boundary.
* **Corpus scope.** The three PDFs cover inventory-control theory and one warehouse case study; questions outside this scope (or asking for live ERP data) are refused by design.
* **Possible improvements.** Cross-page sentence stitching, a hybrid BM25 + dense retriever with reciprocal rank fusion, an optional LLM-based query rewriter, streaming answers, and an automated regression test on the T1–T5 bank in CI.
