"""Steps 6, 7 & 8 of the RAG pipeline - Retrieval, Augmentation, Generation.

Public functions (referenced in the Fiche-réponse):
    * :func:`retrieve_top_k`   - Step 6: embed the question (after a small
      domain query rewrite, see below) and return the Top-k most similar
      chunks with their cosine similarity score and metadata.
    * :func:`build_prompt`     - Step 7: build the grounded system + user prompt
      containing the numbered context passages and the abstention instruction.
    * :func:`generate_answer`  - Step 8: call the LLM (Groq) and return the
      answer with structured citations, or abstain without citing any source.

Generation backends
-------------------
* **Groq LLM** (used when ``GROQ_API_KEY`` is set): the model receives the
  prompt built by :func:`build_prompt` and must answer only from the passages,
  citing ``[filename, p.X]``.
* **Offline extractive fallback** (no key, or ``RAG_FORCE_EXTRACTIVE=1``):
  deterministic and local. The retrieved passages are split into sentence
  units, each unit is scored by a hybrid of embedding similarity and IDF
  weighted lexical overlap with the (rewritten) question, and the best units
  are quoted verbatim with their ``[filename, p.X]`` citation. The same
  abstention sentence is returned when the corpus cannot support an answer.

Domain query rewrite
--------------------
Questions often use informal words that never appear in the corpus
("slow-moving items", "avoid running out", "over-investing"). Before the
embedding step, :func:`rewrite_query` checks the question against a small,
transparent inventory-management thesaurus (``DOMAIN_CONCEPTS``) and replaces
it with the equivalent domain vocabulary (e.g. "slow-moving" -> "low-value
class C items simplified control smaller buffers order quantities holding
costs..."). The rewrite is reported by the diagnostics so that retrieval stays
fully traceable. It can be disabled with ``RAG_QUERY_REWRITE=0``.

Run ``python -m src.rag "your question"`` for a command-line diagnostic.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
from collections import Counter
from pathlib import Path

from typing import NamedTuple

import numpy as np

from . import config
from .index import embed_query, get_embedding_model

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Step 7 - Context augmentation prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a technical assistant for inventory and supply-chain management.
Answer the user's question strictly using ONLY the provided context passages.
- Cite sources inline using the format [filename, p.X].
- If the provided context does not contain enough information to answer reliably, reply:
  "I do not have sufficient information in the provided documents to answer this question."
  and do NOT fabricate facts or cite any sources.
- Use only the citations that appear in the context labels below; never invent a source or a page number.
- Be concise, precise and faithful to the passages."""

USER_TEMPLATE = """Context:
{context}

Question: {question}
Answer:"""


def format_context(retrieved_chunks: list[dict]) -> str:
    """Number the retrieved chunks and label each one with ``[source, p.X]``."""
    blocks: list[str] = []
    for number, chunk in enumerate(retrieved_chunks, start=1):
        label = f"[{chunk['source']}, p. {chunk['page']}]"
        blocks.append(f"[Passage {number}] {label}\n{chunk['text'].strip()}")
    return "\n\n".join(blocks)


def build_prompt(question: str, retrieved_chunks: list[dict]) -> list[dict]:
    """Step 7 (Context Augmentation): build the grounded chat messages.

    Returns ``[{"role": "system", ...}, {"role": "user", ...}]`` where the user
    message contains the numbered context passages followed by the question.
    """
    context = format_context(retrieved_chunks)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(context=context, question=question.strip())},
    ]


# ---------------------------------------------------------------------------
# Domain query rewrite (deterministic, transparent thesaurus)
# ---------------------------------------------------------------------------

class ConceptRule(NamedTuple):
    """One thesaurus rule: ``pattern`` in the question -> ``expansion`` query.

    ``exclusive`` rules describe a specific *combination* of concepts (for
    example "role of safety stock" or "demand variability AND lead time").
    When such a rule matches, its expansion is used alone as the search query
    because mixing it with the generic single-concept expansions was found to
    dilute the query embedding.
    """

    pattern: str
    expansion: str
    exclusive: bool = False


# Rules are evaluated in order; at most ``max_terms`` non-exclusive rules are
# combined into one search query. Expanded queries only use vocabulary that
# appears in the corpus.
DOMAIN_CONCEPTS: list[ConceptRule] = [
    # --- combined-intent rules (exclusive: used on their own) --------------
    ConceptRule(
        r"\b(?:role|purpose|objective|importance|function)\b[^?]*\bsafety\s+stock\b"
        r"|\bsafety\s+stock\b[^?]*\b(?:role|purpose|objective|importance|function)\b",
        "objective of safety stock placement calculate how much extra stock mitigate stockout "
        "risks supply and demand uncertainty whilst ensuring stockouts are prevented",
        exclusive=True,
    ),
    ConceptRule(
        r"\b(?:formula|equation|calculat\w*|comput\w*|how\s+is\s+safety\s+stock)\b[^?]*\bsafety\s+stock\b"
        r"|\bsafety\s+stock\b[^?]*\b(?:formula|equation|calculat\w*|comput\w*)\b",
        "safety stock formula service level multiplier standard deviation of demand lead time "
        "coverage processing time",
        exclusive=True,
    ),
    ConceptRule(
        r"(?:demand\s+(?:variability|fluctuations?|uncertainty)|variabilit\w*|fluctuat\w*|uncertain\w*)"
        r"[^?]*\blead[-\s]?time\b"
        r"|\blead[-\s]?time\b[^?]*"
        r"(?:demand\s+(?:variability|fluctuations?|uncertainty)|variabilit\w*|fluctuat\w*|uncertain\w*)",
        "demand variability standard deviation lead time safety stock formula service level "
        "stockout risk lead time uncertainty",
        exclusive=True,
    ),
    ConceptRule(
        r"\b(?:refresh\w*|recalibrat\w*|how\s+often|how\s+frequen\w*|review\s+(?:frequency|cycle|period))\b",
        "periodic ABC XYZ refresh quarterly recalibration demand shifts new SKUs "
        "governance routine review exception rules",
        exclusive=True,
    ),
    ConceptRule(
        r"(?:\b(?:before[\s\-–]+after|kpi\w*|implement\w*|impact|effect\w*|performance|"
        r"decreas\w*|reduc\w*|drop\w*|fall\w*|lower\w*|improv\w*|gain\w*)\b[^?]*"
        r"\b(?:stock[- ]?outs?|cost|inventory|kpi)\b"
        r"|\b(?:stock[- ]?outs?|cost|inventory|kpi)\b[^?]*"
        r"\b(?:before[\s\-–]+after|kpi\w*|implement\w*|impact|effect\w*|performance|"
        r"decreas\w*|reduc\w*|drop\w*|fall\w*|lower\w*|improv\w*|gain\w*)\b)",
        "total inventory cost decreases ordering and holding costs stockout incidents drop "
        "stockout rate service level rises percentage points before-after",
        exclusive=True,
    ),
    # --- single-concept rules (combined, up to max_terms) -------------------
    ConceptRule(
        r"slow[-\s]?moving",
        "slow-moving low-value class C items simplified control smaller buffers order quantities "
        "holding costs avoid stockouts buffer reorder point",
    ),
    ConceptRule(
        r"over[-\s]?(?:invest\w*|stock\w*)|excess\s+(?:stock|inventory)",
        "excess inventory overstock holding cost turnover efficiency",
    ),
    ConceptRule(
        r"dead\s+stock|obsolet\w*",
        "dead stock obsolescence storage cost excess inventory",
    ),
    ConceptRule(
        r"demand\s+variability|variabilit\w*|fluctuat\w*|uncertain\w*",
        "demand variability standard deviation of demand safety stock stockout risk service level",
    ),
    ConceptRule(
        r"lead[-\s]?time",
        "lead time uncertainty safety stock stockout risk reorder point buffer service level",
    ),
    ConceptRule(
        r"reorder\s+point|\bROP\b",
        "reorder point ROP formula daily demand lead time safety stock calculation",
    ),
    ConceptRule(
        r"safety\s+stock|buffer\s+stock",
        "role of safety stock buffer stock protect against stockouts demand and lead time "
        "uncertainty service level",
    ),
    ConceptRule(
        r"stock[-\s]?outs?|run(?:ning)?\s+out|shortage\w*",
        "avoid stockouts safety stock buffer reorder point demand uncertainty",
    ),
    ConceptRule(
        r"\bABC\b|\bXYZ\b|classif\w*",
        "ABC XYZ classification annual usage value demand variability coefficient of variation "
        "inventory policy",
    ),
    ConceptRule(
        r"\bEOQ\b|economic\s+order\s+quantity",
        "economic order quantity EOQ formula annual demand ordering cost holding cost",
    ),
    ConceptRule(
        r"cycl[ei]\s+count\w*",
        "cycle counting inventory record accuracy ABC classes",
    ),
    ConceptRule(
        r"forecast\w*",
        "demand forecasting inventory",
    ),
]


def rewrite_query(question: str, max_terms: int = 3, enabled: bool | None = None) -> dict:
    """Rewrite an informal question into corpus vocabulary (deterministic).

    Returns ``{"original", "rewritten", "matched_concepts", "changed"}``.
    When no domain concept is recognised (or when the rewrite is disabled) the
    rewritten query is simply the original question. An ``exclusive`` rule
    replaces the whole query with its expansion.
    """
    use_rewrite = config.ENABLE_QUERY_REWRITE if enabled is None else enabled
    original = " ".join((question or "").split())
    if not use_rewrite:
        return {"original": original, "rewritten": original, "matched_concepts": [], "changed": False}
    matched: list[str] = []
    expansions: list[str] = []
    for rule in DOMAIN_CONCEPTS:
        if not re.search(rule.pattern, original, re.IGNORECASE):
            continue
        matched.append(rule.pattern)
        expansions.append(rule.expansion)
        if rule.exclusive:
            break
        if len(expansions) >= max_terms:
            break
    if not expansions:
        return {"original": original, "rewritten": original, "matched_concepts": [], "changed": False}
    rewritten = " ".join(expansions)
    return {
        "original": original,
        "rewritten": rewritten,
        "matched_concepts": matched,
        "changed": rewritten.lower() != original.lower(),
    }


# ---------------------------------------------------------------------------
# Step 6 - Retrieval
# ---------------------------------------------------------------------------


def retrieve_top_k(
    query: str,
    k: int = config.TOP_K,
    bundle: dict | None = None,
    embedding_model=None,
    expand_query: bool = True,
) -> list[dict]:
    """Step 6 (Retrieval): return the Top-k chunks most similar to ``query``.

    The query is first passed through :func:`rewrite_query` (domain
    thesaurus). Each result is a dict with ``rank``, ``score`` (cosine
    similarity in [-1, 1], higher is better), ``chunk_id``, ``source``,
    ``page``, ``text`` and ``search_query`` (the query actually embedded).
    """
    if bundle is None:
        from .index import build_or_load_vectorstore

        bundle = build_or_load_vectorstore(verbose=False)
    embedding_model = embedding_model or get_embedding_model(bundle["model_name"])

    rewrite = rewrite_query(query, enabled=expand_query)
    search_query = rewrite["rewritten"]
    if rewrite["changed"]:
        logger.info("Query rewritten for retrieval: %s", search_query)

    query_vector = embed_query(search_query, model=embedding_model)
    k = max(1, min(int(k), bundle["num_vectors"]))
    scores, indices = bundle["index"].search(query_vector, k)

    results: list[dict] = []
    for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
        if idx < 0:
            continue
        chunk = bundle["chunks"][int(idx)]
        results.append(
            {
                "rank": rank,
                "score": float(score),
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "page": int(chunk["page"]),
                "text": chunk["text"],
                "search_query": search_query,
            }
        )
    return results


# ---------------------------------------------------------------------------
# Step 8 - Answer generation helpers
# ---------------------------------------------------------------------------

CITATION_RE = re.compile(
    r"[\[【]\s*([^\[\]【】,;]+?)\s*,\s*(?:pp?\.?|pages?)\s*(\d+)(?:\s*[-–]\s*\d+)?\s*[\]】]",
    re.IGNORECASE,
)

PASSAGE_CITATION_RE = re.compile(
    r"[\[【]\s*Passage\s*([\d]+)\s*,\s*(?:pp?\.?|pages?)\s*([\d]+)\s*[\]】]",
    re.IGNORECASE,
)

_ABSTENTION_MARKERS = (
    "do not have sufficient information",
    "does not have sufficient information",
    "do not have enough information",
    "insufficient information in the provided",
    "does not contain enough information",
    "cannot answer this question based on the provided",
    "not enough information in the provided",
)


def _normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def _abstain(reason: str, mode: str = "extractive", model: str | None = None, **extra) -> dict:
    """Build the standard abstention result: refusal sentence, no source."""
    result = {
        "answer": config.ABSTAIN_MESSAGE,
        "sources": [],
        "abstained": True,
        "mode": mode,
        "model": model,
        "reason": reason,
    }
    result.update(extra)
    return result


def _looks_like_abstention(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in _ABSTENTION_MARKERS)


def extract_citations(answer_text: str, retrieved_chunks: list[dict]) -> tuple[list[dict], list[str]]:
    """Parse inline ``[filename, p.X]`` citations and validate them.

    A citation is accepted only if its ``(source, page)`` pair belongs to the
    chunks that were actually retrieved. Returns ``(valid_sources, invalid_raw)``.
    """
    retrieved_pairs = {(c["source"], int(c["page"])) for c in retrieved_chunks}
    known: dict[str, set[int]] = {}
    for src, page in retrieved_pairs:
        known[src] = known.get(src, set()) | {page}

    valid_sources: list[dict] = []
    invalid: list[str] = []

    # The model is sometimes trained to refer to the prompt labels instead of
    # repeating the filename.  Accept those labels, but still validate that
    # both rank and page correspond to an actually retrieved chunk.
    for match in PASSAGE_CITATION_RE.finditer(answer_text or ""):
        rank = int(match.group(1))
        page = int(match.group(2))
        candidate = next((c for c in retrieved_chunks if int(c.get("rank", 0)) == rank), None)
        if candidate is not None and int(candidate["page"]) == page:
            pair = {"source": candidate["source"], "page": page}
            if pair not in valid_sources:
                valid_sources.append(pair)
        else:
            invalid.append(match.group(0))

    for match in CITATION_RE.finditer(answer_text or ""):
        raw_name = match.group(1).strip().strip("`'\"*")
        page = int(match.group(2))
        norm_raw = _normalize_name(raw_name)
        matched_source = None
        for src, pages in known.items():
            if page not in pages or not norm_raw:
                continue
            norm_src = _normalize_name(src)
            norm_stem = _normalize_name(Path(src).stem)
            if (
                norm_raw == norm_src
                or norm_raw == norm_stem
                or (len(norm_raw) >= 10 and (norm_raw in norm_src or norm_src in norm_raw))
            ):
                matched_source = src
                break
        if matched_source is not None:
            pair = {"source": matched_source, "page": page}
            if pair not in valid_sources:
                valid_sources.append(pair)
        else:
            invalid.append(match.group(0))
    return valid_sources, invalid


# ---------------------------------------------------------------------------
# Abstention guard: live/transactional data and unknown identifiers
# ---------------------------------------------------------------------------

# A static PDF corpus cannot answer questions about live or private
# transactional data (prices, stock counts in "our ERP"...).
_LIVE_DATA_PATTERNS = (
    r"\b(?:live|real[-\s]?time|up[-\s]?to[-\s]?date)\b",
    r"\b(?:in|from|inside)\s+our\s+(?:erp|wms|tms|crm|system|database|records|accounting)\b",
    r"\bour\s+(?:erp|wms|tms|crm|database|accounting\s+system)\b",
    r"\b(?:current|latest|today'?s)\s+(?:live\s+)?(?:unit\s+)?(?:price|cost|stock\s+count|stock\s+level|"
    r"stock\s+quantity|stock\s+balance|on[-\s]?hand|inventory\s+(?:level|count|quantity|balance))\b",
)

# All-caps words that are ordinary English / question words, not identifiers.
_ACRONYM_STOPWORDS = {"I", "A", "OK", "NOT", "AND", "THE", "FOR", "WHAT", "HOW", "WHY", "WHO", "WHEN", "WHERE"}

# "Supplier X", "Plant B", "Project A"... (a capitalised word + one letter).
_NAMED_ENTITY_RE = re.compile(r"\b([A-Z][a-z]{2,})\s+([A-Z])\b")
# Generic domain words that can legitimately precede a class label ("Class A",
# "Group B", "Type X"): these are corpus vocabulary, not external entities.
_GENERIC_ENTITY_HEADS = {
    "class", "classes", "group", "groups", "type", "types", "category", "categories",
    "tier", "tiers", "grade", "zone", "level", "levels", "phase", "stage", "point",
    "letter", "element", "component", "part", "section", "table", "figure", "annex",
    "appendix", "model", "option", "scenario", "step", "result", "results",
}


def _missing_identifiers(question: str, reference_chunks: list[dict]) -> list[str]:
    """Return identifier-like tokens of the question absent from the corpus.

    Only identifier-shaped tokens are checked:

    * all-caps acronyms / codes (``ERP``, ``SKU``) and alphanumeric codes
      (``SKU-123``);
    * named entities made of a capitalised word followed by one capital letter
      (``Supplier X``, ``Plant B``) - generic domain labels such as
      ``Class A`` are ignored.

    Ordinary capitalised words and enumerations of single letters
    ("X, Y and Z") are ignored, which avoids false abstentions.
    """
    context = " ".join(chunk.get("text", "") for chunk in reference_chunks).lower()
    missing: list[str] = []

    def flag(candidate: str) -> None:
        lowered = candidate.lower()
        pattern = r"\b" + r"\s+".join(re.escape(part) for part in lowered.split()) + r"\b"
        if not re.search(pattern, context) and candidate not in missing:
            missing.append(candidate)

    for token in re.findall(r"[A-Za-z0-9][A-Za-z0-9&'\-]*", question or ""):
        if re.fullmatch(r"[A-Z]{2,6}", token) and token not in _ACRONYM_STOPWORDS:
            flag(token)
        elif re.search(r"\d", token) and re.search(r"[A-Za-z]", token) and len(token) >= 3:
            flag(token)

    for match in _NAMED_ENTITY_RE.finditer(question or ""):
        head, letter = match.group(1), match.group(2)
        if head.lower() in _GENERIC_ENTITY_HEADS:
            continue
        flag(f"{head} {letter}")
    return missing


def check_abstention_guard(
    question: str,
    retrieved_chunks: list[dict],
    reference_chunks: list[dict] | None = None,
) -> str | None:
    """Return an abstention reason when the question cannot be grounded.

    Two guards are applied before any answer is generated (both backends):

    * ``live_data_request`` - the question asks for live / transactional data
      (prices, stock counts in "our ERP", real-time values...) that a static
      document corpus can never contain.
    * ``missing_identifiers`` - the question names an acronym, code or named
      entity (``Supplier X``...) that never appears in the corpus, so the
      documents cannot be about it. When ``reference_chunks`` is given (the
      whole indexed corpus) identifiers are checked against it; otherwise the
      retrieved chunks are used.
    """
    for pattern in _LIVE_DATA_PATTERNS:
        if re.search(pattern, question or "", re.IGNORECASE):
            return "live_data_request"
    missing = _missing_identifiers(question, reference_chunks or retrieved_chunks)
    if missing:
        return "missing_identifiers:" + ",".join(missing)
    return None


def _call_groq(
    messages: list[dict],
    llm_model: str | None = None,
    api_key: str | None = None,
    temperature: float = config.GROQ_TEMPERATURE,
) -> tuple[str, str]:
    """Call the Groq Chat Completions API; returns ``(answer_text, model_used)``."""
    from groq import Groq

    client = Groq(api_key=api_key or os.getenv("GROQ_API_KEY"), timeout=config.GROQ_TIMEOUT_SECONDS)
    configured = llm_model or config.GROQ_MODEL
    candidates = [configured] + [m for m in config.GROQ_FALLBACK_MODELS if m != configured]

    last_error: Exception | None = None
    for candidate in candidates:
        try:
            response = client.chat.completions.create(
                model=candidate,
                messages=messages,
                temperature=temperature,
                max_tokens=700,
            )
            text = (response.choices[0].message.content or "").strip()
            return text, candidate
        except Exception as exc:  # noqa: BLE001 - inspected below
            last_error = exc
            message = str(exc).lower()
            model_problem = any(
                token in message
                for token in (
                    "decommissioned",
                    "does not exist",
                    "not found",
                    "invalid model",
                    "model_not_found",
                    "not supported",
                    "no longer available",
                )
            )
            if model_problem and candidate != candidates[-1]:
                logger.warning("Groq model %s unavailable (%s); trying next candidate.", candidate, exc)
                continue
            raise
    raise last_error if last_error else RuntimeError("No Groq model could be called")


# ---------------------------------------------------------------------------
# Offline extractive fallback
# ---------------------------------------------------------------------------

_STOPWORDS = set(
    """
    a an the is are was were be been being am of in on for to and or with by from as at that this these
    those it its their our your my we you they he she i what which who whom whose how when where why do
    does did done can could should would may might will shall have has had not no nor but if then than so
    such into over under about between within without across per using used use also more most less least
    other others any some each every all both few many much very just only same own too s t don now
    """.split()
)

_ABBREVIATIONS = (
    "e.g.", "i.e.", "et al.", "vs.", "Fig.", "Figs.", "No.", "Eq.", "Eqs.", "p.", "pp.", "cf.", "U.S.",
    "approx.", "etc.", "al.",
)

# In a "Where: • d: Daily demand • L: Lead time ..." list, the last bullet is
# sometimes glued (by PDF extraction) to the next paragraph ("SS: Security
# stock Applying this technique..."). This regex finds where a bullet definition
# ends and running prose starts.
_LIST_TAIL_RE = re.compile(r"(•\s*[A-Za-z][A-Za-z0-9_]{0,5}:\s*(?:[A-Za-z]+\s+){1,5}?)(?=[A-Z][a-z]+\s)")

# Title-Case section headings glued to the first sentence of a paragraph
# ("Class-Based Inventory Policy Parameters (Q, R, Safety Stock) The second
# set of evidence ...").
_HEADING_PREFIX_RE = re.compile(
    r"^(?:(?:[A-Z][A-Za-z0-9]*(?:[–\-][A-Z][A-Za-z0-9]*)*|[A-Z]{2,}[A-Z0-9–\-]*|\([^)]*\)|&)\s+){2,}"
    r"(?=(?:The|This|These|Those|It|In|A|An|We|Figure|Table)\b)"
)

_REFERENCE_MARKERS = ("doi.org", "http://", "https://", "arxiv:", "isbn", "issn", "©")

# Sentences that only point to a figure/table ("Figure 3 shows ...") are poor
# standalone evidence: they describe a graphic the reader cannot see.
_FIGURE_TABLE_START_RE = re.compile(r"^(?:figure|fig\.?|table|tab\.?)\s*\d+\b", re.IGNORECASE)


def _content_tokens(text: str) -> list[str]:
    """Lower-case content words (stopwords and single letters removed)."""
    return [
        word
        for word in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", (text or "").lower())
        if word not in _STOPWORDS and len(word) > 1
    ]


def _build_idf(corpus_chunks: list[dict]) -> dict[str, float]:
    """Smoothed IDF weights of the vocabulary of the indexed chunks."""
    n_chunks = max(len(corpus_chunks), 1)
    document_frequency: Counter[str] = Counter()
    for chunk in corpus_chunks:
        document_frequency.update(set(_content_tokens(chunk.get("text", ""))))
    return {
        word: math.log((n_chunks + 1) / (count + 1)) + 1.0
        for word, count in document_frequency.items()
    }


def _idf(word: str, idf_table: dict[str, float], default: float) -> float:
    return idf_table.get(word, default)


def _token_hit(term: str, unit_tokens: set[str]) -> bool:
    """Morphology-tolerant match: exact, shared 5-letter stem or plural."""
    if term in unit_tokens:
        return True
    stem = term[:5] if len(term) >= 6 else term
    for token in unit_tokens:
        if len(term) >= 5 and token.startswith(stem):
            return True
        if len(token) >= 5 and term.startswith(token[:5]):
            return True
    return False


def _split_into_units(text: str) -> list[str]:
    """Split a cleaned passage into sentence-like candidate units."""
    protected = text or ""
    for abbreviation in _ABBREVIATIONS:
        protected = protected.replace(abbreviation, abbreviation.replace(".", "\u0001"))
    pieces = re.split(
        r"(?<=[.!?])\s+(?=[A-Z0-9(\[])|(?<=[.!?])\s+(?=[a-z]\.\s)",
        protected,
    )
    rough_units = [" ".join(piece.replace("\u0001", ".").split()).strip(" -–—;:,•") for piece in pieces]

    # Separate a formula definition list from the prose glued to its last bullet.
    units: list[str] = []
    for unit in rough_units:
        if "Where:" in unit:
            match = _LIST_TAIL_RE.search(unit)
            if match:
                units.append(unit[: match.end()].strip())
                units.append(unit[match.end() :].strip())
                continue
        units.append(unit)

    # Merge a lone variable ("d.") with the formula that follows it, and strip
    # a trailing chunk-boundary artefact ("... safety stock. d").
    merged: list[str] = []
    index = 0
    while index < len(units):
        unit = units[index]
        if re.fullmatch(r"[a-z]\.", unit) and index + 1 < len(units):
            merged.append(f"{unit} {units[index + 1]}")
            index += 2
            continue
        merged.append(unit)
        index += 1
    cleaned: list[str] = []
    for unit in merged:
        unit = re.sub(r"(?<=[.!?])\s+[a-z]$", "", unit).strip()
        unit = _HEADING_PREFIX_RE.sub("", unit).strip()
        cleaned.append(unit)
    return cleaned


def _good_unit(unit: str) -> bool:
    """Keep only complete, readable sentences (drop headings, tables, refs)."""
    if len(unit) < 35 or len(unit) > 620:
        return False
    if len(unit.split()) < 6:
        return False
    lowered = unit.lower()
    if any(marker in lowered for marker in _REFERENCE_MARKERS):
        return False
    if _FIGURE_TABLE_START_RE.match(unit):
        return False
    if sum(ch.isalpha() for ch in unit) / max(len(unit), 1) < 0.55:
        return False
    return True


def _display_unit(unit: str) -> str:
    """Tidy a quoted unit for display (bullets -> ';', equation numbers removed)."""
    text = re.sub(r"\s+Where:\s*•\s*", " where: ", unit)
    text = re.sub(r"\s*•\s*", "; ", text)
    text = re.sub(r"\s*\(\d{1,2}\)\s*(?=where\b)", " ", text)
    text = re.sub(r"\s*\(\d{1,2}\)\s*$", "", text)
    text = re.sub(r"\s*;\s*$", "", text)
    text = re.sub(r"\s+", " ", text).strip(" ;,")
    return text


def _extractive_answer(
    question: str,
    retrieved_chunks: list[dict],
    embedding_model=None,
    model_name: str = config.EMBEDDING_MODEL,
    corpus_chunks: list[dict] | None = None,
) -> dict:
    """Answer without an LLM by quoting the best-matching retrieved sentences.

    Scoring of a sentence unit ``u``::

        score(u) = 0.55 * cos(u, rewritten_query) + 0.15 * cos(u, question)
                 + 0.30 * idf_weighted_lexical_overlap(u, rewritten_query)

    For each retrieved chunk only its best unit is kept; the representatives
    are then sorted by score and the top ones (max ``EXTRACTIVE_MAX_SENTENCES``,
    score >= max(EXTRACTIVE_MIN_SCORE, EXTRACTIVE_RELATIVE_CUTOFF * best)) are
    quoted verbatim with their ``[filename, p. X]`` citation.
    """
    embedding_model = embedding_model or get_embedding_model(model_name)
    search_query = rewrite_query(question)["rewritten"]
    corpus_chunks = corpus_chunks or retrieved_chunks
    idf_table = _build_idf(corpus_chunks)
    default_idf = math.log((len(corpus_chunks) + 1) / 1) + 1.0

    candidates: list[dict] = []
    for chunk in retrieved_chunks:
        for position, unit in enumerate(_split_into_units(chunk["text"])):
            if not _good_unit(unit):
                continue
            candidates.append(
                {
                    "unit": unit,
                    "position": position,
                    "chunk_id": chunk["chunk_id"],
                    "source": chunk["source"],
                    "page": int(chunk["page"]),
                    "chunk_rank": int(chunk["rank"]),
                    "chunk_score": float(chunk["score"]),
                }
            )
    if not candidates:
        return _abstain("extractive_no_candidate_sentence", mode="extractive")

    matrix = embedding_model.encode(
        [candidate["unit"] for candidate in candidates],
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    matrix = np.asarray(matrix, dtype=np.float32)
    question_vector = embed_query(question, model=embedding_model)[0]
    search_vector = embed_query(search_query, model=embedding_model)[0]
    similarities_question = matrix @ question_vector
    similarities_search = matrix @ search_vector

    query_terms = sorted(set(_content_tokens(search_query)))
    total_weight = sum(_idf(term, idf_table, default_idf) for term in query_terms) or 1.0

    for index, candidate in enumerate(candidates):
        unit_tokens = set(_content_tokens(candidate["unit"]))
        matched_weight = sum(
            _idf(term, idf_table, default_idf)
            for term in query_terms
            if _token_hit(term, unit_tokens)
        )
        sim_search = float(similarities_search[index])
        sim_question = float(similarities_question[index])
        lexical = matched_weight / total_weight
        candidate["sim_search"] = sim_search
        candidate["sim_question"] = sim_question
        candidate["lexical"] = lexical
        candidate["score"] = 0.55 * sim_search + 0.15 * sim_question + 0.30 * lexical

    # Keep the best unit of each retrieved chunk, then rank the representatives.
    best_per_chunk: dict[str, dict] = {}
    for candidate in candidates:
        current = best_per_chunk.get(candidate["chunk_id"])
        if current is None or candidate["score"] > current["score"]:
            best_per_chunk[candidate["chunk_id"]] = candidate
    ranked = sorted(best_per_chunk.values(), key=lambda c: c["score"], reverse=True)

    best = ranked[0]
    debug = {
        "search_query": search_query,
        "best_score": round(best["score"], 4),
        "best_sentence_similarity": round(best["sim_search"], 4),
        "best_sentence": best["unit"][:240],
    }
    if best["sim_search"] < config.EXTRACTIVE_MIN_SCORE:
        return _abstain("extractive_low_similarity", mode="extractive", debug=debug)
    if best["score"] < config.EXTRACTIVE_MIN_SCORE:
        return _abstain("extractive_low_score", mode="extractive", debug=debug)

    cutoff = max(config.EXTRACTIVE_MIN_SCORE, config.EXTRACTIVE_RELATIVE_CUTOFF * best["score"])
    selected = [candidate for candidate in ranked if candidate["score"] >= cutoff]
    selected = selected[: config.EXTRACTIVE_MAX_SENTENCES]
    if not selected:
        return _abstain("extractive_no_selected_sentence", mode="extractive", debug=debug)

    parts: list[str] = []
    sources: list[dict] = []
    for candidate in selected:
        sentence = _display_unit(candidate["unit"])
        if not sentence.endswith((".", "!", "?", ":", ";")):
            sentence += "."
        parts.append(f"{sentence} [{candidate['source']}, p. {candidate['page']}]")
        pair = {"source": candidate["source"], "page": candidate["page"]}
        if pair not in sources:
            sources.append(pair)

    debug["selected"] = [
        {
            "chunk_id": c["chunk_id"],
            "source": c["source"],
            "page": c["page"],
            "score": round(c["score"], 4),
            "sentence": c["unit"][:240],
        }
        for c in selected
    ]
    return {
        "answer": " ".join(parts),
        "sources": sources,
        "abstained": False,
        "mode": "extractive",
        "model": None,
        "reason": None,
        "debug": debug,
    }


# ---------------------------------------------------------------------------
# Step 8 - Answer generation
# ---------------------------------------------------------------------------


def generate_answer(
    question: str,
    retrieved_chunks: list[dict],
    force_extractive: bool | None = None,
    llm_model: str | None = None,
    api_key: str | None = None,
    embedding_model=None,
    corpus_chunks: list[dict] | None = None,
) -> dict:
    """Step 8 (Answer Generation): grounded answer + structured citations.

    Returns a dict with ``answer``, ``sources`` (list of ``{source, page}``),
    ``abstained``, ``mode`` and ``model``.

    Decision flow (identical for both backends):
      1. No chunk retrieved -> abstention.
      2. Abstention guard (:func:`check_abstention_guard`): live/transactional
         data request or identifier absent from the passages -> abstention
         without calling the LLM and without citing any source.
      3. Groq is used when ``GROQ_API_KEY`` is configured (unless
         ``force_extractive``); a refusal from the model is normalised to the
         canonical abstention sentence and returns no source.
      4. Without a key (or if Groq fails), the offline extractive fallback
         quotes the most relevant retrieved sentences, with the same citations
         and the same abstention rule.
    """
    if not retrieved_chunks:
        return _abstain("no_chunks_retrieved", mode="extractive")

    use_extractive = config.FORCE_EXTRACTIVE if force_extractive is None else force_extractive
    api_key = api_key if api_key is not None else os.getenv("GROQ_API_KEY")
    mode = "extractive" if (use_extractive or not api_key) else "groq"
    top_score = float(retrieved_chunks[0]["score"])

    guard_reason = check_abstention_guard(
        question, retrieved_chunks, reference_chunks=corpus_chunks or retrieved_chunks
    )
    if guard_reason:
        return _abstain(guard_reason, mode=mode, top_score=round(top_score, 4))

    if use_extractive or not api_key:
        if top_score < config.EXTRACTIVE_MIN_SCORE:
            return _abstain(
                "low_retrieval_similarity",
                mode="extractive",
                top_score=round(top_score, 4),
            )
        return _extractive_answer(
            question,
            retrieved_chunks,
            embedding_model=embedding_model,
            corpus_chunks=corpus_chunks,
        )

    # --- Groq path ---------------------------------------------------------
    if top_score < config.MIN_RETRIEVAL_SCORE:
        return _abstain("low_retrieval_similarity", mode="groq", top_score=round(top_score, 4))

    messages = build_prompt(question, retrieved_chunks)
    try:
        raw_answer, model_used = _call_groq(messages, llm_model=llm_model, api_key=api_key)
    except Exception as exc:  # noqa: BLE001 - network/auth/rate errors -> safe fallback
        logger.warning("Groq call failed (%s: %s). Falling back to extractive mode.", type(exc).__name__, exc)
        if top_score < config.EXTRACTIVE_MIN_SCORE:
            return _abstain("groq_error_low_similarity", mode="groq", top_score=round(top_score, 4))
        result = _extractive_answer(
            question,
            retrieved_chunks,
            embedding_model=embedding_model,
            corpus_chunks=corpus_chunks,
        )
        result["mode"] = "extractive_fallback"
        result["note"] = f"Groq call failed ({type(exc).__name__}); extractive fallback used."
        return result

    if not raw_answer or _looks_like_abstention(raw_answer):
        return _abstain("llm_abstained", mode="groq", model=model_used)

    sources, invalid = extract_citations(raw_answer, retrieved_chunks)
    return {
        "answer": raw_answer,
        "sources": sources,
        "abstained": False,
        "mode": "groq",
        "model": model_used,
        "reason": None,
        "invalid_citations": invalid,
    }


def answer_question(
    question: str,
    k: int = config.TOP_K,
    bundle: dict | None = None,
    embedding_model=None,
    force_extractive: bool | None = None,
    llm_model: str | None = None,
    api_key: str | None = None,
) -> dict:
    """Full RAG call: Step 6 (retrieval) -> Step 7 (prompt) -> Step 8 (answer).

    Returns ``{"question", "search_query", "query_rewritten", "answer",
    "sources", "abstained", "mode", "model", "reason", "retrieved"}``.
    Used by the Streamlit app and the diagnostics.
    """
    if bundle is None:
        from .index import build_or_load_vectorstore

        bundle = build_or_load_vectorstore(verbose=False)
    embedding_model = embedding_model or get_embedding_model(bundle["model_name"])

    rewrite = rewrite_query(question)
    retrieved = retrieve_top_k(question, k=k, bundle=bundle, embedding_model=embedding_model)
    result = generate_answer(
        question,
        retrieved,
        force_extractive=force_extractive,
        llm_model=llm_model,
        api_key=api_key,
        embedding_model=embedding_model,
        corpus_chunks=bundle["chunks"],
    )
    result["question"] = question
    result["search_query"] = rewrite["rewritten"]
    result["query_rewritten"] = rewrite["changed"]
    result["matched_concepts"] = rewrite["matched_concepts"]
    result["retrieved"] = retrieved
    return result


# ---------------------------------------------------------------------------
# CLI diagnostic
# ---------------------------------------------------------------------------


def _print_result(result: dict, show_prompt: bool = False) -> None:
    print(f"\nQUESTION: {result['question']}")
    if result.get("query_rewritten"):
        print(f"QUERY REWRITE (domain thesaurus): {result['search_query']}")
    print(f"\n--- STEP 6: TOP-{len(result['retrieved'])} RETRIEVED CHUNKS ---")
    for chunk in result["retrieved"]:
        preview = chunk["text"][:260] + ("..." if len(chunk["text"]) > 260 else "")
        print(
            f"#{chunk['rank']} score={chunk['score']:.4f} | {chunk['chunk_id']} | "
            f"{chunk['source']} p.{chunk['page']}"
        )
        print(f"    {preview}")
    if show_prompt:
        print("\n--- STEP 7: PROMPT SENT TO THE LLM ---")
        for message in build_prompt(result["question"], result["retrieved"]):
            print(f"[{message['role']}]\n{message['content']}\n")
    print(
        f"\n--- STEP 8: ANSWER ({result['mode']}"
        f"{', model=' + result['model'] if result.get('model') else ''}) ---"
    )
    print(result["answer"])
    print("SOURCES:", ", ".join(f"{s['source']} p.{s['page']}" for s in result["sources"]) or "(none)")
    if result.get("abstained"):
        print(f"ABSTAINED: yes (reason={result.get('reason')})")
    if result.get("invalid_citations"):
        print("IGNORED (non-retrieved) CITATIONS:", result["invalid_citations"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Steps 6-8: ask a question to the RAG pipeline.")
    parser.add_argument("question", nargs="?", default="What is the definition of a Reorder Point (ROP)?")
    parser.add_argument("--k", type=int, default=config.TOP_K)
    parser.add_argument("--show-prompt", action="store_true")
    parser.add_argument("--extractive", action="store_true", help="Force the offline extractive mode.")
    parser.add_argument("--json", action="store_true", help="Print the full result as JSON.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING)
    result = answer_question(args.question, k=args.k, force_extractive=True if args.extractive else None)
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        _print_result(result, show_prompt=args.show_prompt)


if __name__ == "__main__":
    main()
