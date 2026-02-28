"""
RAGState TypedDict — shared state passed between all LangGraph nodes.

Every node reads from and writes to this state dict.
LangGraph merges node outputs back into the state automatically.
"""

from typing import TypedDict


class RAGState(TypedDict, total=False):
    # ── Input ─────────────────────────────────────────────────────────────────
    question: str                      # Original user question
    regulation_filter: list[str]       # Optional filter: ["Basel III", "PSD2"]
    top_k: int                         # Number of chunks to retrieve
    prompt_version: str                # Prompt version override (e.g. "v2")
    include_source_text: bool          # Whether to include chunk text in API response

    # ── Query expansion ───────────────────────────────────────────────────────
    hyde_query: str                    # HyDE-expanded query (used for retrieval)

    # ── Retrieval ─────────────────────────────────────────────────────────────
    retrieved_chunks: list[dict]       # Chunks from hybrid retriever (post-RRF)
    reranked_chunks: list[dict]        # Chunks after cross-encoder re-ranking

    # ── Generation ────────────────────────────────────────────────────────────
    context_window: str                # Formatted context string for the LLM prompt
    raw_answer: str                    # Raw LLM output (before citation check)
    citation_passed: bool              # True if citation enforcement passed
    decline_reason: str                # Reason for declining (if citation failed)
    sources_used: list[int]            # [Source N] numbers used in the answer
    grounding_confidence: float        # LLM-as-judge confidence score

    # ── Output ────────────────────────────────────────────────────────────────
    final_answer: str                  # Final answer text (None if declined)
    citations: list[dict]              # Structured citation objects for API response
    declined: bool                     # True if the system declined to answer

    # ── Metadata ──────────────────────────────────────────────────────────────
    latency_ms: dict[str, int]         # Per-stage latency: {retrieval, rerank, generation}
    prompt_version_used: str           # Actual prompt version used
    llm_model: str                     # LLM model name used
    embedding_model: str               # Embedding model name used
