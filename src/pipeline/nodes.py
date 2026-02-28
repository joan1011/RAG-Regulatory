"""
LangGraph node functions for the RAG pipeline.

Each function takes RAGState and returns a partial dict to merge back into state.
Nodes are stateless — all dependencies injected at graph build time via closures.

Graph flow:
  expand_query → retrieve → rerank → build_context → generate
              → enforce_citation → [format_response | decline_response]
"""

import time
from typing import Any, Callable

from loguru import logger

from src.generation.answer_generator import AnswerGenerator
from src.generation.citation_enforcer import CitationEnforcer
from src.generation.llm_client import LLMClient
from src.generation.prompt_loader import PromptLoader
from src.pipeline.state import RAGState
from src.retrieval.context_builder import build_context, build_source_citations
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.reranker import CrossEncoderReranker


def make_expand_query_node(
    llm_client: LLMClient,
    prompt_loader: PromptLoader,
    settings: dict[str, Any],
) -> Callable:
    """
    HyDE query expansion node.
    Generates a hypothetical regulatory passage to improve embedding retrieval quality.
    HyDE works well for regulatory domains where precise terminology matters.
    """
    enabled = settings.get("retrieval", {}).get("hyde_enabled", True)

    def expand_query(state: RAGState) -> dict:
        if not enabled:
            return {"hyde_query": state["question"]}

        try:
            t0 = time.time()
            hyde_prompt = prompt_loader.format(
                "query_expansion",
                version=state.get("prompt_version"),
                question=state["question"],
            )
            hyde_passage = llm_client.complete(hyde_prompt)
            latency = int((time.time() - t0) * 1000)
            logger.debug(f"  HyDE expansion: {len(hyde_passage)} chars in {latency}ms")
            return {
                "hyde_query": hyde_passage,
                "latency_ms": {**(state.get("latency_ms") or {}), "hyde_ms": latency},
            }
        except Exception as e:
            logger.warning(f"  HyDE expansion failed ({e}), using original query")
            return {"hyde_query": state["question"]}

    return expand_query


def make_retrieve_node(hybrid_retriever: HybridRetriever) -> Callable:
    """Hybrid BM25 + vector retrieval with RRF fusion."""

    def retrieve(state: RAGState) -> dict:
        t0 = time.time()
        query = state.get("hyde_query") or state["question"]
        regulation_filter = state.get("regulation_filter")

        chunks = hybrid_retriever.retrieve(query, regulation_filter=regulation_filter)
        latency = int((time.time() - t0) * 1000)

        logger.debug(f"  Retrieved {len(chunks)} chunks in {latency}ms")
        return {
            "retrieved_chunks": chunks,
            "latency_ms": {**(state.get("latency_ms") or {}), "retrieval_ms": latency},
        }

    return retrieve


def make_rerank_node(reranker: CrossEncoderReranker) -> Callable:
    """Cross-encoder re-ranking of retrieved chunks."""

    def rerank(state: RAGState) -> dict:
        t0 = time.time()
        chunks = state.get("retrieved_chunks", [])
        question = state["question"]  # Use original question for re-ranking (not HyDE)
        top_k = state.get("top_k")

        reranked = reranker.rerank(question, chunks, top_k=top_k)
        latency = int((time.time() - t0) * 1000)

        logger.debug(f"  Re-ranked {len(chunks)} → {len(reranked)} chunks in {latency}ms")
        return {
            "reranked_chunks": reranked,
            "latency_ms": {**(state.get("latency_ms") or {}), "rerank_ms": latency},
        }

    return rerank


def make_build_context_node() -> Callable:
    """Formats re-ranked chunks into the LLM context window string."""

    def build_context_node(state: RAGState) -> dict:
        chunks = state.get("reranked_chunks", [])
        context_str = build_context(chunks)
        return {"context_window": context_str}

    return build_context_node


def make_generate_node(answer_generator: AnswerGenerator) -> Callable:
    """Calls LLM to generate a grounded answer from the context."""

    def generate(state: RAGState) -> dict:
        t0 = time.time()
        question = state["question"]
        chunks = state.get("reranked_chunks", [])
        prompt_version = state.get("prompt_version")

        raw_answer, citation_result = answer_generator.generate(
            question=question,
            chunks=chunks,
            prompt_version=prompt_version,
        )
        latency = int((time.time() - t0) * 1000)

        return {
            "raw_answer": raw_answer or "",
            "citation_passed": citation_result.passed,
            "decline_reason": citation_result.decline_reason or "",
            "sources_used": citation_result.sources_used,
            "grounding_confidence": citation_result.grounding_confidence,
            "latency_ms": {**(state.get("latency_ms") or {}), "generation_ms": latency},
        }

    return generate


def make_format_response_node(settings: dict[str, Any]) -> Callable:
    """Formats the final successful response with structured citations."""

    def format_response(state: RAGState) -> dict:
        chunks = state.get("reranked_chunks", [])
        sources_used = state.get("sources_used", [])
        include_text = state.get("include_source_text", False)

        # Build citations — filter to only sources actually cited in the answer
        all_citations = build_source_citations(chunks)
        cited_citations = [
            c for c in all_citations
            if c["source_number"] in sources_used
        ] or all_citations  # fallback: include all if filter returns empty

        if not include_text:
            for c in cited_citations:
                c["chunk_text"] = ""

        return {
            "final_answer": state.get("raw_answer", ""),
            "citations": cited_citations,
            "declined": False,
            "prompt_version_used": state.get("prompt_version") or settings.get("prompts", {}).get("active_version", "v1"),
        }

    return format_response


def make_decline_response_node(settings: dict[str, Any]) -> Callable:
    """Returns a decline response when citation enforcement fails."""

    def decline_response(state: RAGState) -> dict:
        return {
            "final_answer": "",
            "citations": [],
            "declined": True,
            "decline_reason": state.get("decline_reason") or settings.get("citation", {}).get("decline_message", "Insufficient evidence."),
        }

    return decline_response
