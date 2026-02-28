"""POST /query — main RAG query endpoint."""

import time

import yaml
from fastapi import APIRouter, HTTPException
from loguru import logger

from src.api.models.request import QueryRequest
from src.api.models.response import Citation, QueryResponse, ResponseMetadata
from src.pipeline.rag_graph import get_graph

router = APIRouter()


def load_settings():
    with open("config/settings.yaml") as f:
        return yaml.safe_load(f)


@router.post("/query", response_model=QueryResponse, summary="Ask a regulatory question")
async def query(request: QueryRequest) -> QueryResponse:
    """
    Submit a question about fintech regulatory documents.

    The system retrieves relevant passages using hybrid BM25 + semantic search,
    re-ranks them with a cross-encoder, generates a grounded answer with Claude,
    and enforces citation rules before returning.

    If the retrieved evidence is insufficient, `declined=true` is returned
    instead of a potentially hallucinated answer.
    """
    t_start = time.time()
    settings = load_settings()

    try:
        graph = get_graph()
    except Exception as e:
        logger.error(f"Failed to load RAG graph: {e}")
        raise HTTPException(status_code=503, detail="RAG pipeline not ready. Run ingestion first.")

    # Build initial state
    initial_state = {
        "question": request.question,
        "regulation_filter": request.regulation_filter,
        "top_k": request.top_k,
        "include_source_text": request.include_source_text,
        "prompt_version": request.prompt_version,
        "latency_ms": {},
    }

    try:
        result = graph.invoke(initial_state)
    except Exception as e:
        logger.error(f"RAG graph error: {e}")
        raise HTTPException(status_code=500, detail=f"Pipeline error: {str(e)}")

    total_latency = int((time.time() - t_start) * 1000)
    latency_breakdown = result.get("latency_ms", {})

    # Build citation objects
    citations = [Citation(**c) for c in result.get("citations", [])]

    metadata = ResponseMetadata(
        total_latency_ms=total_latency,
        retrieval_latency_ms=latency_breakdown.get("retrieval_ms"),
        rerank_latency_ms=latency_breakdown.get("rerank_ms"),
        generation_latency_ms=latency_breakdown.get("generation_ms"),
        chunks_retrieved=len(result.get("retrieved_chunks", [])),
        chunks_after_rerank=len(result.get("reranked_chunks", [])),
        prompt_version=result.get("prompt_version_used", "v1"),
        llm_model=settings["llm"]["model"],
        embedding_model=settings["embeddings"]["model"],
    )

    return QueryResponse(
        question=request.question,
        answer=result.get("final_answer") or None,
        declined=result.get("declined", False),
        decline_reason=result.get("decline_reason") or None,
        citations=citations,
        metadata=metadata,
    )
