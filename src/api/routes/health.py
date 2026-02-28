"""GET /health — system health check endpoint."""

from pathlib import Path

import yaml
from fastapi import APIRouter

from src.api.models.response import HealthResponse

router = APIRouter()


@router.get("/health", response_model=HealthResponse, summary="System health check")
async def health() -> HealthResponse:
    """Returns system health including ChromaDB chunk count and BM25 index status."""
    with open("config/settings.yaml") as f:
        settings = yaml.safe_load(f)

    chroma_count = 0
    try:
        from src.embeddings.chroma_store import ChromaStore
        chroma = ChromaStore(settings)
        stats = chroma.get_stats()
        chroma_count = stats["total_chunks"]
    except Exception:
        pass

    bm25_ready = Path(settings["bm25"]["index_path"]).exists()

    return HealthResponse(
        status="healthy" if chroma_count > 0 else "degraded — run ingestion",
        chroma_total_chunks=chroma_count,
        bm25_indexed=bm25_ready,
        version="1.0.0",
    )
