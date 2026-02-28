"""GET /documents — list ingested source documents."""

import yaml
from fastapi import APIRouter

from src.api.models.response import DocumentInfo

router = APIRouter()


@router.get("/documents", response_model=list[DocumentInfo], summary="List ingested documents")
async def list_documents() -> list[DocumentInfo]:
    """Returns all source documents registered in document_sources.yaml with their chunk counts."""
    with open("config/settings.yaml") as f:
        settings = yaml.safe_load(f)
    with open("config/document_sources.yaml") as f:
        sources_config = yaml.safe_load(f)

    # Get per-source chunk counts from ChromaDB
    chunk_counts: dict[str, int] = {}
    try:
        from src.embeddings.chroma_store import ChromaStore
        chroma = ChromaStore(settings)
        all_chunks = chroma.get_all_chunks()
        for chunk in all_chunks:
            sid = chunk["metadata"].get("source_id", "")
            chunk_counts[sid] = chunk_counts.get(sid, 0) + 1
    except Exception:
        pass

    docs = []
    for authority, doc_list in sources_config["sources"].items():
        for doc in doc_list:
            docs.append(DocumentInfo(
                source_id=doc["id"],
                source_name=doc["name"],
                authority=doc["authority"],
                regulation=doc["regulation"],
                url=doc["url"],
                chunk_count=chunk_counts.get(doc["id"], 0),
            ))

    return docs
