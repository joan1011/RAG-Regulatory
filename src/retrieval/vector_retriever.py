"""Semantic vector retrieval against ChromaDB."""

from typing import Any

from src.embeddings.chroma_store import ChromaStore
from src.embeddings.encoder import Encoder


class VectorRetriever:
    """Performs semantic similarity search using embedded query vectors."""

    def __init__(self, chroma: ChromaStore, encoder: Encoder, settings: dict[str, Any]):
        self._chroma = chroma
        self._encoder = encoder
        self._top_k = settings.get("retrieval", {}).get("top_k_vector", 20)

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        regulation_filter: list[str] | None = None,
    ) -> list[dict]:
        """
        Retrieve top-k chunks semantically similar to the query.

        Args:
            query: User question or HyDE-expanded query.
            top_k: Override default top_k.
            regulation_filter: List of regulation names to filter on (e.g. ["Basel III"]).

        Returns:
            List of result dicts with: chunk_id, text, metadata, score, rank (1-indexed)
        """
        k = top_k or self._top_k
        query_embedding = self._encoder.encode_query(query)

        where_filter = None
        if regulation_filter:
            if len(regulation_filter) == 1:
                where_filter = {"regulation": {"$eq": regulation_filter[0]}}
            else:
                where_filter = {"regulation": {"$in": regulation_filter}}

        raw_results = self._chroma.query(
            query_embedding=query_embedding.tolist(),
            top_k=k,
            where=where_filter,
        )

        # Add rank to each result
        for rank, result in enumerate(raw_results, start=1):
            result["rank"] = rank
            result["retriever"] = "vector"

        return raw_results
