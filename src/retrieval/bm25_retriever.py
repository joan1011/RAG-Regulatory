"""BM25 keyword retrieval using the pre-built BM25 index."""

from typing import Any

from src.embeddings.bm25_index import BM25Index
from src.embeddings.chroma_store import ChromaStore


class BM25Retriever:
    """
    Performs keyword-based BM25 retrieval.
    Fetches BM25 scores from the index, then loads full chunk text from ChromaDB.
    """

    def __init__(self, bm25: BM25Index, chroma: ChromaStore, settings: dict[str, Any]):
        self._bm25 = bm25
        self._chroma = chroma
        self._top_k = settings.get("retrieval", {}).get("top_k_bm25", 20)

    def retrieve(self, query: str, top_k: int | None = None) -> list[dict]:
        """
        Retrieve top-k chunks by BM25 keyword score.

        Returns:
            List of result dicts with: chunk_id, text, metadata, score, rank
        """
        k = top_k or self._top_k
        bm25_results = self._bm25.search(query, top_k=k)

        if not bm25_results:
            return []

        # Fetch full chunk text + metadata from ChromaDB by IDs
        chunk_ids = [r[0] for r in bm25_results]
        scores_by_id = {r[0]: r[1] for r in bm25_results}

        try:
            chroma_data = self._chroma.collection.get(
                ids=chunk_ids,
                include=["documents", "metadatas"],
            )
        except Exception:
            return []

        results = []
        for idx, (chunk_id, doc, meta) in enumerate(
            zip(chroma_data["ids"], chroma_data["documents"], chroma_data["metadatas"])
        ):
            results.append({
                "chunk_id": chunk_id,
                "text": doc,
                "metadata": meta,
                "score": scores_by_id.get(chunk_id, 0.0),
                "rank": idx + 1,
                "retriever": "bm25",
            })

        # Sort by BM25 score descending and re-rank
        results.sort(key=lambda x: x["score"], reverse=True)
        for rank, r in enumerate(results, start=1):
            r["rank"] = rank

        return results
