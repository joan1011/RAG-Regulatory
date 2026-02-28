"""
Hybrid retrieval: BM25 keyword search + vector semantic search, fused with RRF.

Reciprocal Rank Fusion (RRF) formula:
    rrf_score(doc) = Σ  1 / (k + rank_r(doc))   for each retriever r

Why RRF over weighted linear combination:
    BM25 and cosine similarity scores operate on completely different scales.
    RRF is rank-based and scale-invariant — no alpha weight tuning required.
    Documents that rank consistently across both retrievers win (reliable signal).

k=60 is literature-validated (Cormack et al., 2009).
"""

from typing import Any

from loguru import logger

from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.vector_retriever import VectorRetriever


class HybridRetriever:
    """Fuses BM25 and vector retrieval results using Reciprocal Rank Fusion."""

    def __init__(
        self,
        vector_retriever: VectorRetriever,
        bm25_retriever: BM25Retriever,
        settings: dict[str, Any],
    ):
        self._vector = vector_retriever
        self._bm25 = bm25_retriever

        retrieval_config = settings.get("retrieval", {})
        self._top_k_after_fusion = retrieval_config.get("top_k_after_fusion", 20)
        self._fusion_method = retrieval_config.get("hybrid_fusion", "rrf")
        self._rrf_k = retrieval_config.get("rrf_k", 60)
        self._bm25_weight = retrieval_config.get("bm25_weight", 0.4)
        self._vector_weight = retrieval_config.get("vector_weight", 0.6)

    def retrieve(
        self,
        query: str,
        regulation_filter: list[str] | None = None,
    ) -> list[dict]:
        """
        Run both retrievers and fuse results.

        Returns:
            Top N chunks after fusion, sorted by RRF score descending.
            Each dict includes: chunk_id, text, metadata, rrf_score, vector_rank, bm25_rank
        """
        # Run both retrievers in parallel (sequential in CPython — acceptable at these sizes)
        vector_results = self._vector.retrieve(query, regulation_filter=regulation_filter)
        bm25_results = self._bm25.retrieve(query)

        logger.debug(
            f"Hybrid retrieve: vector={len(vector_results)} results, bm25={len(bm25_results)} results"
        )

        if self._fusion_method == "rrf":
            fused = self._rrf_fusion(vector_results, bm25_results)
        else:
            fused = self._weighted_fusion(vector_results, bm25_results)

        return fused[: self._top_k_after_fusion]

    def _rrf_fusion(
        self, vector_results: list[dict], bm25_results: list[dict]
    ) -> list[dict]:
        """
        Reciprocal Rank Fusion.

        Algorithm:
        1. Build rank maps for each retriever: chunk_id → rank (1-indexed)
        2. For every unique chunk_id across both lists:
           rrf_score = 1/(k + vector_rank) + 1/(k + bm25_rank)
           (If chunk not in a list, that retriever contributes 0)
        3. Sort by rrf_score descending
        """
        k = self._rrf_k

        # Build chunk lookup by ID for text/metadata
        chunks_by_id: dict[str, dict] = {}
        vector_rank_by_id: dict[str, int] = {}
        bm25_rank_by_id: dict[str, int] = {}

        for result in vector_results:
            cid = result["chunk_id"]
            chunks_by_id[cid] = result
            vector_rank_by_id[cid] = result["rank"]

        for result in bm25_results:
            cid = result["chunk_id"]
            if cid not in chunks_by_id:
                chunks_by_id[cid] = result
            bm25_rank_by_id[cid] = result["rank"]

        # Compute RRF scores
        scored = []
        for chunk_id, chunk_data in chunks_by_id.items():
            vr = vector_rank_by_id.get(chunk_id)
            br = bm25_rank_by_id.get(chunk_id)

            rrf_score = 0.0
            if vr is not None:
                rrf_score += 1.0 / (k + vr)
            if br is not None:
                rrf_score += 1.0 / (k + br)

            enriched = dict(chunk_data)
            enriched["rrf_score"] = rrf_score
            enriched["vector_rank"] = vr
            enriched["bm25_rank"] = br
            enriched["retriever"] = "hybrid_rrf"
            scored.append(enriched)

        scored.sort(key=lambda x: x["rrf_score"], reverse=True)
        return scored

    def _weighted_fusion(
        self, vector_results: list[dict], bm25_results: list[dict]
    ) -> list[dict]:
        """
        Weighted linear combination of normalized scores.
        score = alpha * norm_vector + (1-alpha) * norm_bm25
        """
        chunks_by_id: dict[str, dict] = {}
        vector_scores: dict[str, float] = {}
        bm25_scores: dict[str, float] = {}

        for r in vector_results:
            chunks_by_id[r["chunk_id"]] = r
            vector_scores[r["chunk_id"]] = r.get("score", 0.0)

        for r in bm25_results:
            if r["chunk_id"] not in chunks_by_id:
                chunks_by_id[r["chunk_id"]] = r
            bm25_scores[r["chunk_id"]] = r.get("score", 0.0)

        # Min-max normalize within each retriever
        def normalize(score_dict: dict[str, float]) -> dict[str, float]:
            if not score_dict:
                return {}
            vals = list(score_dict.values())
            min_v, max_v = min(vals), max(vals)
            if max_v == min_v:
                return {k: 1.0 for k in score_dict}
            return {k: (v - min_v) / (max_v - min_v) for k, v in score_dict.items()}

        norm_vector = normalize(vector_scores)
        norm_bm25 = normalize(bm25_scores)

        scored = []
        for chunk_id, chunk_data in chunks_by_id.items():
            combined = (
                self._vector_weight * norm_vector.get(chunk_id, 0.0)
                + self._bm25_weight * norm_bm25.get(chunk_id, 0.0)
            )
            enriched = dict(chunk_data)
            enriched["rrf_score"] = combined
            enriched["retriever"] = "hybrid_weighted"
            scored.append(enriched)

        scored.sort(key=lambda x: x["rrf_score"], reverse=True)
        return scored
