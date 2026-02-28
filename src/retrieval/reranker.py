"""
Cross-encoder re-ranker.

Model: cross-encoder/ms-marco-MiniLM-L-6-v2
  - Takes (query, passage) pairs and outputs a relevance score
  - Far more accurate than bi-encoder cosine similarity for domain-specific text
  - Slower (O(n) inference) but batch-processable; ~200ms for 20 passages

Why this model over larger alternatives:
  - 6-layer MiniLM balances quality and latency for real-time API responses
  - ms-marco training data includes passage ranking, directly applicable to RAG
  - Cohere Rerank API is an alternative (no local GPU needed) — same interface
"""

from typing import Any

import numpy as np
from loguru import logger
from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    """Re-ranks hybrid retrieval results using a cross-encoder model."""

    def __init__(self, settings: dict[str, Any]):
        reranker_config = settings.get("reranker", {})
        model_name = reranker_config.get("model", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        self._max_length = reranker_config.get("max_length", 512)
        self._batch_size = reranker_config.get("batch_size", 16)
        self._enabled = reranker_config.get("enabled", True)
        self._top_k = settings.get("retrieval", {}).get("top_k_rerank", 5)

        if self._enabled:
            logger.info(f"Loading cross-encoder re-ranker: {model_name}")
            self._model = CrossEncoder(model_name, max_length=self._max_length)
            logger.success(f"  Re-ranker loaded: {model_name}")
        else:
            self._model = None
            logger.info("Re-ranker disabled in config")

    def rerank(self, query: str, chunks: list[dict], top_k: int | None = None) -> list[dict]:
        """
        Re-rank retrieved chunks using cross-encoder scores.

        Args:
            query: Original user question.
            chunks: List of chunk dicts from hybrid retriever (each has 'text', 'metadata', etc.)
            top_k: Number of chunks to return after re-ranking. Defaults to settings value.

        Returns:
            Top-k chunks sorted by cross-encoder score descending.
            Each dict gains 'rerank_score' field.
        """
        k = top_k or self._top_k

        if not chunks:
            return []

        if not self._enabled or self._model is None:
            # Passthrough: just return top-k by existing score
            return [dict(c, rerank_score=c.get("rrf_score", 0.0)) for c in chunks[:k]]

        # Build (query, passage) pairs for cross-encoder
        pairs = [(query, chunk["text"]) for chunk in chunks]

        scores = self._model.predict(pairs, batch_size=self._batch_size)

        # Attach scores and sort
        scored_chunks = []
        for chunk, score in zip(chunks, scores):
            enriched = dict(chunk)
            enriched["rerank_score"] = float(score)
            scored_chunks.append(enriched)

        scored_chunks.sort(key=lambda x: x["rerank_score"], reverse=True)

        logger.debug(
            f"Re-ranked {len(chunks)} → {k} chunks. "
            f"Top score: {scored_chunks[0]['rerank_score']:.3f} | "
            f"Bottom score: {scored_chunks[min(k-1, len(scored_chunks)-1)]['rerank_score']:.3f}"
        )

        return scored_chunks[:k]
