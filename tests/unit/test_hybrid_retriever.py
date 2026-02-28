"""Unit tests for the RRF fusion algorithm."""

import pytest
from src.retrieval.hybrid_retriever import HybridRetriever


SETTINGS = {
    "retrieval": {
        "top_k_vector": 5,
        "top_k_bm25": 5,
        "top_k_after_fusion": 5,
        "hybrid_fusion": "rrf",
        "rrf_k": 60,
        "bm25_weight": 0.4,
        "vector_weight": 0.6,
    }
}


def make_mock_results(ids_and_scores: list[tuple]) -> list[dict]:
    """Create mock retrieval results."""
    return [
        {
            "chunk_id": cid,
            "text": f"Text for {cid}",
            "metadata": {"source_name": cid, "authority": "BIS"},
            "score": score,
            "rank": rank + 1,
        }
        for rank, (cid, score) in enumerate(ids_and_scores)
    ]


class MockVectorRetriever:
    def __init__(self, results):
        self._results = results

    def retrieve(self, query, **kwargs):
        return self._results


class MockBM25Retriever:
    def __init__(self, results):
        self._results = results

    def retrieve(self, query, **kwargs):
        return self._results


def test_rrf_fusion_combines_results():
    vector_results = make_mock_results([("doc_a", 0.9), ("doc_b", 0.8), ("doc_c", 0.7)])
    bm25_results = make_mock_results([("doc_b", 10.0), ("doc_d", 8.0), ("doc_a", 6.0)])

    retriever = HybridRetriever(
        MockVectorRetriever(vector_results),
        MockBM25Retriever(bm25_results),
        SETTINGS,
    )
    results = retriever.retrieve("test query")

    ids = [r["chunk_id"] for r in results]
    # All 4 unique docs should appear in the fused results
    assert "doc_a" in ids
    assert "doc_b" in ids
    assert "doc_c" in ids
    assert "doc_d" in ids


def test_rrf_consistently_ranked_doc_wins():
    """A document ranked #1 by both retrievers should score highest."""
    vector_results = make_mock_results([("winner", 0.9), ("loser_a", 0.5)])
    bm25_results = make_mock_results([("winner", 15.0), ("loser_b", 5.0)])

    retriever = HybridRetriever(
        MockVectorRetriever(vector_results),
        MockBM25Retriever(bm25_results),
        SETTINGS,
    )
    results = retriever.retrieve("test query")
    assert results[0]["chunk_id"] == "winner"


def test_rrf_scores_are_positive():
    vector_results = make_mock_results([("a", 0.9), ("b", 0.7)])
    bm25_results = make_mock_results([("b", 10.0), ("c", 5.0)])

    retriever = HybridRetriever(
        MockVectorRetriever(vector_results),
        MockBM25Retriever(bm25_results),
        SETTINGS,
    )
    results = retriever.retrieve("test")
    for r in results:
        assert r["rrf_score"] > 0


def test_rrf_handles_empty_bm25():
    vector_results = make_mock_results([("a", 0.9), ("b", 0.7)])
    retriever = HybridRetriever(
        MockVectorRetriever(vector_results),
        MockBM25Retriever([]),
        SETTINGS,
    )
    results = retriever.retrieve("test")
    assert len(results) == 2  # Should still return vector results


def test_rrf_handles_empty_vector():
    bm25_results = make_mock_results([("a", 10.0), ("b", 5.0)])
    retriever = HybridRetriever(
        MockVectorRetriever([]),
        MockBM25Retriever(bm25_results),
        SETTINGS,
    )
    results = retriever.retrieve("test")
    assert len(results) == 2


def test_top_k_respected():
    vector_results = make_mock_results([(f"doc_{i}", 1.0 - i * 0.1) for i in range(10)])
    bm25_results = make_mock_results([(f"doc_{i}", 10.0 - i) for i in range(10)])

    settings = {**SETTINGS, "retrieval": {**SETTINGS["retrieval"], "top_k_after_fusion": 3}}
    retriever = HybridRetriever(
        MockVectorRetriever(vector_results),
        MockBM25Retriever(bm25_results),
        settings,
    )
    results = retriever.retrieve("test")
    assert len(results) <= 3
