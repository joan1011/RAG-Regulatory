"""
BM25 keyword search index using rank_bm25.BM25Okapi.

Design:
  - Tokenizes all chunk texts at build time; serializes with pickle.
  - Custom stopword list includes regulatory noise words ("shall", "pursuant", etc.)
    that appear in nearly every document and would dominate BM25 scores unhelpfully.
  - Index must be rebuilt whenever ChromaDB is updated (pipeline.py handles this).
  - At query time, returns (chunk_id, bm25_score) pairs for RRF fusion.
"""

import pickle
import re
import string
from pathlib import Path
from typing import Any

import numpy as np
from loguru import logger
from rank_bm25 import BM25Okapi

# Standard English stopwords + regulatory-document-specific noise words
STOPWORDS = frozenset({
    # Common English
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "is", "was", "are", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "must", "can", "its",
    "that", "this", "these", "those", "it", "he", "she", "they", "we",
    "not", "no", "nor", "so", "yet", "both", "either", "neither", "each",
    # Regulatory document noise (appear in almost every sentence)
    "shall", "pursuant", "thereof", "herein", "hereof", "whereas",
    "notwithstanding", "accordance", "subparagraph", "annex",
    "referred", "accordance", "accordance", "referred", "following",
    "accordance", "set", "out", "provide", "provided", "unless",
    "also", "under", "within", "without", "into", "such", "other",
    "where", "when", "which", "who", "any", "all", "more", "most",
    "above", "below", "including", "include", "includes",
})


class BM25Index:
    """Build and query a BM25 index over all ingested regulatory chunks."""

    def __init__(self, settings: dict[str, Any]):
        bm25_config = settings.get("bm25", {})
        self._index_path = Path(bm25_config.get("index_path", "data/bm25_index/index.pkl"))
        extra_stops = set(bm25_config.get("extra_stopwords", []))
        self._stopwords = STOPWORDS | extra_stops

        self._bm25: BM25Okapi | None = None
        self._chunk_ids: list[str] = []
        self._corpus_size: int = 0

    def build(self, chunks: list[dict]) -> None:
        """
        Build BM25 index from all stored chunks.

        Args:
            chunks: List of {"chunk_id": str, "text": str, ...} dicts from ChromaStore.get_all_chunks()
        """
        if not chunks:
            logger.warning("No chunks provided — BM25 index not built.")
            return

        logger.info(f"Building BM25 index over {len(chunks)} chunks...")

        self._chunk_ids = [c["chunk_id"] for c in chunks]
        tokenized_corpus = [self._tokenize(c["text"]) for c in chunks]
        self._bm25 = BM25Okapi(tokenized_corpus)
        self._corpus_size = len(chunks)

        # Persist to disk
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._index_path, "wb") as f:
            pickle.dump(
                {
                    "bm25": self._bm25,
                    "chunk_ids": self._chunk_ids,
                    "corpus_size": self._corpus_size,
                },
                f,
            )
        logger.success(f"BM25 index saved to {self._index_path} ({self._corpus_size} documents)")

    def load(self) -> bool:
        """Load a pre-built BM25 index from disk. Returns True if successful."""
        if not self._index_path.exists():
            logger.warning(f"BM25 index not found at {self._index_path}. Run ingestion first.")
            return False

        with open(self._index_path, "rb") as f:
            data = pickle.load(f)

        self._bm25 = data["bm25"]
        self._chunk_ids = data["chunk_ids"]
        self._corpus_size = data["corpus_size"]
        logger.info(f"BM25 index loaded: {self._corpus_size} documents")
        return True

    def search(self, query: str, top_k: int = 20) -> list[tuple[str, float]]:
        """
        Search BM25 index.

        Returns:
            List of (chunk_id, bm25_score) tuples sorted by score descending.
        """
        if self._bm25 is None:
            if not self.load():
                return []

        tokenized_query = self._tokenize(query)
        if not tokenized_query:
            return []

        scores = self._bm25.get_scores(tokenized_query)
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score > 0:  # Skip documents with zero BM25 score
                results.append((self._chunk_ids[idx], score))

        return results

    def _tokenize(self, text: str) -> list[str]:
        """Lowercase, remove punctuation, split on whitespace, remove stopwords."""
        # Remove punctuation
        text = text.lower()
        text = text.translate(str.maketrans("", "", string.punctuation))
        # Split and filter
        tokens = [
            t for t in text.split()
            if t and t not in self._stopwords and len(t) > 1
        ]
        return tokens

    @property
    def is_loaded(self) -> bool:
        return self._bm25 is not None
