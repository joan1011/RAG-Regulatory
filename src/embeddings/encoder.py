"""
Sentence embedding encoder wrapping sentence-transformers.

Model: BAAI/bge-large-en-v1.5 (1024-dim)
  - MTEB benchmark top performer for domain-specific retrieval
  - Superior to all-MiniLM-L6-v2 for regulatory/legal terminology
  - BGE models benefit from instruction prefix for query embeddings

Fallback: all-MiniLM-L6-v2 (384-dim, much faster, lower quality)
"""

from typing import Any

import numpy as np
from loguru import logger
from sentence_transformers import SentenceTransformer

# BGE models expect this prefix on query strings (not on document strings)
# This significantly improves retrieval quality for BGE models
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Encoder:
    """Encodes text into dense embedding vectors for semantic search."""

    def __init__(self, settings: dict[str, Any]):
        emb_config = settings.get("embeddings", {})
        model_name = emb_config.get("model", "BAAI/bge-large-en-v1.5")
        fallback_model = emb_config.get("fallback_model", "all-MiniLM-L6-v2")
        self._device = emb_config.get("device", "cpu")
        self._batch_size = emb_config.get("batch_size", 64)
        self._normalize = emb_config.get("normalize", True)
        self._model_name = model_name

        try:
            logger.info(f"Loading embedding model: {model_name}")
            self._model = SentenceTransformer(model_name, device=self._device)
            logger.success(f"  Embedding model loaded: {model_name} ({self.embedding_dim}-dim)")
        except Exception as e:
            logger.warning(f"  Failed to load {model_name}: {e}. Falling back to {fallback_model}")
            self._model = SentenceTransformer(fallback_model, device=self._device)
            self._model_name = fallback_model
            logger.success(f"  Fallback model loaded: {fallback_model} ({self.embedding_dim}-dim)")

        self._is_bge = "bge" in self._model_name.lower()

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def embedding_dim(self) -> int:
        return self._model.get_sentence_embedding_dimension()

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        """
        Encode document chunks (no instruction prefix).
        Returns: float32 ndarray of shape (len(texts), embedding_dim)
        """
        embeddings = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=self._normalize,
            show_progress_bar=len(texts) > 100,
        )
        return embeddings.astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """
        Encode a single query string.
        BGE models use an instruction prefix for queries (not for documents).
        Returns: float32 ndarray of shape (embedding_dim,)
        """
        if self._is_bge:
            query = BGE_QUERY_PREFIX + query

        embedding = self._model.encode(
            [query],
            normalize_embeddings=self._normalize,
        )
        return embedding[0].astype(np.float32)
