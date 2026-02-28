"""
ChromaDB vector store interface.

Collection schema:
  Name: "finreg_documents" (configurable)
  Distance: cosine
  IDs: chunk_id (e.g. "bis_d424_p0012_c0003")
  Documents: raw chunk text (stored for BM25 fallback retrieval)
  Metadatas: all Chunk fields except text (source, page, section, regulation, etc.)
  Embeddings: float32 vectors from Encoder

Upsert semantics: re-ingesting the same chunk_id updates rather than duplicates.
"""

from dataclasses import asdict
from typing import Any

import chromadb
from chromadb.config import Settings
from loguru import logger
from tqdm import tqdm

from src.ingestion.chunker import Chunk


class ChromaStore:
    """CRUD interface for the finreg ChromaDB collection."""

    def __init__(self, settings: dict[str, Any]):
        chroma_config = settings.get("chromadb", {})
        persist_dir = chroma_config.get("persist_directory", "./data/chroma_db")
        self._collection_name = chroma_config.get("collection_name", "finreg_documents")
        distance_fn = chroma_config.get("distance_function", "cosine")

        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )

        self._collection = self._client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": distance_fn},
        )
        logger.info(
            f"ChromaDB ready: collection='{self._collection_name}', "
            f"distance='{distance_fn}', docs={self._collection.count()}"
        )

    @property
    def collection(self):
        return self._collection

    def upsert_chunks(self, chunks: list[Chunk], encoder) -> None:
        """
        Embed and upsert chunks into ChromaDB.
        Processes in batches of 500 to stay within memory limits for large corpora.
        """
        if not chunks:
            logger.warning("No chunks to upsert.")
            return

        batch_size = 500
        total_upserted = 0

        for i in tqdm(range(0, len(chunks), batch_size), desc="Embedding + storing"):
            batch = chunks[i : i + batch_size]
            texts = [c.text for c in batch]

            embeddings = encoder.encode_documents(texts)

            ids = [c.chunk_id for c in batch]
            metadatas = [self._chunk_to_metadata(c, encoder.model_name) for c in batch]

            self._collection.upsert(
                ids=ids,
                embeddings=embeddings.tolist(),
                documents=texts,
                metadatas=metadatas,
            )
            total_upserted += len(batch)

        logger.success(f"Upserted {total_upserted} chunks. Total in collection: {self._collection.count()}")

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 20,
        where: dict | None = None,
    ) -> list[dict]:
        """
        Semantic search against ChromaDB.

        Returns:
            List of result dicts with keys: chunk_id, text, metadata, distance
        """
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self._collection.count()),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        output = []
        if results["ids"] and results["ids"][0]:
            for chunk_id, doc, meta, dist in zip(
                results["ids"][0],
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                output.append({
                    "chunk_id": chunk_id,
                    "text": doc,
                    "metadata": meta,
                    "distance": dist,
                    "score": 1.0 - dist,  # Convert cosine distance to similarity
                })
        return output

    def get_all_chunks(self) -> list[dict]:
        """
        Retrieve all chunks from ChromaDB (used to rebuild BM25 index).
        Returns: list of {"chunk_id": str, "text": str, "metadata": dict}
        """
        count = self._collection.count()
        if count == 0:
            return []

        logger.info(f"Fetching all {count} chunks for BM25 index rebuild...")
        # ChromaDB limits get() to 100 by default — paginate
        all_results = []
        batch_size = 1000
        offset = 0

        while offset < count:
            batch = self._collection.get(
                limit=batch_size,
                offset=offset,
                include=["documents", "metadatas"],
            )
            for chunk_id, doc, meta in zip(
                batch["ids"], batch["documents"], batch["metadatas"]
            ):
                all_results.append({
                    "chunk_id": chunk_id,
                    "text": doc,
                    "metadata": meta,
                })
            offset += batch_size

        logger.info(f"Retrieved {len(all_results)} chunks from ChromaDB")
        return all_results

    def get_stats(self) -> dict:
        """Return collection statistics."""
        count = self._collection.count()
        return {
            "collection_name": self._collection_name,
            "total_chunks": count,
        }

    @staticmethod
    def _chunk_to_metadata(chunk: Chunk, model_name: str) -> dict:
        """
        Convert Chunk to ChromaDB metadata dict.
        ChromaDB metadata values must be str, int, float, or bool.
        """
        return {
            "source_id": chunk.source_id,
            "source_name": chunk.source_name,
            "url": chunk.url,
            "authority": chunk.authority,
            "regulation": chunk.regulation,
            "doc_type": chunk.doc_type,
            "page_num": chunk.page_num,
            "section_path": chunk.section_path,
            "chunk_index": chunk.chunk_index,
            "token_count": chunk.token_count,
            "char_count": chunk.char_count,
            "ingestion_timestamp": chunk.ingestion_timestamp,
            "embedding_model": model_name,
        }
