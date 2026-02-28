"""
Ingestion pipeline orchestrator.

Runs the full chain: download → parse → chunk → embed → store in ChromaDB + BM25.

Usage:
    python -m src.ingestion.pipeline --config config/document_sources.yaml
    python -m src.ingestion.pipeline --config config/document_sources.yaml --dry-run
    python -m src.ingestion.pipeline --config config/document_sources.yaml --source bis
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml
from loguru import logger

from src.ingestion.chunker import Chunk, DocumentChunker
from src.ingestion.downloader import DocumentDownloader
from src.ingestion.metadata_extractor import extract_document_metadata
from src.ingestion.pdf_parser import PDFParser
from src.ingestion.web_parser import WebParser

SETTINGS_PATH = "config/settings.yaml"
SOURCES_PATH = "config/document_sources.yaml"
PROCESSED_DIR = Path("data/processed")
RAW_DIR = Path("data/raw")


def load_settings() -> dict:
    with open(SETTINGS_PATH) as f:
        return yaml.safe_load(f)


def load_sources() -> dict:
    with open(SOURCES_PATH) as f:
        return yaml.safe_load(f)


def run_ingestion(
    dry_run: bool = False,
    source_filter: str | None = None,
    skip_download: bool = False,
) -> dict:
    """
    Full ingestion pipeline.

    Returns:
        Summary dict with counts and stats.
    """
    settings = load_settings()
    sources_config = load_sources()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    summary = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "documents": [],
        "total_chunks": 0,
        "errors": [],
    }

    # ── Step 1: Download ──────────────────────────────────────────────────────
    if not skip_download:
        logger.info("Step 1/4: Downloading source documents...")
        downloader = DocumentDownloader(SOURCES_PATH)
        dl_summary = downloader.download_all(dry_run=dry_run, source_filter=source_filter)
        if dry_run:
            logger.info("Dry run complete — no files downloaded.")
            return summary
    else:
        logger.info("Step 1/4: Skipping download (--skip-download flag set)")

    # ── Step 2 & 3: Parse + Chunk ─────────────────────────────────────────────
    logger.info("Step 2-3/4: Parsing and chunking documents...")

    pdf_parser = PDFParser()
    web_parser = WebParser()
    chunker = DocumentChunker(settings)

    all_chunks: list[Chunk] = []

    for authority, docs in sources_config["sources"].items():
        if source_filter and authority != source_filter:
            continue

        for doc_meta in docs:
            source_id = doc_meta["id"]
            doc_type_str = doc_meta["type"]  # "pdf" or "html"
            authority_dir = RAW_DIR / authority

            # Locate the downloaded file
            if doc_type_str == "pdf":
                file_path = authority_dir / f"{source_id}.pdf"
            else:
                file_path = authority_dir / f"{source_id}.html"

            if not file_path.exists():
                logger.warning(f"[{source_id}] File not found: {file_path} — skipping")
                summary["errors"].append(f"{source_id}: file not found")
                continue

            try:
                # Parse
                if doc_type_str == "pdf":
                    parsed = pdf_parser.parse(file_path, source_id, doc_meta.get("name", source_id))
                else:
                    parsed = web_parser.parse(file_path, source_id, doc_meta.get("name", source_id))

                if parsed.is_scanned:
                    logger.warning(f"[{source_id}] Scanned document — skipping (no OCR)")
                    continue

                # Chunk
                chunks = chunker.chunk(parsed, doc_meta)
                all_chunks.extend(chunks)

                doc_summary = {
                    "source_id": source_id,
                    "name": doc_meta.get("name"),
                    "authority": doc_meta.get("authority"),
                    "regulation": doc_meta.get("regulation"),
                    "chunks_produced": len(chunks),
                    "pages_parsed": parsed.total_pages,
                    "parse_errors": len(parsed.parse_errors),
                }
                summary["documents"].append(doc_summary)
                summary["total_chunks"] += len(chunks)

                # Save processed chunks to JSON for inspection/debugging
                processed_path = PROCESSED_DIR / f"{source_id}_chunks.json"
                processed_data = [
                    {
                        "chunk_id": c.chunk_id,
                        "page_num": c.page_num,
                        "section_path": c.section_path,
                        "token_count": c.token_count,
                        "text": c.text[:300] + "..." if len(c.text) > 300 else c.text,
                    }
                    for c in chunks
                ]
                processed_path.write_text(json.dumps(processed_data, indent=2, ensure_ascii=False))

            except Exception as e:
                logger.error(f"[{source_id}] Pipeline error: {e}")
                summary["errors"].append(f"{source_id}: {e}")

    logger.info(f"Step 2-3 complete: {len(all_chunks)} total chunks from {len(summary['documents'])} documents")

    # ── Step 4: Embed and Store ───────────────────────────────────────────────
    logger.info("Step 4/4: Embedding chunks and storing in ChromaDB + BM25...")

    from src.embeddings.chroma_store import ChromaStore
    from src.embeddings.encoder import Encoder
    from src.embeddings.bm25_index import BM25Index

    encoder = Encoder(settings)
    chroma = ChromaStore(settings)
    bm25 = BM25Index(settings)

    # Batch embed and store
    chroma.upsert_chunks(all_chunks, encoder)

    # Rebuild BM25 index with all current chunks
    # (we rebuild from all chunks in ChromaDB to keep BM25 in sync)
    all_stored_chunks = chroma.get_all_chunks()
    bm25.build(all_stored_chunks)

    summary["finished_at"] = datetime.now(timezone.utc).isoformat()
    logger.success(
        f"\nIngestion complete! {summary['total_chunks']} chunks stored. "
        f"ChromaDB collection: {settings['chromadb']['collection_name']}"
    )

    # Save ingestion summary
    summary_path = PROCESSED_DIR / "ingestion_log.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    logger.info(f"Summary saved to {summary_path}")

    return summary


def main():
    parser = argparse.ArgumentParser(description="FinReg RAG ingestion pipeline")
    parser.add_argument("--config", default=SOURCES_PATH, help="Path to document_sources.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Log actions without downloading")
    parser.add_argument("--source", help="Only ingest this authority (e.g. 'bis', 'bafin')")
    parser.add_argument("--skip-download", action="store_true", help="Skip download, only parse/chunk/embed")
    args = parser.parse_args()

    run_ingestion(
        dry_run=args.dry_run,
        source_filter=args.source,
        skip_download=args.skip_download,
    )


if __name__ == "__main__":
    main()
