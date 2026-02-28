"""
Document-type-aware chunking with three strategies.

Strategy selection is driven by doc_type from document_sources.yaml:
  "pdf_regulatory"  → semantic_section: split at Article/Chapter boundaries first
  "html_legal"      → html_aware: same logic, sections already pre-split by web_parser
  "financial_report" → recursive: LangChain RecursiveCharacterTextSplitter

All strategies:
  - Target 700 tokens with 100 token overlap (configurable in settings.yaml)
  - Use tiktoken cl100k_base for accurate token counting
  - Never produce chunks below MIN_CHUNK_TOKENS
  - Attach full metadata to every chunk (source_id, page_num, section_path, etc.)
"""

import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter
from loguru import logger

from src.ingestion.pdf_parser import ParsedDocument, ParsedPage

# Default tokenizer — same family as GPT-4/Claude tokenizers
TOKENIZER = tiktoken.get_encoding("cl100k_base")

MIN_CHUNK_TOKENS = 50


@dataclass
class Chunk:
    chunk_id: str
    source_id: str
    source_name: str
    url: str
    authority: str
    regulation: str
    doc_type: str
    page_num: int
    section_path: str
    chunk_index: int        # 0-indexed within the document
    text: str
    token_count: int
    char_count: int
    ingestion_timestamp: str
    embedding_model: str = ""  # filled in by encoder after embedding


def count_tokens(text: str) -> int:
    return len(TOKENIZER.encode(text))


class DocumentChunker:
    """Converts ParsedDocument pages into Chunk objects using strategy per doc_type."""

    def __init__(self, settings: dict[str, Any]):
        self._settings = settings
        self._chunking_config = settings.get("chunking", {})

    def chunk(
        self,
        parsed_doc: ParsedDocument,
        doc_metadata: dict[str, Any],
    ) -> list[Chunk]:
        """
        Chunk a parsed document into Chunk objects.

        Args:
            parsed_doc: Output from PDFParser or WebParser.
            doc_metadata: Entry from document_sources.yaml (url, authority, regulation, doc_type…)

        Returns:
            List of Chunk objects ready for embedding.
        """
        doc_type = doc_metadata.get("doc_type", "pdf_regulatory")
        strategy_config = self._chunking_config.get("strategies_by_doc_type", {}).get(
            doc_type,
            {"strategy": "recursive", "chunk_size": 700, "overlap": 100},
        )
        strategy = strategy_config["strategy"]
        chunk_size = strategy_config["chunk_size"]
        overlap = strategy_config["overlap"]

        logger.info(
            f"[{parsed_doc.source_id}] Chunking {len(parsed_doc.pages)} pages "
            f"with strategy='{strategy}', size={chunk_size}, overlap={overlap}"
        )

        all_chunks: list[Chunk] = []
        chunk_index = 0
        now = datetime.now(timezone.utc).isoformat()

        for page in parsed_doc.pages:
            if not page.has_text_layer:
                continue

            page_text = self._merge_page_content(page)
            if count_tokens(page_text) < MIN_CHUNK_TOKENS:
                continue

            if strategy == "semantic_section":
                segments = self._semantic_section_split(page_text, chunk_size, overlap)
            elif strategy == "html_aware":
                # HTML sections are already article-aligned — just recursively split if oversized
                segments = self._recursive_split(page_text, chunk_size, overlap)
            else:  # "recursive"
                segments = self._recursive_split(page_text, chunk_size, overlap)

            for seg_text in segments:
                seg_text = seg_text.strip()
                token_count = count_tokens(seg_text)
                if token_count < MIN_CHUNK_TOKENS:
                    continue

                chunk_id = f"{parsed_doc.source_id}_p{page.page_num:04d}_c{chunk_index:04d}"
                all_chunks.append(
                    Chunk(
                        chunk_id=chunk_id,
                        source_id=parsed_doc.source_id,
                        source_name=parsed_doc.source_name,
                        url=doc_metadata.get("url", ""),
                        authority=doc_metadata.get("authority", ""),
                        regulation=doc_metadata.get("regulation", ""),
                        doc_type=doc_type,
                        page_num=page.page_num,
                        section_path=page.section_path,
                        chunk_index=chunk_index,
                        text=seg_text,
                        token_count=token_count,
                        char_count=len(seg_text),
                        ingestion_timestamp=now,
                    )
                )
                chunk_index += 1

        logger.success(f"  [{parsed_doc.source_id}] Produced {len(all_chunks)} chunks")
        return all_chunks

    def _merge_page_content(self, page: ParsedPage) -> str:
        """Combine page text and table content into a single string."""
        parts = [page.text]
        parts.extend(page.tables)
        return "\n\n".join(p for p in parts if p.strip())

    def _semantic_section_split(self, text: str, chunk_size: int, overlap: int) -> list[str]:
        """
        Prefer splitting at regulatory section/article boundaries.
        Falls back to recursive splitting within sections that exceed chunk_size.

        Boundary markers (in priority order):
          - Article N / Chapter N / Section N headings
          - Double newlines (paragraph boundaries)
          - Single newlines
          - Sentence boundaries
        """
        # Split at regulatory boundaries first
        boundary_pattern = re.compile(
            r"(?=\n(?:Article|Chapter|Section|Part|Annex|Title)\s+[\dIVX])",
            re.IGNORECASE,
        )
        coarse_sections = boundary_pattern.split(text)

        segments = []
        for section in coarse_sections:
            section = section.strip()
            if not section:
                continue
            if count_tokens(section) <= chunk_size:
                segments.append(section)
            else:
                # Section too large — recursively split
                sub_segments = self._recursive_split(section, chunk_size, overlap)
                segments.extend(sub_segments)

        # Apply overlap: carry tail of previous segment into next
        return self._apply_overlap(segments, overlap)

    def _recursive_split(self, text: str, chunk_size: int, overlap: int) -> list[str]:
        """Use LangChain RecursiveCharacterTextSplitter with token-aware sizing."""
        # Convert token counts to approximate character counts for LangChain
        # (tiktoken cl100k_base: ~4 chars/token average for English regulatory text)
        char_size = chunk_size * 4
        char_overlap = overlap * 4

        splitter = RecursiveCharacterTextSplitter(
            separators=["\n\n\n", "\n\n", "\n", ". ", "! ", "? ", " "],
            chunk_size=char_size,
            chunk_overlap=char_overlap,
            length_function=len,
            is_separator_regex=False,
        )
        return splitter.split_text(text)

    @staticmethod
    def _apply_overlap(segments: list[str], overlap_tokens: int) -> list[str]:
        """
        Carry the last `overlap_tokens` worth of text from each segment
        into the beginning of the next segment.
        """
        if len(segments) <= 1:
            return segments

        result = [segments[0]]
        for i in range(1, len(segments)):
            prev = segments[i - 1]
            curr = segments[i]

            # Take last N tokens from previous segment as prefix
            prev_tokens = TOKENIZER.encode(prev)
            if len(prev_tokens) > overlap_tokens:
                overlap_text = TOKENIZER.decode(prev_tokens[-overlap_tokens:])
                curr = overlap_text + "\n" + curr

            result.append(curr)

        return result
