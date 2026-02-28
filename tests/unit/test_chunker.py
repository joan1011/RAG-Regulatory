"""Unit tests for the document chunker."""

import pytest
from src.ingestion.chunker import DocumentChunker, count_tokens, MIN_CHUNK_TOKENS
from src.ingestion.pdf_parser import ParsedDocument, ParsedPage


SETTINGS = {
    "chunking": {
        "tokenizer": "cl100k_base",
        "min_chunk_tokens": 50,
        "strategies_by_doc_type": {
            "pdf_regulatory": {"strategy": "semantic_section", "chunk_size": 700, "overlap": 100},
            "html_legal": {"strategy": "html_aware", "chunk_size": 600, "overlap": 80},
            "financial_report": {"strategy": "recursive", "chunk_size": 800, "overlap": 100},
        },
    }
}

DOC_META = {
    "id": "test_doc",
    "url": "https://example.com/test.pdf",
    "authority": "BIS/BCBS",
    "regulation": "Basel III",
    "doc_type": "pdf_regulatory",
    "name": "Test Document",
}


def make_parsed_doc(text: str, pages: int = 1) -> ParsedDocument:
    doc = ParsedDocument(source_id="test_doc", source_name="Test Document", total_pages=pages)
    for i in range(pages):
        doc.pages.append(ParsedPage(
            source_id="test_doc",
            page_num=i + 1,
            section_path="Chapter 1",
            text=text,
            tables=[],
            char_count=len(text),
            has_text_layer=True,
        ))
    return doc


def test_chunk_produces_output():
    chunker = DocumentChunker(SETTINGS)
    long_text = "The minimum CET1 ratio shall be 4.5%. " * 100
    doc = make_parsed_doc(long_text)
    chunks = chunker.chunk(doc, DOC_META)
    assert len(chunks) > 0


def test_chunk_ids_are_unique():
    chunker = DocumentChunker(SETTINGS)
    long_text = "Basel III capital requirements paragraph. " * 200
    doc = make_parsed_doc(long_text)
    chunks = chunker.chunk(doc, DOC_META)
    chunk_ids = [c.chunk_id for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids)), "Chunk IDs must be unique"


def test_chunk_token_counts_within_bounds():
    chunker = DocumentChunker(SETTINGS)
    text = "Article 1. The institution shall maintain adequate capital. " * 100
    doc = make_parsed_doc(text)
    chunks = chunker.chunk(doc, DOC_META)
    for chunk in chunks:
        assert chunk.token_count >= MIN_CHUNK_TOKENS
        # Allow some overflow from overlap but not more than 2x target
        assert chunk.token_count <= 700 * 2


def test_chunk_metadata_populated():
    chunker = DocumentChunker(SETTINGS)
    doc = make_parsed_doc("Article 1. Capital requirements. " * 50)
    chunks = chunker.chunk(doc, DOC_META)
    assert len(chunks) > 0
    chunk = chunks[0]
    assert chunk.source_id == "test_doc"
    assert chunk.authority == "BIS/BCBS"
    assert chunk.regulation == "Basel III"
    assert chunk.url == "https://example.com/test.pdf"
    assert chunk.ingestion_timestamp != ""


def test_short_pages_skipped():
    chunker = DocumentChunker(SETTINGS)
    doc = make_parsed_doc("Too short")
    doc.pages[0].has_text_layer = True
    chunks = chunker.chunk(doc, DOC_META)
    # Very short text should produce no chunks (below MIN_CHUNK_TOKENS)
    assert len(chunks) == 0


def test_scanned_pages_skipped():
    chunker = DocumentChunker(SETTINGS)
    doc = make_parsed_doc("Some text " * 100)
    doc.pages[0].has_text_layer = False
    chunks = chunker.chunk(doc, DOC_META)
    assert len(chunks) == 0


def test_count_tokens():
    assert count_tokens("hello world") == 2
    assert count_tokens("") == 0
    assert count_tokens("The minimum CET1 ratio is 4.5%.") > 0


def test_financial_report_uses_recursive_strategy():
    chunker = DocumentChunker(SETTINGS)
    meta = {**DOC_META, "doc_type": "financial_report"}
    doc = make_parsed_doc("KfW Group financial highlights paragraph. " * 200)
    chunks = chunker.chunk(doc, meta)
    assert len(chunks) > 0
    # Financial reports use larger chunks (800 tokens)
    # All chunks should still be non-empty
    for c in chunks:
        assert c.text.strip() != ""
