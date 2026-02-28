"""
Extracts additional metadata from parsed documents to enrich chunk metadata.
Currently provides a lightweight supplement to the metadata already in document_sources.yaml.
"""

import re
from src.ingestion.pdf_parser import ParsedDocument


def extract_document_metadata(parsed_doc: ParsedDocument) -> dict:
    """
    Extract top-level metadata from a parsed document.
    Supplements the metadata already defined in document_sources.yaml.
    """
    metadata = {
        "total_pages": parsed_doc.total_pages,
        "is_scanned": parsed_doc.is_scanned,
        "parse_errors": len(parsed_doc.parse_errors),
        "text_page_count": sum(1 for p in parsed_doc.pages if p.has_text_layer),
        "total_chars": sum(p.char_count for p in parsed_doc.pages),
    }

    # Try to detect document date from first page text
    if parsed_doc.pages:
        first_page_text = parsed_doc.pages[0].text
        year_match = re.search(r"\b(20\d{2})\b", first_page_text)
        if year_match:
            metadata["detected_year"] = int(year_match.group(1))

    return metadata
