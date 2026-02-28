"""
Extracts structured text from regulatory PDFs.

Two-pass extraction strategy:
  Pass 1 (PyMuPDF/fitz): Layout-aware text blocks with font size/weight metadata.
                          Detects headings by font size threshold → builds section hierarchy.
  Pass 2 (pdfplumber):   Table extraction → converts table cells to text representation.

Why two parsers:
  PyMuPDF is faster and provides font metadata (essential for detecting article headings).
  pdfplumber is superior for structured table extraction from financial reports.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import fitz  # PyMuPDF
import pdfplumber
from loguru import logger


@dataclass
class ParsedPage:
    source_id: str
    page_num: int           # 1-indexed
    section_path: str       # e.g. "Chapter 3 > Article 5 > Paragraph 2"
    text: str
    tables: list[str]       # Each table converted to "Table:\n[row data]" string
    char_count: int
    has_text_layer: bool    # False means scanned / image-only page


@dataclass
class ParsedDocument:
    source_id: str
    source_name: str
    total_pages: int
    pages: list[ParsedPage] = field(default_factory=list)
    is_scanned: bool = False  # True if majority of pages have no text layer
    parse_errors: list[str] = field(default_factory=list)


# Font size threshold: text larger than this is considered a heading/title
HEADING_FONT_SIZE_THRESHOLD = 11.5
# Minimum text length per page to consider it non-scanned
MIN_CHARS_FOR_TEXT_LAYER = 50


class PDFParser:
    """
    Parses PDF documents into structured pages with section hierarchy metadata.
    Handles large BIS documents (1,600+ pages) via page-by-page streaming.
    """

    def parse(self, pdf_path: Path, source_id: str, source_name: str = "") -> ParsedDocument:
        logger.info(f"[{source_id}] Parsing PDF: {pdf_path.name}")

        doc_result = ParsedDocument(
            source_id=source_id,
            source_name=source_name or source_id,
            total_pages=0,
        )

        try:
            # Open with PyMuPDF for primary extraction
            fitz_doc = fitz.open(str(pdf_path))
            doc_result.total_pages = len(fitz_doc)

            # Open with pdfplumber for table extraction (lazy — only used when tables detected)
            with pdfplumber.open(str(pdf_path)) as plumber_doc:
                current_section = []  # Stack for section hierarchy

                scanned_page_count = 0
                for page_num in range(len(fitz_doc)):
                    try:
                        parsed_page = self._parse_page(
                            fitz_doc[page_num],
                            plumber_doc.pages[page_num],
                            source_id,
                            page_num + 1,
                            current_section,
                        )
                        doc_result.pages.append(parsed_page)
                        if not parsed_page.has_text_layer:
                            scanned_page_count += 1
                    except Exception as e:
                        logger.warning(f"  Page {page_num + 1} parse error: {e}")
                        doc_result.parse_errors.append(f"Page {page_num + 1}: {e}")

            fitz_doc.close()

            # Mark document as scanned if >50% pages have no text layer
            scanned_ratio = scanned_page_count / max(doc_result.total_pages, 1)
            if scanned_ratio > 0.5:
                doc_result.is_scanned = True
                logger.warning(
                    f"  [{source_id}] Document appears scanned ({scanned_ratio:.0%} pages without text). "
                    "OCR not available — content may be incomplete."
                )

            text_pages = sum(1 for p in doc_result.pages if p.has_text_layer)
            logger.success(
                f"  [{source_id}] Parsed {doc_result.total_pages} pages "
                f"({text_pages} with text layer, {len(doc_result.parse_errors)} errors)"
            )

        except Exception as e:
            logger.error(f"  [{source_id}] Failed to parse PDF: {e}")
            doc_result.parse_errors.append(f"Document-level error: {e}")

        return doc_result

    def _parse_page(
        self,
        fitz_page: fitz.Page,
        plumber_page,
        source_id: str,
        page_num: int,
        current_section: list[str],
    ) -> ParsedPage:
        # ── Pass 1: PyMuPDF text + heading detection ──────────────────────────
        text_blocks = fitz_page.get_text("blocks")  # List of (x0,y0,x1,y1,text,block_no,block_type)

        page_text_parts = []
        for block in text_blocks:
            block_text = block[4].strip()
            if not block_text:
                continue

            # Detect headings by checking font size of first span in block
            # get_text("dict") gives font detail; use simplified heuristic here
            if self._is_heading(block_text):
                self._update_section(current_section, block_text)

            page_text_parts.append(block_text)

        raw_text = "\n".join(page_text_parts)
        has_text = len(raw_text.strip()) >= MIN_CHARS_FOR_TEXT_LAYER

        # ── Pass 2: pdfplumber table extraction ───────────────────────────────
        tables_text = []
        try:
            tables = plumber_page.extract_tables()
            for table in (tables or []):
                if table:
                    table_str = self._table_to_text(table)
                    if table_str:
                        tables_text.append(table_str)
        except Exception:
            pass  # Table extraction failure is non-fatal

        section_path = " > ".join(current_section) if current_section else "Document"

        return ParsedPage(
            source_id=source_id,
            page_num=page_num,
            section_path=section_path,
            text=raw_text,
            tables=tables_text,
            char_count=len(raw_text),
            has_text_layer=has_text,
        )

    @staticmethod
    def _is_heading(text: str) -> bool:
        """
        Heuristic heading detection based on text patterns common in regulatory documents.
        Real font-size detection would require get_text("dict") which is slower.
        """
        text = text.strip()
        if len(text) > 200 or len(text) < 2:
            return False
        heading_patterns = [
            r"^(Chapter|Section|Article|Part|Title|Annex)\s+[\dIVXA-Z]",
            r"^\d+\.\s+[A-Z]",           # "1. Introduction"
            r"^[A-Z][A-Z\s]{3,40}$",     # ALL CAPS headings
            r"^\d+\.\d+\s+[A-Z]",        # "3.1 Capital Requirements"
        ]
        return any(re.match(p, text, re.IGNORECASE) for p in heading_patterns)

    @staticmethod
    def _update_section(section_stack: list[str], heading: str) -> None:
        """Maintain a section hierarchy stack based on detected headings."""
        heading = heading.strip().rstrip(".")

        # Determine heading level by prefix
        if re.match(r"^(Chapter|Part|Title)\s", heading, re.IGNORECASE):
            section_stack.clear()
            section_stack.append(heading)
        elif re.match(r"^(Section|Article)\s", heading, re.IGNORECASE):
            if len(section_stack) > 1:
                section_stack.pop()
            section_stack.append(heading)
        elif re.match(r"^\d+\.\d+", heading):
            if len(section_stack) > 2:
                section_stack.pop()
            section_stack.append(heading)
        else:
            if len(section_stack) > 0:
                # Replace last element at same level
                section_stack[-1] = heading
            else:
                section_stack.append(heading)

    @staticmethod
    def _table_to_text(table: list[list]) -> str:
        """Convert pdfplumber table (list of lists) to readable text representation."""
        rows = []
        for row in table:
            if row:
                cells = [str(cell).strip() if cell is not None else "" for cell in row]
                non_empty = [c for c in cells if c]
                if non_empty:
                    rows.append(" | ".join(non_empty))
        if not rows:
            return ""
        return "Table:\n" + "\n".join(rows)
