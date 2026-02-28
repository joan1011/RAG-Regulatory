"""
Parses HTML regulatory documents (e.g. PSD2 from EUR-Lex) into structured text.

Strategy:
- Walk the DOM tree, aligning chunk boundaries to <article> and <section> tags.
- Preserve article numbering (e.g. "Article 4 — Definitions").
- Strip navigation, headers, footers, and XML namespaces.
- Output: list of ParsedPage (reusing the same dataclass as pdf_parser for uniformity).
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

from bs4 import BeautifulSoup
from loguru import logger

from src.ingestion.pdf_parser import ParsedDocument, ParsedPage


class WebParser:
    """Parses downloaded HTML regulatory documents into structured sections."""

    def parse(self, html_path: Path, source_id: str, source_name: str = "") -> ParsedDocument:
        logger.info(f"[{source_id}] Parsing HTML: {html_path.name}")

        raw_html = html_path.read_bytes()
        soup = BeautifulSoup(raw_html, "lxml")

        # Remove boilerplate elements
        for tag in soup.select("nav, header, footer, script, style, .navigation, .breadcrumb"):
            tag.decompose()

        doc_result = ParsedDocument(
            source_id=source_id,
            source_name=source_name or source_id,
            total_pages=0,
        )

        # EUR-Lex structure: articles are in <div class="eli-subdivision"> or <article> tags
        sections = self._extract_sections(soup)

        if not sections:
            # Fallback: treat entire body as one section
            body_text = soup.get_text(separator="\n", strip=True)
            sections = [("Document", body_text)]

        doc_result.total_pages = len(sections)

        for idx, (section_title, section_text) in enumerate(sections, start=1):
            section_text = self._clean_text(section_text)
            if len(section_text.strip()) < 20:
                continue

            page = ParsedPage(
                source_id=source_id,
                page_num=idx,
                section_path=section_title,
                text=section_text,
                tables=[],
                char_count=len(section_text),
                has_text_layer=True,
            )
            doc_result.pages.append(page)

        logger.success(f"  [{source_id}] Extracted {len(doc_result.pages)} sections from HTML")
        return doc_result

    def _extract_sections(self, soup: BeautifulSoup) -> list[tuple[str, str]]:
        """
        Extract sections from EUR-Lex HTML structure.
        Falls back to generic <article>, <section>, <div> hierarchy.
        """
        sections = []

        # Try EUR-Lex specific structure first
        eur_lex_articles = soup.select("div.eli-subdivision, div.eli-container")
        if eur_lex_articles:
            for div in eur_lex_articles:
                title = self._extract_title(div)
                text = div.get_text(separator="\n", strip=True)
                if text:
                    sections.append((title, text))
            return sections

        # Generic: article tags
        articles = soup.find_all("article")
        if articles:
            for article in articles:
                title = self._extract_title(article)
                text = article.get_text(separator="\n", strip=True)
                if text:
                    sections.append((title, text))
            return sections

        # Generic: section tags
        html_sections = soup.find_all("section")
        if html_sections:
            for section in html_sections:
                title = self._extract_title(section)
                text = section.get_text(separator="\n", strip=True)
                if text:
                    sections.append((title, text))
            return sections

        # Last resort: split on heading tags
        return self._split_by_headings(soup)

    def _extract_title(self, element) -> str:
        """Extract section title from heading tags within the element."""
        for heading_tag in ["h1", "h2", "h3", "h4", "span.oj-art-num", ".eli-title"]:
            heading = element.select_one(heading_tag)
            if heading:
                title = heading.get_text(strip=True)
                if title:
                    return title[:200]
        return "Section"

    def _split_by_headings(self, soup: BeautifulSoup) -> list[tuple[str, str]]:
        """Split document text at h1/h2/h3 tag boundaries."""
        sections = []
        current_title = "Introduction"
        current_parts = []

        for element in soup.find_all(["h1", "h2", "h3", "p", "ul", "ol", "table"]):
            if element.name in ["h1", "h2", "h3"]:
                if current_parts:
                    sections.append((current_title, "\n".join(current_parts)))
                current_title = element.get_text(strip=True)[:200]
                current_parts = []
            else:
                text = element.get_text(separator=" ", strip=True)
                if text:
                    current_parts.append(text)

        if current_parts:
            sections.append((current_title, "\n".join(current_parts)))

        return sections

    @staticmethod
    def _clean_text(text: str) -> str:
        """Remove excessive whitespace and normalize line endings."""
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r" {2,}", " ", text)
        text = re.sub(r"\t+", " ", text)
        return text.strip()
