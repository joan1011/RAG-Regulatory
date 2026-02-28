"""
Formats re-ranked chunks into the context window string injected into the LLM prompt.

Format:
    [Source 1]
    Document: Basel III Finalising Reforms | Authority: BIS/BCBS | Page: 12
    Section: Chapter 3 > Article 5
    ---
    <chunk text>

    [Source 2]
    ...

The [Source N] labels are how the LLM knows which citations to use in its answer.
"""


def build_context(chunks: list[dict]) -> str:
    """
    Build the context string for the LLM prompt from re-ranked chunks.

    Args:
        chunks: List of chunk dicts (from reranker.rerank()) sorted by relevance.

    Returns:
        Formatted context string with numbered source labels.
    """
    parts = []
    for idx, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata", {})
        header_parts = [
            f"Document: {meta.get('source_name', meta.get('source_id', 'Unknown'))}",
            f"Authority: {meta.get('authority', 'Unknown')}",
        ]
        if meta.get("page_num"):
            header_parts.append(f"Page: {meta['page_num']}")
        if meta.get("regulation"):
            header_parts.append(f"Regulation: {meta['regulation']}")

        header = " | ".join(header_parts)
        section = meta.get("section_path", "")
        url = meta.get("url", "")

        source_block = f"[Source {idx}]\n{header}"
        if section:
            source_block += f"\nSection: {section}"
        if url:
            source_block += f"\nURL: {url}"
        source_block += f"\n{'─' * 60}\n{chunk['text']}"

        parts.append(source_block)

    return "\n\n".join(parts)


def build_source_citations(chunks: list[dict]) -> list[dict]:
    """
    Build structured citation objects for the API response.

    Returns:
        List of citation dicts with all metadata for the QueryResponse.
    """
    citations = []
    for idx, chunk in enumerate(chunks, start=1):
        meta = chunk.get("metadata", {})
        citations.append({
            "source_number": idx,
            "chunk_id": chunk.get("chunk_id", ""),
            "source_id": meta.get("source_id", ""),
            "source_name": meta.get("source_name", ""),
            "url": meta.get("url", ""),
            "authority": meta.get("authority", ""),
            "regulation": meta.get("regulation", ""),
            "page_num": meta.get("page_num"),
            "section_path": meta.get("section_path", ""),
            "relevance_score": chunk.get("rerank_score", chunk.get("rrf_score", 0.0)),
            "chunk_text": chunk.get("text", ""),
        })
    return citations
