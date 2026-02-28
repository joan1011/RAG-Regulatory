"""
Orchestrates prompt formatting → LLM call → citation validation for a single query.
Used by rag_graph.py nodes but can also be called directly for testing.
"""

from typing import Any

from loguru import logger

from src.generation.citation_enforcer import CitationEnforcer, CitationResult
from src.generation.llm_client import LLMClient
from src.generation.prompt_loader import PromptLoader
from src.retrieval.context_builder import build_context


class AnswerGenerator:
    """Generates grounded answers from retrieved chunks."""

    def __init__(
        self,
        llm_client: LLMClient,
        prompt_loader: PromptLoader,
        citation_enforcer: CitationEnforcer,
        settings: dict[str, Any],
    ):
        self._llm = llm_client
        self._prompts = prompt_loader
        self._enforcer = citation_enforcer

    def generate(
        self,
        question: str,
        chunks: list[dict],
        prompt_version: str | None = None,
    ) -> tuple[str | None, CitationResult]:
        """
        Generate an answer grounded in the provided chunks.

        Returns:
            (answer_text | None, citation_result)
            answer_text is None if citation enforcement fails.
        """
        context_str = build_context(chunks)

        # Format the main RAG answer prompt
        answer_prompt = self._prompts.format(
            "rag_answer",
            version=prompt_version,
            context=context_str,
            question=question,
        )

        logger.debug(f"  Generating answer for: {question[:80]}...")
        raw_answer = self._llm.complete(answer_prompt)
        logger.debug(f"  Raw answer ({len(raw_answer)} chars): {raw_answer[:200]}...")

        # Enforce citations
        citation_result = self._enforcer.enforce(
            question=question,
            answer=raw_answer,
            context_chunks=chunks,
            prompt_version=prompt_version,
        )

        return citation_result.answer, citation_result
