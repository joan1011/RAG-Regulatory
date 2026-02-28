"""Unit tests for the citation enforcement logic."""

import pytest
from unittest.mock import MagicMock, patch

from src.generation.citation_enforcer import CitationEnforcer


SETTINGS = {
    "citation": {
        "semantic_check_enabled": False,  # Disable LLM calls in unit tests
        "decline_message": "Insufficient evidence.",
    }
}


def make_enforcer():
    llm_client = MagicMock()
    prompt_loader = MagicMock()
    return CitationEnforcer(llm_client, prompt_loader, SETTINGS)


def test_pass_with_valid_citation():
    enforcer = make_enforcer()
    result = enforcer.enforce(
        question="What is CET1?",
        answer="The CET1 ratio must be at least 4.5% [Source 1].",
        context_chunks=[{"text": "CET1 ratio is 4.5%.", "metadata": {}}],
    )
    assert result.passed is True
    assert result.answer is not None
    assert "[Source 1]" in result.answer


def test_fail_on_no_citation():
    enforcer = make_enforcer()
    result = enforcer.enforce(
        question="What is CET1?",
        answer="The CET1 ratio must be at least 4.5%.",  # No [Source N]
        context_chunks=[{"text": "CET1 ratio is 4.5%.", "metadata": {}}],
    )
    assert result.passed is False
    assert result.answer is None
    assert result.stage_failed == "syntactic"


def test_fail_on_insufficient_evidence_prefix():
    enforcer = make_enforcer()
    result = enforcer.enforce(
        question="What is the PSD2 surcharge limit?",
        answer="INSUFFICIENT_EVIDENCE: The retrieved documents do not contain surcharge limits.",
        context_chunks=[],
    )
    assert result.passed is False
    assert result.answer is None
    assert result.stage_failed == "syntactic"
    assert "surcharge limits" in result.decline_reason


def test_case_insensitive_insufficient_evidence():
    enforcer = make_enforcer()
    result = enforcer.enforce(
        question="Q?",
        answer="insufficient_evidence: not found",
        context_chunks=[],
    )
    assert result.passed is False


def test_multiple_citations_extracted():
    enforcer = make_enforcer()
    result = enforcer.enforce(
        question="What are capital buffers?",
        answer="Banks need CET1 [Source 1]. The buffer is 2.5% [Source 2][Source 3].",
        context_chunks=[
            {"text": "CET1", "metadata": {}},
            {"text": "buffer 2.5%", "metadata": {}},
            {"text": "additional buffer", "metadata": {}},
        ],
    )
    assert result.passed is True
    assert set(result.sources_used) == {1, 2, 3}


def test_empty_answer_fails():
    enforcer = make_enforcer()
    result = enforcer.enforce(
        question="Q?",
        answer="",
        context_chunks=[],
    )
    assert result.passed is False


def test_whitespace_only_answer_fails():
    enforcer = make_enforcer()
    result = enforcer.enforce(
        question="Q?",
        answer="   \n\t  ",
        context_chunks=[],
    )
    assert result.passed is False
