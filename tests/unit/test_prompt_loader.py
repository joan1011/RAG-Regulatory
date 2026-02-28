"""Unit tests for the prompt loader."""

import pytest
from pathlib import Path
from src.generation.prompt_loader import PromptLoader


SETTINGS = {
    "prompts": {
        "base_path": "config/prompts",
        "version_file": "config/prompts/active_version.yaml",
    }
}


def test_active_version_reads_correctly():
    loader = PromptLoader(SETTINGS)
    version = loader.active_version
    assert isinstance(version, str)
    assert version.startswith("v")


def test_load_rag_answer_prompt():
    loader = PromptLoader(SETTINGS)
    prompt = loader.load("rag_answer")
    assert "template" in prompt
    assert "variables" in prompt
    assert "context" in prompt["variables"]
    assert "question" in prompt["variables"]


def test_load_citation_check_prompt():
    loader = PromptLoader(SETTINGS)
    prompt = loader.load("citation_check")
    assert "template" in prompt
    assert "question" in prompt["variables"]
    assert "answer" in prompt["variables"]
    assert "context" in prompt["variables"]


def test_load_query_expansion_prompt():
    loader = PromptLoader(SETTINGS)
    prompt = loader.load("query_expansion")
    assert "template" in prompt
    assert "question" in prompt["variables"]


def test_format_fills_variables():
    loader = PromptLoader(SETTINGS)
    formatted = loader.format(
        "rag_answer",
        context="[Source 1] Text about Basel III...",
        question="What is CET1?",
    )
    assert "What is CET1?" in formatted
    assert "[Source 1]" in formatted


def test_format_raises_on_missing_variable():
    loader = PromptLoader(SETTINGS)
    with pytest.raises(ValueError, match="missing required variables"):
        loader.load_and_format = loader.format
        loader.format("rag_answer", context="some context")
        # Missing 'question'


def test_load_nonexistent_prompt_raises():
    loader = PromptLoader(SETTINGS)
    with pytest.raises(FileNotFoundError):
        loader.load("nonexistent_prompt_name")
