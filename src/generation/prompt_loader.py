"""
Loads versioned prompts from YAML files.

Versioning scheme:
  config/prompts/active_version.yaml  → {"active_version": "v1"}
  config/prompts/v1/rag_answer.yaml   → prompt template + variables + metadata

Per-request version override: pass prompt_version="v2" to use a non-active version.
This enables A/B testing without code deploys.
"""

from functools import lru_cache
from pathlib import Path

import yaml


class PromptLoader:
    """Loads and caches versioned YAML prompts."""

    def __init__(self, settings: dict):
        prompts_config = settings.get("prompts", {})
        self._base_path = Path(prompts_config.get("base_path", "config/prompts"))
        self._version_file = Path(prompts_config.get("version_file", "config/prompts/active_version.yaml"))

    @property
    def active_version(self) -> str:
        with open(self._version_file) as f:
            data = yaml.safe_load(f)
        return data.get("active_version", "v1")

    def load(self, prompt_name: str, version: str | None = None) -> dict:
        """
        Load a prompt by name.

        Args:
            prompt_name: One of "rag_answer", "citation_check", "query_expansion"
            version: Specific version string (e.g. "v2"). Defaults to active_version.

        Returns:
            Prompt dict with keys: version, name, template, variables, metadata
        """
        v = version or self.active_version
        prompt_path = self._base_path / v / f"{prompt_name}.yaml"

        if not prompt_path.exists():
            raise FileNotFoundError(
                f"Prompt '{prompt_name}' version '{v}' not found at {prompt_path}"
            )

        with open(prompt_path) as f:
            return yaml.safe_load(f)

    def format(self, prompt_name: str, version: str | None = None, **kwargs) -> str:
        """
        Load prompt and format template with provided variables.

        Args:
            prompt_name: Prompt name.
            version: Prompt version override.
            **kwargs: Template variables (must match the prompt's 'variables' list).

        Returns:
            Formatted prompt string ready for the LLM.
        """
        prompt = self.load(prompt_name, version)
        template = prompt["template"]

        missing = [v for v in prompt.get("variables", []) if v not in kwargs]
        if missing:
            raise ValueError(f"Prompt '{prompt_name}' missing required variables: {missing}")

        return template.format(**kwargs)
