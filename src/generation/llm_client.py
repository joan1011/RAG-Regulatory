"""
LLM client abstraction supporting Anthropic (Claude) and OpenAI (GPT-4o).

Design:
  - LangChain's ChatAnthropic / ChatOpenAI under the hood for tool-call compatibility.
  - Temperature=0.0 by default for deterministic regulatory answers.
  - Returns raw text string for simplicity; structured output is handled by callers
    (citation_enforcer parses JSON from citation_check prompt).
"""

import json
import os
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from loguru import logger


def _build_langchain_client(settings: dict):
    """Build the appropriate LangChain chat model based on provider config."""
    llm_config = settings.get("llm", {})
    provider = os.getenv("LLM_PROVIDER", llm_config.get("provider", "anthropic"))
    model = os.getenv("LLM_MODEL", llm_config.get("model", "claude-sonnet-4-6"))
    temperature = llm_config.get("temperature", 0.0)
    max_tokens = llm_config.get("max_tokens", 2048)
    timeout = llm_config.get("request_timeout", 60)

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
        )
    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            api_key=os.getenv("OPENAI_API_KEY"),
        )
    else:
        raise ValueError(f"Unknown LLM provider: '{provider}'. Choose 'anthropic' or 'openai'.")


class LLMClient:
    """Thin wrapper over LangChain chat models for the RAG pipeline."""

    def __init__(self, settings: dict[str, Any]):
        self._settings = settings
        self._llm = _build_langchain_client(settings)
        logger.info(
            f"LLM client ready: provider={settings['llm'].get('provider', 'anthropic')}, "
            f"model={settings['llm'].get('model', 'claude-sonnet-4-6')}"
        )

    def complete(self, prompt: str, system_message: str | None = None) -> str:
        """
        Send a prompt and return the text response.

        Args:
            prompt: The full user-facing prompt (already formatted with context/question).
            system_message: Optional system instruction (overrides prompt's built-in system context).

        Returns:
            Raw LLM response text.
        """
        messages = []
        if system_message:
            messages.append(SystemMessage(content=system_message))
        messages.append(HumanMessage(content=prompt))

        response = self._llm.invoke(messages)
        return response.content

    def complete_json(self, prompt: str, system_message: str | None = None) -> dict | None:
        """
        Send a prompt expecting a JSON response. Returns parsed dict or None on failure.
        Strips any markdown code blocks before parsing.
        """
        raw = self.complete(prompt, system_message)

        # Strip ```json ... ``` wrappers if present
        json_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", raw)
        if json_match:
            raw = json_match.group(1).strip()

        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # Try to find JSON object within the response
            obj_match = re.search(r"\{[\s\S]*\}", raw)
            if obj_match:
                try:
                    return json.loads(obj_match.group())
                except json.JSONDecodeError:
                    pass
            logger.warning(f"Failed to parse JSON from LLM response: {raw[:200]}")
            return None
