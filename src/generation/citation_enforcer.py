"""
Two-stage citation enforcement.

Stage 1 — Syntactic check:
    Answer must contain at least one [Source N] citation.
    If answer starts with "INSUFFICIENT_EVIDENCE:" → decline immediately.

Stage 2 — Semantic grounding (LLM-as-judge):
    Uses citation_check.yaml prompt to verify all factual claims
    are supported by the retrieved context passages.

Decision tree:
    INSUFFICIENT_EVIDENCE prefix          → DECLINE
    No [Source N] citations               → DECLINE
    Citations present + grounded          → PASS
    Citations present + not grounded      → DECLINE with ungrounded claims listed
"""

import re
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from src.generation.llm_client import LLMClient
from src.generation.prompt_loader import PromptLoader
from src.retrieval.context_builder import build_context


@dataclass
class CitationResult:
    passed: bool
    answer: str | None          # None if declined
    decline_reason: str | None = None
    sources_used: list[int] = field(default_factory=list)
    grounding_confidence: float = 0.0
    stage_failed: str | None = None  # "syntactic" | "semantic" | None


class CitationEnforcer:
    """Validates that generated answers are properly grounded in retrieved sources."""

    CITATION_PATTERN = re.compile(r"\[Source\s+(\d+)\]", re.IGNORECASE)
    INSUFFICIENT_EVIDENCE_PREFIX = "INSUFFICIENT_EVIDENCE:"

    def __init__(
        self,
        llm_client: LLMClient,
        prompt_loader: PromptLoader,
        settings: dict[str, Any],
    ):
        self._llm = llm_client
        self._prompts = prompt_loader
        self._settings = settings
        self._semantic_check = settings.get("citation", {}).get("semantic_check_enabled", True)
        self._decline_message = settings.get("citation", {}).get("decline_message",
            "Insufficient evidence in retrieved documents to answer this question reliably.")

    def enforce(
        self,
        question: str,
        answer: str,
        context_chunks: list[dict],
        prompt_version: str | None = None,
    ) -> CitationResult:
        """
        Enforce citation rules on a generated answer.

        Args:
            question: Original user question.
            answer: Raw LLM answer.
            context_chunks: Re-ranked chunks used to generate the answer.
            prompt_version: Prompt version override.

        Returns:
            CitationResult indicating pass/fail with reason.
        """
        # ── Stage 1: Syntactic check ──────────────────────────────────────────
        answer_stripped = answer.strip()

        # Check for explicit insufficient evidence signal from LLM
        if answer_stripped.upper().startswith(self.INSUFFICIENT_EVIDENCE_PREFIX):
            reason = answer_stripped[len(self.INSUFFICIENT_EVIDENCE_PREFIX):].strip()
            logger.info(f"  Citation: DECLINED (LLM signaled insufficient evidence: {reason[:80]})")
            return CitationResult(
                passed=False,
                answer=None,
                decline_reason=reason or self._decline_message,
                stage_failed="syntactic",
            )

        # Check that at least one [Source N] citation is present
        citation_matches = self.CITATION_PATTERN.findall(answer_stripped)
        if not citation_matches:
            logger.info("  Citation: DECLINED (no [Source N] citations found in answer)")
            return CitationResult(
                passed=False,
                answer=None,
                decline_reason=self._decline_message,
                stage_failed="syntactic",
            )

        sources_cited = sorted({int(n) for n in citation_matches})

        # ── Stage 2: Semantic grounding check ────────────────────────────────
        if self._semantic_check and context_chunks:
            context_str = build_context(context_chunks)
            grounding_prompt = self._prompts.format(
                "citation_check",
                version=prompt_version,
                question=question,
                answer=answer_stripped,
                context=context_str,
            )
            grounding_result = self._llm.complete_json(grounding_prompt)

            if grounding_result:
                is_grounded = grounding_result.get("is_grounded", True)
                ungrounded = grounding_result.get("ungrounded_claims", [])
                confidence = grounding_result.get("confidence", 1.0)
                sources_used = grounding_result.get("sources_used", sources_cited)

                if not is_grounded:
                    ungrounded_str = "; ".join(str(c) for c in ungrounded[:3])
                    logger.info(
                        f"  Citation: DECLINED (semantic grounding failed: {ungrounded_str[:100]})"
                    )
                    return CitationResult(
                        passed=False,
                        answer=None,
                        decline_reason=(
                            f"Answer contains claims not fully supported by the retrieved documents: "
                            f"{ungrounded_str}"
                        ),
                        sources_used=sources_used,
                        grounding_confidence=confidence,
                        stage_failed="semantic",
                    )

                logger.info(
                    f"  Citation: PASSED (grounded, confidence={confidence:.2f}, "
                    f"sources={sources_used})"
                )
                return CitationResult(
                    passed=True,
                    answer=answer_stripped,
                    sources_used=sources_used,
                    grounding_confidence=confidence,
                )

        # Stage 2 skipped or returned no result — trust Stage 1
        logger.info(f"  Citation: PASSED (syntactic only, sources cited={sources_cited})")
        return CitationResult(
            passed=True,
            answer=answer_stripped,
            sources_used=sources_cited,
            grounding_confidence=1.0,
        )
