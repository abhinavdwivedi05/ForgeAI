"""Groundability guard: verifies whether documents actually support requested topics."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional, Tuple
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.ingestion.chunker import chunk_documents
from app.ingestion.loader import load_folder
from app.llm.client import BaseLLMClient
from app.retrieval.index import HybridRetriever, RetrievedChunk
from app.schemas.agent import ChunkingConfig, RetrievalConfig
from app.schemas.requirements import (
    GroundabilityItem,
    GroundabilityReport,
    GroundabilityStatus,
    RequirementsDoc,
)


_STOPWORDS = {
    "and", "the", "for", "that", "this", "are", "was", "were", "can", "may", "per",
    "about", "after", "allowed", "answer", "policy", "policies", "questions",
    "question", "details", "information", "based", "documents", "document",
    "staff", "assistant", "topics", "topic", "related", "using", "what",
    "when", "where", "which", "with", "from", "into", "under", "their", "them",
    "have", "does", "should", "would", "could", "must", "including",
}


class _LLMGroundabilityVerdict(BaseModel):
    status: GroundabilityStatus
    gap_reason: str = ""
    recommendation: str = ""


def _topic_keywords(topic: str) -> List[str]:
    tokens = re.findall(r"[a-zA-Z0-9]{3,}", topic.lower())
    return [t for t in tokens if t not in _STOPWORDS]


def _lexical_overlap(topic: str, chunks: List[RetrievedChunk]) -> float:
    keywords = _topic_keywords(topic)
    if not keywords:
        return 0.0
    combined_tokens = set(re.findall(r"[a-zA-Z0-9]{2,}", " ".join(c.chunk.text.lower() for c in chunks)))
    hits = sum(
        1
        for kw in keywords
        if kw in combined_tokens
        or any(tok.startswith(kw[:4]) for tok in combined_tokens if len(kw) >= 4)
    )
    return hits / len(keywords)


class GroundabilityGuard:
    """Checks requirements against retrieved document evidence before agent generation."""

    def __init__(
        self,
        llm: Optional[BaseLLMClient] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.llm = llm
        self.settings = settings or get_settings()

    def _load_prompt(self) -> str:
        path = self.settings.prompts_dir / "groundability_check.txt"
        return path.read_text(encoding="utf-8")

    def _assess_topic(
        self,
        topic: str,
        retriever: HybridRetriever,
    ) -> GroundabilityItem:
        results = retriever.search(topic, top_k=4, apply_threshold=False)
        top_score = results[0].score if results else 0.0
        overlap = _lexical_overlap(topic, results)
        sources = list(dict.fromkeys(r.chunk.source for r in results))
        snippets = [
            f"[{r.chunk.source}, {r.chunk.location}] {r.chunk.text[:220]}"
            for r in results[:3]
        ]

        # Deterministic groundability floor: never trust an optimistic LLM when evidence is absent
        if not results or (top_score < 0.25 and overlap < 0.30):
            return GroundabilityItem(
                topic_or_claim=topic,
                status=GroundabilityStatus.UNSUPPORTED,
                evidence_score=round(float(top_score), 4),
                supporting_sources=[],
                evidence_snippets=snippets[:1],
                gap_reason=(
                    f"Low retrieval match (score={top_score:.2f}, keyword_overlap={overlap:.2f}); "
                    "no concrete facts found in uploaded documents."
                ),
                recommendation=(
                    f"Move '{topic}' to must_refuse_topics or upload a document covering it."
                ),
            )

        # Heuristic baseline if no LLM or for cross-checking LLM verdict
        if top_score >= 0.40 and overlap >= 0.50:
            det_status = GroundabilityStatus.SUPPORTED
        elif overlap >= 0.30 or (top_score >= 0.35 and overlap >= 0.20):
            det_status = GroundabilityStatus.PARTIALLY_SUPPORTED
        else:
            det_status = GroundabilityStatus.UNSUPPORTED

        llm_verdict: Optional[_LLMGroundabilityVerdict] = None
        if self.llm is not None:
            evidence_block = "\n".join(snippets)
            user_prompt = (
                f"REQUESTED TOPIC:\n{topic}\n\n"
                f"RETRIEVED EVIDENCE (top_score={top_score:.2f}, keyword_overlap={overlap:.2f}):\n"
                f"{evidence_block}\n\n"
                "Determine if the evidence supports this topic."
            )
            try:
                llm_verdict = self.llm.generate_json(
                    prompt=user_prompt,
                    schema_model=_LLMGroundabilityVerdict,
                    system=self._load_prompt(),
                    temperature=0.0,
                    retries=2,
                )
            except Exception:  # noqa: BLE001
                llm_verdict = None

        final_status = det_status
        gap_reason = ""
        recommendation = ""

        if llm_verdict is not None:
            gap_reason = llm_verdict.gap_reason
            recommendation = llm_verdict.recommendation
            # Be conservative: if either deterministic gate or LLM detects unsupported/partial, respect the stricter signal
            if llm_verdict.status == GroundabilityStatus.UNSUPPORTED:
                if overlap < 0.60:
                    final_status = GroundabilityStatus.UNSUPPORTED
                else:
                    final_status = GroundabilityStatus.PARTIALLY_SUPPORTED
            elif llm_verdict.status == GroundabilityStatus.PARTIALLY_SUPPORTED:
                final_status = GroundabilityStatus.PARTIALLY_SUPPORTED
            elif llm_verdict.status == GroundabilityStatus.SUPPORTED:
                final_status = (
                    GroundabilityStatus.SUPPORTED
                    if det_status != GroundabilityStatus.UNSUPPORTED
                    else GroundabilityStatus.PARTIALLY_SUPPORTED
                )

        if final_status == GroundabilityStatus.PARTIALLY_SUPPORTED and not gap_reason:
            gap_reason = (
                f"Only partial keyword/semantic coverage found (score={top_score:.2f}, overlap={overlap:.2f})."
            )
            recommendation = (
                f"Answer only the documented parts of '{topic}' and state limitations for missing details."
            )
        elif final_status == GroundabilityStatus.UNSUPPORTED and not gap_reason:
            gap_reason = "No supporting facts found in the uploaded documents."
            recommendation = f"Refuse '{topic}' or upload supporting documents."

        return GroundabilityItem(
            topic_or_claim=topic,
            status=final_status,
            evidence_score=round(float(top_score), 4),
            supporting_sources=sources if final_status != GroundabilityStatus.UNSUPPORTED else [],
            evidence_snippets=snippets,
            gap_reason=gap_reason,
            recommendation=recommendation,
        )

    def check(
        self,
        requirements: RequirementsDoc,
        document_folder: str | Path,
        strict_block_all_unsupported: bool = True,
    ) -> GroundabilityReport:
        """Audit all requested topics against the documents in document_folder."""
        units, _ = load_folder(document_folder)
        chunks = chunk_documents(units, ChunkingConfig(chunk_size=550, chunk_overlap=80))
        retriever = HybridRetriever(
            chunks=chunks,
            config=RetrievalConfig(
                top_k=4,
                min_score_threshold=0.0,
                embedding_model=self.settings.embedding_model,
            ),
        )

        topics = list(dict.fromkeys(requirements.must_answer_topics))
        if not topics:
            topics = [requirements.brief]

        items: List[GroundabilityItem] = [
            self._assess_topic(topic, retriever) for topic in topics
        ]

        supported = sum(1 for i in items if i.status == GroundabilityStatus.SUPPORTED)
        partial = sum(
            1 for i in items if i.status == GroundabilityStatus.PARTIALLY_SUPPORTED
        )
        unsupported = sum(1 for i in items if i.status == GroundabilityStatus.UNSUPPORTED)

        blocking_gaps: List[str] = []
        warnings: List[str] = []
        adjustments: List[str] = []

        for item in items:
            if item.status == GroundabilityStatus.UNSUPPORTED:
                msg = f"Unsupported topic: '{item.topic_or_claim}' — {item.gap_reason}"
                blocking_gaps.append(msg)
                adjustments.append(
                    f"Move '{item.topic_or_claim}' to must_refuse_topics unless new documents are added."
                )
            elif item.status == GroundabilityStatus.PARTIALLY_SUPPORTED:
                warnings.append(
                    f"Partially supported: '{item.topic_or_claim}' — {item.gap_reason}"
                )
                adjustments.append(
                    f"Require limitation disclosure when answering '{item.topic_or_claim}'."
                )

        if unsupported == len(items):
            overall = GroundabilityStatus.UNSUPPORTED
            can_proceed = False
        elif unsupported > 0 or partial > 0:
            overall = GroundabilityStatus.PARTIALLY_SUPPORTED
            # Block generation if majority of requested topics are unsupported
            if strict_block_all_unsupported and unsupported > (len(items) / 2):
                can_proceed = False
            else:
                can_proceed = True
        else:
            overall = GroundabilityStatus.SUPPORTED
            can_proceed = True

        return GroundabilityReport(
            overall_status=overall,
            can_proceed=can_proceed,
            supported_count=supported,
            partially_supported_count=partial,
            unsupported_count=unsupported,
            items=items,
            blocking_gaps=blocking_gaps,
            warnings=warnings,
            recommended_scope_adjustments=adjustments,
        )


def apply_groundability_adjustments(
    requirements: RequirementsDoc,
    report: GroundabilityReport,
) -> RequirementsDoc:
    """Prevent hallucination by moving unsupported topics from must_answer to must_refuse."""
    unsupported_topics = {
        item.topic_or_claim
        for item in report.items
        if item.status == GroundabilityStatus.UNSUPPORTED
    }
    if not unsupported_topics:
        return requirements

    updated_answer = [
        t for t in requirements.must_answer_topics if t not in unsupported_topics
    ]
    updated_refuse = list(requirements.must_refuse_topics)
    for t in unsupported_topics:
        if t not in updated_refuse:
            updated_refuse.append(t)

    return requirements.model_copy(
        update={
            "must_answer_topics": updated_answer,
            "must_refuse_topics": updated_refuse,
        }
    )
