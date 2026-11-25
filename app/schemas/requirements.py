"""Schemas for intake requirements and groundability verification."""

from enum import Enum
from typing import List, Optional
from pydantic import BaseModel, Field


class DocumentSummary(BaseModel):
    """Summary metadata of an inspected source document."""

    filename: str
    relative_path: str
    file_type: str
    unit_count: int = Field(description="Pages for PDF, rows for CSV, lines for text")
    char_count: int
    key_terms: List[str] = Field(default_factory=list)
    preview: str = ""


class ClarifyingQuestion(BaseModel):
    """A single intake clarifying question (max 5 total)."""

    id: str
    question: str
    reason: str
    answer: Optional[str] = None


class OutputContract(BaseModel):
    """Expected response structure and citation rules for the generated agent."""

    format: str = Field(default="structured_markdown")
    required_sections: List[str] = Field(
        default_factory=lambda: ["Answer", "Citations"]
    )
    citation_style: str = Field(default="[Source: <filename>, <location>]")
    max_words: int = Field(default=300, ge=50, le=2000)
    refusal_message_template: str = Field(
        default=(
            "I cannot answer this reliably because the provided documents do not "
            "contain sufficient information on this topic."
        )
    )


class RequirementsDoc(BaseModel):
    """Structured requirements produced by the intake interviewer."""

    agent_name: str
    brief: str
    agent_purpose: str
    scope: str
    intended_audience: str
    tone: str
    must_answer_topics: List[str] = Field(default_factory=list)
    must_refuse_topics: List[str] = Field(default_factory=list)
    available_knowledge_sources: List[str] = Field(default_factory=list)
    required_tools: List[str] = Field(default_factory=list)
    output_contract: OutputContract = Field(default_factory=OutputContract)
    clarifying_qa: List[ClarifyingQuestion] = Field(default_factory=list)
    missing_requirements_notes: List[str] = Field(default_factory=list)


class GroundabilityStatus(str, Enum):
    """Support level for a requested topic against the knowledge base."""

    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    UNSUPPORTED = "unsupported"


class GroundabilityItem(BaseModel):
    """Per-topic groundability assessment."""

    topic_or_claim: str
    status: GroundabilityStatus
    evidence_score: float = Field(ge=0.0, le=1.0)
    supporting_sources: List[str] = Field(default_factory=list)
    evidence_snippets: List[str] = Field(default_factory=list)
    gap_reason: str = ""
    recommendation: str = ""


class GroundabilityReport(BaseModel):
    """Overall groundability verdict before agent generation."""

    overall_status: GroundabilityStatus
    can_proceed: bool
    supported_count: int = 0
    partially_supported_count: int = 0
    unsupported_count: int = 0
    items: List[GroundabilityItem] = Field(default_factory=list)
    blocking_gaps: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    recommended_scope_adjustments: List[str] = Field(default_factory=list)
