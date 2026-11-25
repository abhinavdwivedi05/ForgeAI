"""Schemas for evaluation generation and automated judging."""

from enum import Enum
from typing import Any, Dict, List
from pydantic import BaseModel, Field


class EvalCaseType(str, Enum):
    """Categories required by Requirement 4."""

    ANSWERABLE = "answerable"
    OUT_OF_SCOPE = "out_of_scope"
    AMBIGUOUS = "ambiguous"
    MULTI_DOC = "multi_doc"


class EvalCase(BaseModel):
    """Single generated evaluation case with expected grounding."""

    case_id: str
    case_type: EvalCaseType
    question: str
    expected_facts: List[str] = Field(default_factory=list)
    expected_sources: List[str] = Field(default_factory=list)
    should_refuse: bool = False
    ambiguity_note: str = ""
    generation_source: str = ""


class EvalSet(BaseModel):
    """Collection of generated evaluation cases."""

    agent_name: str
    document_folder: str
    prompt_file: str
    cases: List[EvalCase] = Field(default_factory=list)


class CaseScore(BaseModel):
    """Detailed judgment for one evaluation case."""

    case_id: str
    case_type: EvalCaseType
    question: str
    agent_answer: str
    should_refuse: bool
    agent_refused: bool
    retrieved_sources: List[str] = Field(default_factory=list)
    cited_sources: List[str] = Field(default_factory=list)
    expected_sources: List[str] = Field(default_factory=list)
    expected_facts: List[str] = Field(default_factory=list)
    grounding_score: float = Field(ge=0.0, le=1.0)
    factual_correctness_score: float = Field(ge=0.0, le=1.0)
    refusal_score: float = Field(ge=0.0, le=1.0)
    contract_compliance_score: float = Field(ge=0.0, le=1.0)
    overall_score: float = Field(ge=0.0, le=1.0)
    passed: bool
    deterministic_checks: Dict[str, Any] = Field(default_factory=dict)
    llm_judge_notes: str = ""
    failure_explanation: str = ""
    latency_ms: float = 0.0


class Scorecard(BaseModel):
    """Aggregate scorecard for an evaluation pass."""

    iteration: int
    total_cases: int
    passed_cases: int
    pass_rate: float = Field(ge=0.0, le=1.0)
    avg_grounding: float = Field(ge=0.0, le=1.0)
    avg_factual_correctness: float = Field(ge=0.0, le=1.0)
    avg_refusal_accuracy: float = Field(ge=0.0, le=1.0)
    avg_contract_compliance: float = Field(ge=0.0, le=1.0)
    overall_score: float = Field(ge=0.0, le=1.0)
    by_type_pass_rate: Dict[str, float] = Field(default_factory=dict)
    case_scores: List[CaseScore] = Field(default_factory=list)
