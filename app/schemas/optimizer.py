"""Schemas for failure diagnosis and the critic-optimizer loop."""

from enum import Enum
from typing import Any, Dict, List
from pydantic import BaseModel, Field
from app.schemas.evaluation import Scorecard


class FailureCategory(str, Enum):
    """Exact four failure categories required by Requirement 6."""

    RETRIEVAL_MISS = "retrieval_miss"
    PROMPT_DEFECT = "prompt_defect"
    HALLUCINATION = "hallucination"
    WRONG_REFUSAL = "wrong_refusal"


class FailureDiagnosis(BaseModel):
    """Classification of a single failed eval case."""

    case_id: str
    category: FailureCategory
    reason: str
    suggested_fix_target: str


class OptimizationChange(BaseModel):
    """Logged targeted change in one optimizer iteration."""

    iteration: int
    failure_category: FailureCategory
    what_changed: str
    why_changed: str
    failures_addressed: List[str] = Field(default_factory=list)
    score_before: float
    score_after: float
    patch_details: Dict[str, Any] = Field(default_factory=dict)


class OptimizationLog(BaseModel):
    """Full optimization trace across <= 3 iterations."""

    max_iterations: int = 3
    target_pass_rate: float = 0.85
    iterations_executed: int = 0
    stopped_reason: str = ""
    initial_score: float = 0.0
    final_score: float = 0.0
    scorecards: List[Scorecard] = Field(default_factory=list)
    diagnoses_by_iteration: Dict[int, List[FailureDiagnosis]] = Field(
        default_factory=dict
    )
    changes: List[OptimizationChange] = Field(default_factory=list)
