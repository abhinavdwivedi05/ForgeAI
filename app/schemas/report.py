"""Schemas for runtime chat responses and final reporting."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from app.schemas.agent import AgentDefinition
from app.schemas.optimizer import OptimizationChange


class Citation(BaseModel):
    """Grounding citation attached to an answer."""

    source: str
    location: str
    snippet: str
    score: float


class ToolCallTrace(BaseModel):
    """Record of a tool invocation during agent execution."""

    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)
    output: str = ""


class ChatResponse(BaseModel):
    """Structured response produced by the generic AgentRunner."""

    answer: str
    citations: List[Citation] = Field(default_factory=list)
    refused: bool = False
    refusal_reason: Optional[str] = None
    tool_calls: List[ToolCallTrace] = Field(default_factory=list)
    contract_valid: bool = True
    latency_ms: float = 0.0


class IterationSummary(BaseModel):
    """Compact summary of one scorecard iteration for reporting."""

    iteration: int
    total_cases: int
    passed_cases: int
    pass_rate: float
    overall_score: float
    avg_grounding: float
    avg_factual_correctness: float
    avg_refusal_accuracy: float
    avg_contract_compliance: float
    by_type_pass_rate: Dict[str, float] = Field(default_factory=dict)


class RemainingFailureSummary(BaseModel):
    """Honest explanation of an unresolved eval failure."""

    case_id: str
    case_type: str
    question: str
    score: float
    failure_category: str
    explanation: str


class FinalReport(BaseModel):
    """Honest quality report required by Requirement 7."""

    agent_name: str
    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    agent_definition: AgentDefinition
    groundability_summary: Dict[str, Any] = Field(default_factory=dict)
    initial_evaluation: IterationSummary
    per_iteration_scorecards: List[IterationSummary] = Field(default_factory=list)
    final_score: float
    final_pass_rate: float
    target_pass_rate: float
    met_target: bool
    stopped_reason: str
    remaining_failures: List[RemainingFailureSummary] = Field(default_factory=list)
    changes_made: List[OptimizationChange] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
