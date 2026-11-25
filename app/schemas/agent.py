"""Schemas for declarative agent definition."""

from datetime import datetime, timezone
from typing import Any, Dict, List
from pydantic import BaseModel, Field
from app.schemas.requirements import OutputContract


class ChunkingConfig(BaseModel):
    """Document chunking parameters."""

    chunk_size: int = Field(default=600, ge=150, le=2500)
    chunk_overlap: int = Field(default=100, ge=0, le=600)
    csv_rows_per_chunk: int = Field(default=5, ge=1, le=50)


class RetrievalConfig(BaseModel):
    """Hybrid retrieval parameters."""

    top_k: int = Field(default=4, ge=1, le=15)
    min_score_threshold: float = Field(default=0.20, ge=0.0, le=0.95)
    hybrid_alpha: float = Field(
        default=0.65,
        ge=0.0,
        le=1.0,
        description="Weight for dense semantic score; (1 - hybrid_alpha) for lexical BM25",
    )
    embedding_model: str = Field(default="all-MiniLM-L6-v2")


class ToolSpec(BaseModel):
    """Declarative tool attachment inside AgentDefinition."""

    name: str
    description: str
    enabled: bool = True
    rationale: str = ""
    config: Dict[str, Any] = Field(default_factory=dict)


class RefusalBehavior(BaseModel):
    """Rules controlling refusal on unsupported or out-of-scope queries."""

    refuse_when_ungrounded: bool = True
    min_grounding_score: float = Field(default=0.20, ge=0.0, le=0.95)
    refusal_phrases: List[str] = Field(
        default_factory=lambda: [
            "cannot answer",
            "not covered in the provided documents",
            "insufficient information",
            "outside my scope",
            "do not have information",
        ]
    )
    limitation_prefix: str = (
        "Based on the available documents, I can only partially address this: "
    )
    strictness: str = Field(default="strict", description="strict | balanced")


class EvalConfig(BaseModel):
    """Evaluation settings attached to the agent definition."""

    min_cases: int = Field(default=20, ge=5)
    pass_threshold: float = Field(default=0.85, ge=0.1, le=1.0)
    judge_mode: str = Field(default="hybrid")


class AgentDefinition(BaseModel):
    """Complete declarative, factory-independent agent specification."""

    agent_id: str
    name: str
    version: int = 1
    description: str
    system_prompt: str
    document_folder: str
    document_sources: List[str] = Field(default_factory=list)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    tools: List[ToolSpec] = Field(default_factory=list)
    output_contract: OutputContract = Field(default_factory=OutputContract)
    refusal_behavior: RefusalBehavior = Field(default_factory=RefusalBehavior)
    eval_config: EvalConfig = Field(default_factory=EvalConfig)
    llm_model: str = Field(default="llama3.2:1b")
    temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
