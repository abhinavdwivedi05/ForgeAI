"""FastAPI backend for ForgeAI factory and generic agent runner."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.config import get_settings
from app.factory import ForgeFactory, GroundabilityBlockedError
from app.llm.client import OllamaClient, OllamaUnavailableError
from app.runner.agent_runner import AgentRunner
from app.schemas.report import ChatResponse

app = FastAPI(
    title="ForgeAI — The Agent That Builds Agents",
    version="0.1.0",
    description="Autonomous factory that interviews, verifies groundability, generates, evaluates, optimizes, and runs grounded AI agents.",
)

_RUNNER_CACHE: Dict[str, AgentRunner] = {}


class BuildAgentRequest(BaseModel):
    brief: str = Field(..., min_length=10)
    document_folder: str
    output_dir: str
    answers: Optional[Dict[str, str]] = None
    unattended: bool = True
    min_eval_cases: int = Field(default=20, ge=5)
    max_opt_iterations: int = Field(default=3, ge=1, le=3)


class ChatRequest(BaseModel):
    agent_definition_path: str
    query: str = Field(..., min_length=1)


@app.get("/health")
def health() -> dict:
    """Check API and local Ollama availability."""
    settings = get_settings()
    client = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        timeout=settings.ollama_timeout,
    )
    try:
        ollama_status = client.check_health()
    except OllamaUnavailableError as exc:
        return {"status": "degraded", "ollama": "unavailable", "detail": str(exc)}
    return {"status": "ok", "ollama": ollama_status}


@app.post("/factory/build")
def build_agent(req: BuildAgentRequest) -> dict:
    """Run the complete ForgeAI factory pipeline end to end."""
    factory = ForgeFactory()
    try:
        artifacts = factory.run(
            brief=req.brief,
            document_folder=req.document_folder,
            output_dir=req.output_dir,
            answers=req.answers,
            unattended=req.unattended,
            min_eval_cases=req.min_eval_cases,
            max_opt_iterations=req.max_opt_iterations,
        )
        return {
            "status": "completed",
            "output_dir": str(artifacts.output_dir),
            "agent_name": artifacts.agent_definition.name,
            "tools": [t.name for t in artifacts.agent_definition.tools],
            "final_pass_rate": artifacts.final_report.final_pass_rate,
            "final_score": artifacts.final_report.final_score,
            "met_target": artifacts.final_report.met_target,
            "stopped_reason": artifacts.final_report.stopped_reason,
        }
    except OllamaUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except GroundabilityBlockedError as exc:
        raise HTTPException(
            status_code=422,
            detail={"message": str(exc), "groundability": exc.report.model_dump()},
        ) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/agent/chat", response_model=ChatResponse)
def chat_with_agent(req: ChatRequest) -> ChatResponse:
    """Execute a query against any generated AgentDefinition JSON."""
    def_path = str(Path(req.agent_definition_path).resolve())
    if not Path(def_path).exists():
        raise HTTPException(
            status_code=404,
            detail=f"AgentDefinition JSON not found: {req.agent_definition_path}",
        )
    try:
        if def_path not in _RUNNER_CACHE:
            _RUNNER_CACHE[def_path] = AgentRunner.from_json(def_path)
        runner = _RUNNER_CACHE[def_path]
        return runner.answer(req.query)
    except OllamaUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
