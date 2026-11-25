"""Offline tests for generic AgentRunner, hybrid retrieval, citations, and refusal."""

from pathlib import Path

from app.runner.agent_runner import AgentRunner
from app.schemas.agent import AgentDefinition, ChunkingConfig, RetrievalConfig, ToolSpec
from scripts.generate_demo_data import generate_demo1_hr, generate_demo2_procurement
from tests.conftest import ScriptedMockLLM


def test_generic_runner_loads_json_retrieves_and_cites(tmp_path: Path) -> None:
    d1 = generate_demo1_hr()
    agent_def = AgentDefinition(
        agent_id="hr_test",
        name="HR Test Agent",
        description="Test HR agent",
        system_prompt="Answer from retrieved documents only.",
        document_folder=str(d1),
        document_sources=["leave_and_attendance_policy.pdf"],
        chunking=ChunkingConfig(chunk_size=450, chunk_overlap=60),
        retrieval=RetrievalConfig(top_k=3, min_score_threshold=0.15),
        tools=[],
    )
    def_path = tmp_path / "agent.json"
    def_path.write_text(agent_def.model_dump_json(indent=2), encoding="utf-8")

    mock_llm = ScriptedMockLLM(
        default_answer="Full-time shore staff accrue 22 paid annual leave days per calendar year."
    )
    runner = AgentRunner.from_json(def_path, llm=mock_llm)
    resp = runner.answer("How many annual leave days do shore staff accrue?")

    assert resp.refused is False
    assert "22" in resp.answer
    assert len(resp.citations) >= 1
    assert "[Source:" in resp.answer
    assert resp.tool_calls == []


def test_generic_runner_refuses_ungrounded_query(tmp_path: Path) -> None:
    d1 = generate_demo1_hr()
    agent_def = AgentDefinition(
        agent_id="hr_test_refuse",
        name="HR Test Refuse",
        description="Test HR refusal",
        system_prompt="Answer from retrieved documents only.",
        document_folder=str(d1),
        retrieval=RetrievalConfig(top_k=3, min_score_threshold=0.45),
        tools=[],
    )
    mock_llm = ScriptedMockLLM()
    runner = AgentRunner(agent_def, llm=mock_llm)
    resp = runner.answer("What is the quantum chromodynamics coupling constant?")

    assert resp.refused is True
    assert resp.citations == []


def test_generic_runner_executes_csv_and_calculator_tools() -> None:
    d2 = generate_demo2_procurement()
    agent_def = AgentDefinition(
        agent_id="proc_test",
        name="Procurement Test",
        description="Test procurement",
        system_prompt="Use retrieved context and tool outputs.",
        document_folder=str(d2),
        retrieval=RetrievalConfig(top_k=4, min_score_threshold=0.15),
        tools=[
            ToolSpec(name="csv_lookup", description="CSV lookup"),
            ToolSpec(name="calculator", description="Calculator"),
        ],
    )
    mock_llm = ScriptedMockLLM(
        default_answer="SP-1001 costs $420.00; 3 units with 18% surcharge cost $1,486.80."
    )
    runner = AgentRunner(agent_def, llm=mock_llm)
    resp = runner.answer("Calculate 3 * 420 * 1.18 for part SP-1001")

    used = {t.tool_name for t in resp.tool_calls}
    assert "csv_lookup" in used
    assert "calculator" in used
    assert any("1486.8" in t.output for t in resp.tool_calls)
