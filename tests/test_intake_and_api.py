"""Offline tests for IntakeInterviewer (<=5 questions) and FastAPI routes."""

import json
from fastapi.testclient import TestClient

from app.intake.interviewer import IntakeInterviewer
from app.main import app
from scripts.generate_demo_data import generate_demo1_hr
from tests.conftest import ScriptedMockLLM


def test_intake_interviewer_caps_at_5_questions_and_builds_requirements() -> None:
    d1 = generate_demo1_hr()
    seven_qs = {
        "missing_requirements_notes": ["Tone not specified", "Refusal boundary missing"],
        "questions": [
            {"id": f"q{i}", "question": f"Clarifying question {i}?", "reason": "clarity"}
            for i in range(1, 8)
        ],
    }
    extracted = {
        "agent_name": "HR Shore Assistant",
        "agent_purpose": "Answer shore staff HR policy questions.",
        "scope": "Leave, remote work, and benefits policies.",
        "intended_audience": "Shore staff",
        "tone": "professional and concise",
        "must_answer_topics": ["annual leave", "sick leave", "remote work"],
        "must_refuse_topics": ["personal salary"],
        "required_tools": [],
        "output_contract": {
            "format": "structured_markdown",
            "required_sections": ["Answer", "Citations"],
            "citation_style": "[Source: <filename>, <location>]",
            "max_words": 200,
            "refusal_message_template": "Cannot answer from provided HR policies.",
        },
    }
    mock_llm = ScriptedMockLLM(
        responses={
            "Generate between 2 and 5 clarifying": json.dumps(seven_qs),
            "Synthesize the complete structured requirements": json.dumps(extracted),
        }
    )
    interviewer = IntakeInterviewer(llm=mock_llm)
    reqs = interviewer.run_dialogue(
        brief="I need an HR policy assistant for shore staff.",
        document_folder=d1,
        unattended=True,
    )
    assert len(reqs.clarifying_qa) <= 5
    assert reqs.agent_name == "HR Shore Assistant"
    assert len(reqs.available_knowledge_sources) == 3
    assert "annual leave" in reqs.must_answer_topics


def test_fastapi_missing_agent_returns_404() -> None:
    client = TestClient(app)
    resp = client.post(
        "/agent/chat",
        json={"agent_definition_path": "nonexistent/agent.json", "query": "hello"},
    )
    assert resp.status_code == 404
