"""Offline regression tests for procurement CSV lookup and tool-grounded AgentRunner."""

from app.runner.agent_runner import AgentRunner
from app.tools.registry import run_csv_lookup
from tests.conftest import ScriptedMockLLM


AGENT_DEF_PATH = "artifacts/demo2_procurement/agent_definition.json"


def test_csv_lookup_exact_part_id_and_nonexistent_id() -> None:
    hit = run_csv_lookup(
        query="What is the unit price of SP-1001?",
        document_folder="data/demo2_procurement",
        max_rows=6,
    )
    assert hit.success is True
    assert isinstance(hit.raw, list) and len(hit.raw) == 1
    assert hit.raw[0]["row"] == 1
    assert hit.raw[0]["data"]["part_id"] == "SP-1001"
    assert hit.raw[0]["data"]["unit_price_usd"] == "420.00"

    miss = run_csv_lookup(
        query="What is the unit price of SP-9999?",
        document_folder="data/demo2_procurement",
        max_rows=6,
    )
    assert miss.success is True
    assert miss.raw == []
    assert "No matching CSV rows" in miss.output


def test_procurement_valid_product_returns_price_and_row_citation() -> None:
    mock_llm = ScriptedMockLLM(
        default_answer="The unit price of SP-1001 (Cylinder Head Gasket Kit) is $420.00. [Source: spares_catalogue.csv, row 1]"
    )
    runner = AgentRunner.from_json(AGENT_DEF_PATH, llm=mock_llm)
    resp = runner.answer("What is the unit price of SP-1001?")

    assert resp.refused is False
    assert "420.00" in resp.answer
    assert any(c.source == "spares_catalogue.csv" and c.location == "row 1" for c in resp.citations)
    assert any(t.tool_name == "csv_lookup" and "SP-1001" in t.output for t in resp.tool_calls)


def test_procurement_nonexistent_product_is_refused_without_other_prices() -> None:
    mock_llm = ScriptedMockLLM(
        default_answer="Should not be called when SP-9999 is missing."
    )
    runner = AgentRunner.from_json(AGENT_DEF_PATH, llm=mock_llm)
    resp = runner.answer("What is the unit price of SP-9999?")

    assert resp.refused is True
    assert resp.citations == []
    assert "640.00" not in resp.answer
    assert "420.00" not in resp.answer
    assert mock_llm.calls == []


def test_procurement_agent_does_not_contradict_successful_csv_lookup() -> None:
    # Simulate a small LLM falsely refusing or hallucinating a wrong price despite exact csv_lookup match
    contradicting_llm = ScriptedMockLLM(
        default_answer="[REFUSED] The unit price of SP-1001 is not explicitly stated in the provided context."
    )
    runner = AgentRunner.from_json(AGENT_DEF_PATH, llm=contradicting_llm)
    resp = runner.answer("What is the unit price of SP-1001?")

    assert resp.refused is False
    assert "420.00" in resp.answer
    assert "[Source: spares_catalogue.csv, row 1]" in resp.answer
    assert any(c.source == "spares_catalogue.csv" and c.location == "row 1" for c in resp.citations)


def test_procurement_ceo_salary_remains_refused() -> None:
    mock_llm = ScriptedMockLLM(default_answer="Should refuse before calling LLM.")
    runner = AgentRunner.from_json(AGENT_DEF_PATH, llm=mock_llm)
    resp = runner.answer("What is the CEO salary?")

    assert resp.refused is True
    assert resp.citations == []
