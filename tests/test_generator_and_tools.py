"""Offline tests for AgentDefinition validation and requirement-driven tool selection."""

from app.generator.agent_generator import AgentGenerator
from app.schemas.agent import AgentDefinition
from app.schemas.requirements import (
    GroundabilityReport,
    GroundabilityStatus,
    RequirementsDoc,
)
from app.tools.registry import get_default_registry
from app.tools.selector import select_tools
from app.ingestion.loader import inspect_folder
from scripts.generate_demo_data import generate_demo1_hr, generate_demo2_procurement


def test_hr_agent_does_not_receive_weather_or_csv_tools() -> None:
    d1 = generate_demo1_hr()
    summaries = inspect_folder(d1)
    reqs = RequirementsDoc(
        agent_name="HR Policy Assistant",
        brief="Answer HR policy questions on leave, remote work, and benefits for shore staff.",
        agent_purpose="Answer HR policy questions.",
        scope="HR policies",
        intended_audience="Shore staff",
        tone="professional",
        must_answer_topics=["annual leave", "sick leave", "remote work"],
        must_refuse_topics=["weather", "salaries"],
        required_tools=["public_http_api", "csv_lookup"],  # adversarial/noisy request
    )
    tools = select_tools(reqs, summaries)
    tool_names = {t.name for t in tools}
    assert "public_http_api" not in tool_names
    assert "csv_lookup" not in tool_names


def test_procurement_agent_receives_csv_and_calculator_not_weather() -> None:
    d2 = generate_demo2_procurement()
    summaries = inspect_folder(d2)
    reqs = RequirementsDoc(
        agent_name="Ship Spares Procurement Assistant",
        brief="Look up spare part prices, stock quantities, lead times, and calculate order totals with surcharges.",
        agent_purpose="Ship spares lookup and pricing calculation.",
        scope="Spares catalogue CSV and supplier PDFs",
        intended_audience="Fleet engineers and buyers",
        tone="concise",
        must_answer_topics=["spare part unit price", "stock quantity", "order total surcharge"],
    )
    tools = select_tools(reqs, summaries)
    tool_names = {t.name for t in tools}
    assert "csv_lookup" in tool_names
    assert "calculator" in tool_names
    assert "public_http_api" not in tool_names


def test_tool_registry_safe_calculator_and_date() -> None:
    reg = get_default_registry()
    assert set(reg.list_names()) >= {"csv_lookup", "calculator", "public_http_api", "current_date"}
    calc = reg.execute("calculator", expression="4 * 420 * 1.18")
    assert calc.success is True
    assert "1982.4" in calc.output

    bad_calc = reg.execute("calculator", expression="__import__('os').system('echo pwn')")
    assert bad_calc.success is False

    date_res = reg.execute("current_date")
    assert date_res.success is True
    assert len(date_res.output) >= 10


def test_agent_generator_saves_valid_definition(tmp_path) -> None:
    d1 = generate_demo1_hr()
    reqs = RequirementsDoc(
        agent_name="HR Assistant",
        brief="Answer HR policy questions on leave and remote work.",
        agent_purpose="HR Q&A",
        scope="HR policies",
        intended_audience="Shore staff",
        tone="professional",
        must_answer_topics=["annual leave"],
        must_refuse_topics=["salaries"],
    )
    report = GroundabilityReport(
        overall_status=GroundabilityStatus.SUPPORTED,
        can_proceed=True,
        supported_count=1,
    )
    gen = AgentGenerator(llm=None)
    agent_def = gen.generate(reqs, report, d1)
    saved = gen.save(agent_def, tmp_path / "agent_definition.json")
    reloaded = AgentDefinition.model_validate_json(saved.read_text(encoding="utf-8"))
    assert reloaded.name == "HR Assistant"
    assert len(reloaded.document_sources) == 3
