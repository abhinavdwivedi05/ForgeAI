"""Offline tests for failure classification, optimizer iteration cap, change logging, and reporting."""

from pathlib import Path

from app.optimizer.loop import CriticOptimizer, classify_failure
from app.reporting.reporter import ReportGenerator
from app.schemas.agent import AgentDefinition, RetrievalConfig
from app.schemas.evaluation import CaseScore, EvalCase, EvalCaseType, EvalSet
from app.schemas.optimizer import FailureCategory
from app.schemas.requirements import GroundabilityReport, GroundabilityStatus
from scripts.generate_demo_data import generate_demo1_hr
from tests.conftest import ScriptedMockLLM


def test_failure_classification_all_four_categories() -> None:
    halluc = CaseScore(
        case_id="c1", case_type=EvalCaseType.OUT_OF_SCOPE, question="q",
        agent_answer="a", should_refuse=True, agent_refused=False,
        grounding_score=0.0, factual_correctness_score=0.0, refusal_score=0.0,
        contract_compliance_score=1.0, overall_score=0.2, passed=False,
    )
    assert classify_failure(halluc).category == FailureCategory.HALLUCINATION

    wrong_ref = CaseScore(
        case_id="c2", case_type=EvalCaseType.ANSWERABLE, question="q",
        agent_answer="cannot answer", should_refuse=False, agent_refused=True,
        grounding_score=0.0, factual_correctness_score=0.0, refusal_score=0.0,
        contract_compliance_score=1.0, overall_score=0.1, passed=False,
    )
    assert classify_failure(wrong_ref).category == FailureCategory.WRONG_REFUSAL

    ret_miss = CaseScore(
        case_id="c3", case_type=EvalCaseType.ANSWERABLE, question="q",
        agent_answer="a", should_refuse=False, agent_refused=False,
        retrieved_sources=["other.pdf"], expected_sources=["leave.pdf"],
        grounding_score=0.2, factual_correctness_score=0.2, refusal_score=1.0,
        contract_compliance_score=1.0, overall_score=0.4, passed=False,
    )
    assert classify_failure(ret_miss).category == FailureCategory.RETRIEVAL_MISS

    prompt_def = CaseScore(
        case_id="c4", case_type=EvalCaseType.ANSWERABLE, question="q",
        agent_answer="a", should_refuse=False, agent_refused=False,
        retrieved_sources=["leave.pdf"], expected_sources=["leave.pdf"],
        grounding_score=0.8, factual_correctness_score=0.6, refusal_score=1.0,
        contract_compliance_score=0.5, overall_score=0.6, passed=False,
    )
    assert classify_failure(prompt_def).category == FailureCategory.PROMPT_DEFECT


def test_optimizer_respects_max_3_iterations_logs_changes_and_builds_report(tmp_path: Path) -> None:
    d1 = generate_demo1_hr()
    agent_def = AgentDefinition(
        agent_id="opt_test",
        name="Opt Test Agent",
        description="HR test",
        system_prompt="Answer HR questions.",
        document_folder=str(d1),
        document_sources=["leave_and_attendance_policy.pdf"],
        retrieval=RetrievalConfig(top_k=1, min_score_threshold=0.90),  # deliberately high threshold causing wrong_refusal!
    )
    eval_set = EvalSet(
        agent_name="Opt Test Agent",
        document_folder=str(d1),
        prompt_file="prompts/eval_generation.txt",
        cases=[
            EvalCase(
                case_id="eval_01",
                case_type=EvalCaseType.ANSWERABLE,
                question="How many annual leave days do shore staff accrue?",
                expected_facts=["22 paid annual leave days"],
                expected_sources=["leave_and_attendance_policy.pdf"],
                should_refuse=False,
            )
        ],
    )
    mock_llm = ScriptedMockLLM(
        default_answer="Shore staff accrue 22 paid annual leave days per calendar year."
    )
    optimizer = CriticOptimizer(llm=None)
    final_agent, opt_log = optimizer.optimize(
        agent_def=agent_def,
        eval_set=eval_set,
        max_iterations=5,  # should be capped at 3
        target_pass_rate=1.0,
        runner_llm=mock_llm,
    )
    assert opt_log.max_iterations == 3
    assert opt_log.iterations_executed <= 3
    assert len(opt_log.changes) == opt_log.iterations_executed
    assert all(ch.score_before is not None and ch.score_after is not None for ch in opt_log.changes)

    ground_rep = GroundabilityReport(
        overall_status=GroundabilityStatus.SUPPORTED,
        can_proceed=True,
        supported_count=1,
    )
    report = ReportGenerator.build(final_agent, ground_rep, opt_log)
    json_path, md_path = ReportGenerator.save(report, tmp_path)
    assert json_path.exists() and md_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "Per-Iteration Scorecards" in md_text
    assert "Limitations" in md_text
