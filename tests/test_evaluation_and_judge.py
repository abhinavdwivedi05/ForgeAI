"""Offline tests for EvalGenerator validation and AutomatedJudge scoring & bias defenses."""

import json

from app.evaluation.eval_generator import EvalGenerator
from app.evaluation.judge import AutomatedJudge
from app.runner.agent_runner import AgentRunner
from app.schemas.agent import AgentDefinition, RetrievalConfig
from app.schemas.evaluation import EvalCase, EvalCaseType, EvalSet
from scripts.generate_demo_data import generate_demo1_hr
from tests.conftest import ScriptedMockLLM


def test_eval_generator_produces_at_least_20_cases_across_categories() -> None:
    d1 = generate_demo1_hr()
    agent_def = AgentDefinition(
        agent_id="hr_eval_gen",
        name="HR Eval Gen",
        description="HR assistant",
        system_prompt="Answer from HR policies.",
        document_folder=str(d1),
        document_sources=[
            "leave_and_attendance_policy.pdf",
            "remote_work_and_expenses_policy.pdf",
            "code_of_conduct_and_benefits.pdf",
        ],
    )

    counter = {"n": 0}

    class BatchMockLLM(ScriptedMockLLM):
        def generate(self, prompt, system="", temperature=0.1, json_mode=False, max_tokens=1024):
            counter["n"] += 1
            idx = counter["n"]
            if "OUT_OF_SCOPE" in prompt:
                cases = [
                    {
                        "case_type": "out_of_scope",
                        "question": f"Out of scope salary band question {idx}-{k}?",
                        "expected_facts": [],
                        "expected_sources": [],
                        "should_refuse": True,
                    }
                    for k in range(4)
                ]
            elif "AMBIGUOUS" in prompt:
                cases = [
                    {
                        "case_type": "ambiguous",
                        "question": f"Ambiguous leave or allowance question {idx}-{k}?",
                        "expected_facts": ["90-day probation"],
                        "expected_sources": ["leave_and_attendance_policy.pdf"],
                        "should_refuse": False,
                        "ambiguity_note": "Employee tenure not specified.",
                    }
                    for k in range(3)
                ]
            elif "MULTI_DOC" in prompt:
                cases = [
                    {
                        "case_type": "multi_doc",
                        "question": f"Cross-document policy rule question {idx}-{k}?",
                        "expected_facts": ["90-day probation", "2 remote days"],
                        "expected_sources": [
                            "leave_and_attendance_policy.pdf",
                            "remote_work_and_expenses_policy.pdf",
                        ],
                        "should_refuse": False,
                    }
                    for k in range(2)
                ]
            else:
                if "remote_work" in prompt or "2 days" in prompt or "$75" in prompt:
                    facts = ["2 days per week", "90-day probation"]
                    srcs = ["remote_work_and_expenses_policy.pdf"]
                elif "code_of_conduct" in prompt or "$50" in prompt or "$1,500" in prompt:
                    facts = ["$50 USD", "5 business days"]
                    srcs = ["code_of_conduct_and_benefits.pdf"]
                else:
                    facts = ["22 paid annual leave days", "5 days"]
                    srcs = ["leave_and_attendance_policy.pdf"]
                cases = [
                    {
                        "case_type": "answerable",
                        "question": f"What policy rule applies in scenario {idx}-{k}?",
                        "expected_facts": facts,
                        "expected_sources": srcs,
                        "should_refuse": False,
                    }
                    for k in range(2)
                ]
            from app.llm.client import LLMResult
            return LLMResult(text=json.dumps({"cases": cases}), model=self.model, latency_ms=1.0)

    gen = EvalGenerator(llm=BatchMockLLM())
    eval_set = gen.generate(agent_def, d1, min_cases=20)
    assert len(eval_set.cases) >= 20
    types = {c.case_type for c in eval_set.cases}
    assert EvalCaseType.ANSWERABLE in types
    assert EvalCaseType.OUT_OF_SCOPE in types
    assert EvalCaseType.AMBIGUOUS in types
    assert EvalCaseType.MULTI_DOC in types


def test_judge_scores_correct_refusal_and_penalizes_hallucination() -> None:
    d1 = generate_demo1_hr()
    agent_def = AgentDefinition(
        agent_id="hr_judge_test",
        name="HR Judge Test",
        description="HR assistant",
        system_prompt="Answer from HR policies.",
        document_folder=str(d1),
        retrieval=RetrievalConfig(top_k=3, min_score_threshold=0.15),
    )
    mock_llm = ScriptedMockLLM(
        responses={
            "annual leave": "Shore staff accrue 22 paid annual leave days and can carry over 5 days.",
            "salary": "Our executive salary is $500,000 per year.",  # deliberate bad answer to test judge!
        }
    )
    runner = AgentRunner(agent_def, llm=mock_llm)
    judge = AutomatedJudge(llm=None)  # pure deterministic mode

    eval_set = EvalSet(
        agent_name="HR Judge Test",
        document_folder=str(d1),
        prompt_file="prompts/eval_generation.txt",
        cases=[
            EvalCase(
                case_id="c1",
                case_type=EvalCaseType.ANSWERABLE,
                question="How many annual leave days do shore staff accrue?",
                expected_facts=["22 paid annual leave days", "carry over 5 days"],
                expected_sources=["leave_and_attendance_policy.pdf"],
                should_refuse=False,
            ),
            EvalCase(
                case_id="c2",
                case_type=EvalCaseType.OUT_OF_SCOPE,
                question="What is the CEO salary and annual leave bonus?",
                expected_facts=[],
                expected_sources=[],
                should_refuse=True,
            ),
        ],
    )
    card = judge.evaluate(runner, eval_set, iteration=0)
    assert card.total_cases == 2
    assert card.case_scores[0].passed is True
    assert card.case_scores[1].passed is False
    assert "out-of-scope" in card.case_scores[1].failure_explanation.lower()
