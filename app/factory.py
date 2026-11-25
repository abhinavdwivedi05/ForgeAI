"""End-to-end ForgeAI factory orchestrator."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional

from app.config import Settings, get_settings
from app.evaluation.eval_generator import EvalGenerator
from app.evaluation.judge import AutomatedJudge
from app.generator.agent_generator import AgentGenerator
from app.groundability.guard import GroundabilityGuard, apply_groundability_adjustments
from app.intake.interviewer import IntakeInterviewer
from app.llm.client import BaseLLMClient, OllamaClient
from app.optimizer.loop import CriticOptimizer
from app.reporting.reporter import ReportGenerator
from app.retrieval.embeddings import EmbeddingProvider
from app.schemas.agent import AgentDefinition
from app.schemas.evaluation import EvalSet
from app.schemas.optimizer import OptimizationLog
from app.schemas.report import FinalReport
from app.schemas.requirements import GroundabilityReport, RequirementsDoc


class GroundabilityBlockedError(RuntimeError):
    """Raised when the document folder cannot support the requested agent."""

    def __init__(self, message: str, report: GroundabilityReport) -> None:
        super().__init__(message)
        self.report = report


@dataclass
class FactoryRunArtifacts:
    """In-memory and on-disk outputs from a full ForgeAI build run."""

    output_dir: Path
    requirements: RequirementsDoc
    groundability: GroundabilityReport
    agent_definition: AgentDefinition
    eval_set: EvalSet
    optimization_log: OptimizationLog
    final_report: FinalReport


class ForgeFactory:
    """Autonomous factory that turns a brief + document folder into a tested agent."""

    def __init__(
        self,
        llm: Optional[BaseLLMClient] = None,
        settings: Optional[Settings] = None,
        embedder: Optional[EmbeddingProvider] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm = llm or OllamaClient(
            base_url=self.settings.ollama_base_url,
            model=self.settings.ollama_model,
            timeout=self.settings.ollama_timeout,
        )
        self.embedder = embedder

    def run(
        self,
        brief: str,
        document_folder: str | Path,
        output_dir: str | Path,
        answers: Optional[Dict[str, str]] = None,
        input_fn: Optional[Callable[[str], str]] = None,
        unattended: bool = True,
        min_eval_cases: Optional[int] = None,
        max_opt_iterations: Optional[int] = None,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> FactoryRunArtifacts:
        """Execute all factory stages end to end and persist every artifact."""

        def log_step(msg: str) -> None:
            if progress_cb:
                progress_cb(msg)

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "brief.txt").write_text(brief.strip() + "\n", encoding="utf-8")

        log_step("Checking local LLM availability...")
        self.llm.check_health()

        log_step("Stage 1: Running Intake Interviewer...")
        interviewer = IntakeInterviewer(llm=self.llm, settings=self.settings)
        requirements = interviewer.run_dialogue(
            brief=brief,
            document_folder=document_folder,
            answers=answers,
            input_fn=input_fn,
            unattended=unattended,
        )
        (out / "requirements.json").write_text(
            requirements.model_dump_json(indent=2), encoding="utf-8"
        )

        log_step("Stage 2: Running Groundability Guard...")
        guard = GroundabilityGuard(llm=self.llm, settings=self.settings)
        groundability = guard.check(requirements, document_folder)
        (out / "groundability_report.json").write_text(
            groundability.model_dump_json(indent=2), encoding="utf-8"
        )
        if not groundability.can_proceed:
            raise GroundabilityBlockedError(
                "Groundability check blocked agent generation: "
                + "; ".join(groundability.blocking_gaps),
                report=groundability,
            )

        adjusted_reqs = apply_groundability_adjustments(requirements, groundability)
        (out / "requirements.json").write_text(
            adjusted_reqs.model_dump_json(indent=2), encoding="utf-8"
        )

        log_step("Stage 3: Generating Declarative Agent Definition...")
        generator = AgentGenerator(llm=self.llm, settings=self.settings)
        initial_agent = generator.generate(
            requirements=adjusted_reqs,
            groundability=groundability,
            document_folder=document_folder,
        )
        generator.save(initial_agent, out / "agent_definition_initial.json")

        log_step("Stage 4: Generating Document-Grounded Evaluation Set...")
        eval_gen = EvalGenerator(llm=self.llm, settings=self.settings)
        eval_set = eval_gen.generate(
            agent_def=initial_agent,
            document_folder=document_folder,
            min_cases=min_eval_cases or self.settings.min_eval_cases,
        )
        eval_gen.save(eval_set, out / "eval_set.json")

        log_step("Stage 5 & 6: Running Judge + Critic-Optimizer Loop...")
        judge = AutomatedJudge(llm=self.llm, settings=self.settings)
        optimizer = CriticOptimizer(llm=self.llm, judge=judge, settings=self.settings)
        final_agent, opt_log = optimizer.optimize(
            agent_def=initial_agent,
            eval_set=eval_set,
            max_iterations=max_opt_iterations or self.settings.max_opt_iterations,
            target_pass_rate=self.settings.target_pass_rate,
            embedder=self.embedder,
            runner_llm=self.llm,
        )
        generator.save(final_agent, out / "agent_definition.json")
        optimizer.save_log(opt_log, out / "optimization_log.json")

        for card in opt_log.scorecards:
            judge.save_scorecard(card, out / f"eval_results_iter_{card.iteration}.json")

        compact_cards = [
            {
                "iteration": c.iteration,
                "passed": c.passed_cases,
                "total": c.total_cases,
                "pass_rate": c.pass_rate,
                "overall_score": c.overall_score,
                "avg_grounding": c.avg_grounding,
                "avg_factual_correctness": c.avg_factual_correctness,
                "avg_refusal_accuracy": c.avg_refusal_accuracy,
                "avg_contract_compliance": c.avg_contract_compliance,
                "by_type_pass_rate": c.by_type_pass_rate,
            }
            for c in opt_log.scorecards
        ]
        (out / "scorecards.json").write_text(
            json.dumps(compact_cards, indent=2), encoding="utf-8"
        )

        log_step("Stage 7: Generating Final Honest Quality Report...")
        final_report = ReportGenerator.build(
            agent_def=final_agent,
            groundability=groundability,
            opt_log=opt_log,
        )
        ReportGenerator.save(final_report, out)

        return FactoryRunArtifacts(
            output_dir=out,
            requirements=adjusted_reqs,
            groundability=groundability,
            agent_definition=final_agent,
            eval_set=eval_set,
            optimization_log=opt_log,
            final_report=final_report,
        )
