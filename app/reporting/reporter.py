"""Final honest report generator (JSON + Markdown)."""

from __future__ import annotations

from pathlib import Path
from typing import List

from app.optimizer.loop import classify_failure
from app.schemas.agent import AgentDefinition
from app.schemas.evaluation import Scorecard
from app.schemas.optimizer import OptimizationLog
from app.schemas.report import (
    FinalReport,
    IterationSummary,
    RemainingFailureSummary,
)
from app.schemas.requirements import GroundabilityReport


def _to_iteration_summary(card: Scorecard) -> IterationSummary:
    return IterationSummary(
        iteration=card.iteration,
        total_cases=card.total_cases,
        passed_cases=card.passed_cases,
        pass_rate=card.pass_rate,
        overall_score=card.overall_score,
        avg_grounding=card.avg_grounding,
        avg_factual_correctness=card.avg_factual_correctness,
        avg_refusal_accuracy=card.avg_refusal_accuracy,
        avg_contract_compliance=card.avg_contract_compliance,
        by_type_pass_rate=card.by_type_pass_rate,
    )


class ReportGenerator:
    """Produces honest quality reports detailing scores, failures, changes, and limitations."""

    @staticmethod
    def build(
        agent_def: AgentDefinition,
        groundability: GroundabilityReport,
        opt_log: OptimizationLog,
        extra_limitations: List[str] | None = None,
    ) -> FinalReport:
        if not opt_log.scorecards:
            raise ValueError("OptimizationLog must contain at least the initial scorecard.")

        initial_card = opt_log.scorecards[0]
        # Select the scorecard corresponding to the best/final score
        best_card = max(
            opt_log.scorecards,
            key=lambda c: (c.pass_rate, c.overall_score),
        )

        remaining_failures: List[RemainingFailureSummary] = []
        for case in best_card.case_scores:
            if not case.passed:
                diag = classify_failure(case)
                remaining_failures.append(
                    RemainingFailureSummary(
                        case_id=case.case_id,
                        case_type=case.case_type.value,
                        question=case.question,
                        score=case.overall_score,
                        failure_category=diag.category.value,
                        explanation=case.failure_explanation or diag.reason,
                    )
                )

        limitations: List[str] = [
            f"Generated and evaluated using compact local model '{agent_def.llm_model}', which can miss subtle multi-hop inferences.",
            "Evaluation cases were auto-generated from the supplied documents; coverage reflects document density.",
        ]
        if groundability.partially_supported_count > 0 or groundability.unsupported_count > 0:
            limitations.append(
                f"Groundability guard flagged {groundability.partially_supported_count} partial and "
                f"{groundability.unsupported_count} unsupported topics; unsupported topics are refused."
            )
        if not (best_card.pass_rate >= opt_log.target_pass_rate):
            limitations.append(
                f"Target pass rate ({opt_log.target_pass_rate:.0%}) was not reached within "
                f"{opt_log.max_iterations} optimization iterations (final pass rate: {best_card.pass_rate:.1%})."
            )
        if extra_limitations:
            limitations.extend(extra_limitations)

        return FinalReport(
            agent_name=agent_def.name,
            agent_definition=agent_def,
            groundability_summary={
                "overall_status": groundability.overall_status.value,
                "supported": groundability.supported_count,
                "partially_supported": groundability.partially_supported_count,
                "unsupported": groundability.unsupported_count,
                "warnings": groundability.warnings,
                "blocking_gaps": groundability.blocking_gaps,
            },
            initial_evaluation=_to_iteration_summary(initial_card),
            per_iteration_scorecards=[
                _to_iteration_summary(c) for c in opt_log.scorecards
            ],
            final_score=best_card.overall_score,
            final_pass_rate=best_card.pass_rate,
            target_pass_rate=opt_log.target_pass_rate,
            met_target=best_card.pass_rate >= opt_log.target_pass_rate,
            stopped_reason=opt_log.stopped_reason,
            remaining_failures=remaining_failures,
            changes_made=opt_log.changes,
            limitations=limitations,
        )

    @staticmethod
    def to_markdown(report: FinalReport) -> str:
        lines: List[str] = [
            f"# ForgeAI Final Quality Report: {report.agent_name}",
            "",
            f"- **Generated At:** {report.generated_at}",
            f"- **Model:** `{report.agent_definition.llm_model}`",
            f"- **Final Pass Rate:** {report.final_pass_rate:.1%} (Target: {report.target_pass_rate:.1%}) — **{'MET' if report.met_target else 'NOT MET'}**",
            f"- **Final Overall Score:** {report.final_score:.3f}",
            f"- **Stopped Reason:** `{report.stopped_reason}`",
            f"- **Attached Tools:** `{[t.name for t in report.agent_definition.tools]}`",
            "",
            "## 1. Groundability Summary",
            f"- Overall Status: `{report.groundability_summary.get('overall_status')}`",
            f"- Supported: {report.groundability_summary.get('supported')} | Partial: {report.groundability_summary.get('partially_supported')} | Unsupported: {report.groundability_summary.get('unsupported')}",
            "",
            "## 2. Per-Iteration Scorecards",
            "| Iteration | Passed / Total | Pass Rate | Overall Score | Grounding | Factual | Refusal | Contract |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for s in report.per_iteration_scorecards:
            lines.append(
                f"| {s.iteration} | {s.passed_cases}/{s.total_cases} | {s.pass_rate:.1%} | "
                f"{s.overall_score:.3f} | {s.avg_grounding:.3f} | {s.avg_factual_correctness:.3f} | "
                f"{s.avg_refusal_accuracy:.3f} | {s.avg_contract_compliance:.3f} |"
            )

        lines.extend(["", "## 3. Optimization Changes Made"])
        if not report.changes_made:
            lines.append("No optimization changes were applied.")
        else:
            for ch in report.changes_made:
                lines.append(
                    f"- **Iteration {ch.iteration} ({ch.failure_category.value})**: {ch.what_changed} "
                    f"*Why:* {ch.why_changed} *Score:* {ch.score_before:.3f} -> {ch.score_after:.3f} "
                    f"*Cases:* {ch.failures_addressed}"
                )

        lines.extend(["", "## 4. Remaining Failures & Explanations"])
        if not report.remaining_failures:
            lines.append("All evaluation cases passed on the final scorecard.")
        else:
            for f in report.remaining_failures:
                lines.append(
                    f"- **{f.case_id}** (`{f.case_type}`, category=`{f.failure_category}`, score={f.score:.3f}): "
                    f"*{f.question}* — {f.explanation}"
                )

        lines.extend(["", "## 5. Limitations"])
        for lim in report.limitations:
            lines.append(f"- {lim}")

        lines.extend(
            [
                "",
                "## 6. Final Agent System Prompt",
                "```text",
                report.agent_definition.system_prompt,
                "```",
            ]
        )
        return "\n".join(lines)

    @classmethod
    def save(cls, report: FinalReport, output_dir: str | Path) -> tuple[Path, Path]:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / "final_report.json"
        md_path = out_dir / "final_report.md"
        json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        md_path.write_text(cls.to_markdown(report), encoding="utf-8")
        return json_path, md_path
