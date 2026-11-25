"""Critic-optimizer loop: diagnoses failures, applies targeted patches, logs before/after scores."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import List, Optional, Tuple
from pydantic import BaseModel

from app.config import Settings, get_settings
from app.evaluation.judge import AutomatedJudge
from app.llm.client import BaseLLMClient
from app.retrieval.embeddings import EmbeddingProvider
from app.runner.agent_runner import AgentRunner
from app.schemas.agent import AgentDefinition
from app.schemas.evaluation import CaseScore, EvalSet, Scorecard
from app.schemas.optimizer import (
    FailureCategory,
    FailureDiagnosis,
    OptimizationChange,
    OptimizationLog,
)


class _OptimizerPatchPayload(BaseModel):
    rationale: str = ""
    prompt_addition: str = ""


def classify_failure(case: CaseScore) -> FailureDiagnosis:
    """Deterministically classify a failed CaseScore into one of the 4 required categories."""
    if case.should_refuse and not case.agent_refused:
        return FailureDiagnosis(
            case_id=case.case_id,
            category=FailureCategory.HALLUCINATION,
            reason="Agent answered an out-of-scope query instead of refusing.",
            suggested_fix_target="Raise min_score_threshold and tighten refusal rules.",
        )

    if not case.should_refuse and case.agent_refused:
        return FailureDiagnosis(
            case_id=case.case_id,
            category=FailureCategory.WRONG_REFUSAL,
            reason="Agent falsely refused an answerable question.",
            suggested_fix_target="Lower min_score_threshold or clarify refusal conditions in prompt.",
        )

    expected_set = set(case.expected_sources)
    retrieved_set = set(case.retrieved_sources)
    if expected_set and not expected_set.issubset(retrieved_set):
        return FailureDiagnosis(
            case_id=case.case_id,
            category=FailureCategory.RETRIEVAL_MISS,
            reason=f"Expected source(s) {sorted(expected_set)} missing from retrieved {sorted(retrieved_set)}.",
            suggested_fix_target="Increase top_k, adjust chunking/hybrid_alpha, and rebuild index.",
        )

    if case.grounding_score < 0.45:
        return FailureDiagnosis(
            case_id=case.case_id,
            category=FailureCategory.RETRIEVAL_MISS,
            reason=f"Low grounding score ({case.grounding_score}) indicates weak evidence retrieval.",
            suggested_fix_target="Increase top_k and tune hybrid retrieval weights.",
        )

    if case.factual_correctness_score < 0.45 and case.contract_compliance_score >= 0.8:
        return FailureDiagnosis(
            case_id=case.case_id,
            category=FailureCategory.HALLUCINATION,
            reason="Relevant sources were retrieved, but answer facts diverged from expected document facts.",
            suggested_fix_target="Strengthen strict fact-copying and anti-fabrication prompt rules.",
        )

    return FailureDiagnosis(
        case_id=case.case_id,
        category=FailureCategory.PROMPT_DEFECT,
        reason="Retrieved evidence covered the source, but formatting, synthesis, or clarity failed.",
        suggested_fix_target="Refine system_prompt instructions for concise synthesis and citations.",
    )


class CriticOptimizer:
    """Runs up to 3 targeted optimization iterations over an AgentDefinition."""

    MAX_ITERATIONS = 3

    def __init__(
        self,
        llm: Optional[BaseLLMClient] = None,
        judge: Optional[AutomatedJudge] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.llm = llm
        self.settings = settings or get_settings()
        self.judge = judge or AutomatedJudge(llm=llm, settings=self.settings)

    def _load_prompt(self) -> str:
        path = self.settings.prompts_dir / "optimizer.txt"
        return path.read_text(encoding="utf-8")

    def _ask_targeted_prompt_patch(
        self,
        category: FailureCategory,
        failing_cases: List[CaseScore],
    ) -> str:
        if self.llm is None:
            return ""
        summary = "\n".join(
            f"- [{c.case_id}] Q: {c.question} | Expected: {c.expected_facts[:2]} | Reason: {c.failure_explanation}"
            for c in failing_cases[:4]
        )
        prompt = (
            f"DOMINANT FAILURE CATEGORY: {category.value}\n"
            f"FAILED CASES:\n{summary}\n\n"
            "Propose a concise targeted instruction addition (1-3 sentences)."
        )
        try:
            payload = self.llm.generate_json(
                prompt=prompt,
                schema_model=_OptimizerPatchPayload,
                system=self._load_prompt(),
                temperature=0.1,
                retries=1,
            )
            return payload.prompt_addition.strip()
        except Exception:  # noqa: BLE001
            return ""

    def _apply_targeted_patch(
        self,
        agent_def: AgentDefinition,
        category: FailureCategory,
        failing_cases: List[CaseScore],
    ) -> Tuple[AgentDefinition, str, str, dict]:
        """Apply a targeted patch (never a full regeneration) and describe it."""
        patched = agent_def.model_copy(deep=True)
        patched.version = agent_def.version + 1
        patch_details: dict = {}

        if category == FailureCategory.RETRIEVAL_MISS:
            old_k = patched.retrieval.top_k
            old_alpha = patched.retrieval.hybrid_alpha
            old_chunk = patched.chunking.chunk_size
            patched.retrieval.top_k = min(10, old_k + 2)
            patched.retrieval.hybrid_alpha = max(0.35, round(old_alpha - 0.10, 2))
            patched.chunking.chunk_size = min(800, old_chunk + 100)
            what = (
                f"Increased retrieval.top_k ({old_k} -> {patched.retrieval.top_k}), "
                f"adjusted hybrid_alpha ({old_alpha} -> {patched.retrieval.hybrid_alpha}), "
                f"and increased chunk_size ({old_chunk} -> {patched.chunking.chunk_size})."
            )
            why = "Failed cases missed expected source documents during retrieval."
            patch_details = {
                "top_k": [old_k, patched.retrieval.top_k],
                "hybrid_alpha": [old_alpha, patched.retrieval.hybrid_alpha],
                "chunk_size": [old_chunk, patched.chunking.chunk_size],
            }

        elif category == FailureCategory.WRONG_REFUSAL:
            old_thresh = patched.retrieval.min_score_threshold
            patched.retrieval.min_score_threshold = max(0.08, round(old_thresh - 0.06, 2))
            patched.refusal_behavior.min_grounding_score = patched.retrieval.min_score_threshold
            addition = self._ask_targeted_prompt_patch(category, failing_cases) or (
                "If retrieved chunks or tool outputs contain partial or relevant facts for the question, "
                "answer using those exact facts and note any missing scope instead of refusing outright."
            )
            patched.system_prompt = f"{patched.system_prompt}\n\n[OPT-FIX WRONG_REFUSAL]: {addition}"
            what = (
                f"Lowered retrieval.min_score_threshold ({old_thresh} -> {patched.retrieval.min_score_threshold}) "
                "and added partial-evidence answering guidance to system_prompt."
            )
            why = "Agent falsely refused answerable queries."
            patch_details = {
                "min_score_threshold": [old_thresh, patched.retrieval.min_score_threshold],
                "prompt_addition": addition,
            }

        elif category == FailureCategory.HALLUCINATION:
            old_thresh = patched.retrieval.min_score_threshold
            patched.retrieval.min_score_threshold = min(0.38, round(old_thresh + 0.05, 2))
            patched.refusal_behavior.min_grounding_score = patched.retrieval.min_score_threshold
            patched.temperature = 0.0
            addition = self._ask_targeted_prompt_patch(category, failing_cases) or (
                "CRITICAL VERIFICATION: Before stating any number, policy rule, price, or entity, "
                "verify it appears verbatim in RETRIEVED CONTEXT or TOOL OUTPUTS. If absent, refuse immediately."
            )
            patched.system_prompt = f"{patched.system_prompt}\n\n[OPT-FIX HALLUCINATION]: {addition}"
            what = (
                f"Raised min_score_threshold ({old_thresh} -> {patched.retrieval.min_score_threshold}), "
                "set temperature=0.0, and appended verbatim verification constraint."
            )
            why = "Agent answered out-of-scope queries or stated unsupported facts."
            patch_details = {
                "min_score_threshold": [old_thresh, patched.retrieval.min_score_threshold],
                "temperature": [agent_def.temperature, 0.0],
                "prompt_addition": addition,
            }

        else:  # PROMPT_DEFECT
            patched.temperature = 0.05
            addition = self._ask_targeted_prompt_patch(category, failing_cases) or (
                "FORMAT & SYNTHESIS RULE: Combine relevant facts across all retrieved sources into a concise "
                "direct answer first, include exact numbers/terms, and cite every used source as [Source: filename, location]."
            )
            patched.system_prompt = f"{patched.system_prompt}\n\n[OPT-FIX PROMPT_DEFECT]: {addition}"
            what = "Appended targeted multi-source synthesis and citation-first rule to system_prompt."
            why = "Sources were retrieved, but answer synthesis or contract compliance failed."
            patch_details = {"prompt_addition": addition}

        return patched, what, why, patch_details

    def optimize(
        self,
        agent_def: AgentDefinition,
        eval_set: EvalSet,
        max_iterations: int = 3,
        target_pass_rate: Optional[float] = None,
        embedder: Optional[EmbeddingProvider] = None,
        runner_llm: Optional[BaseLLMClient] = None,
    ) -> Tuple[AgentDefinition, OptimizationLog]:
        """Run evaluation + targeted critic-optimizer loop up to max_iterations (<=3)."""
        budget = min(self.MAX_ITERATIONS, max(1, max_iterations))
        target = (
            target_pass_rate
            if target_pass_rate is not None
            else agent_def.eval_config.pass_threshold
        )

        best_agent = agent_def.model_copy(deep=True)
        runner = AgentRunner(best_agent, llm=runner_llm or self.llm, embedder=embedder)
        initial_card = self.judge.evaluate(runner, eval_set, iteration=0)
        print(
            f"  [Optimizer] Iter 0: {initial_card.passed_cases}/{initial_card.total_cases} "
            f"({initial_card.pass_rate:.1%}), overall={initial_card.overall_score:.3f}",
            flush=True,
        )
        best_card = initial_card

        scorecards: List[Scorecard] = [initial_card]
        changes: List[OptimizationChange] = []
        diagnoses_by_iter = {}
        tried_categories: set[FailureCategory] = set()
        stopped_reason = "iteration_budget_exhausted"

        if initial_card.pass_rate >= target:
            stopped_reason = "target_pass_rate_met_initially"
            return best_agent, OptimizationLog(
                max_iterations=budget,
                target_pass_rate=target,
                iterations_executed=0,
                stopped_reason=stopped_reason,
                initial_score=initial_card.overall_score,
                final_score=initial_card.overall_score,
                scorecards=scorecards,
                diagnoses_by_iteration={},
                changes=[],
            )

        current_agent = best_agent.model_copy(deep=True)
        current_card = initial_card

        for iteration in range(1, budget + 1):
            failed = [c for c in current_card.case_scores if not c.passed]
            if not failed:
                stopped_reason = "all_cases_passed"
                break

            diagnoses = [classify_failure(c) for c in failed]
            diagnoses_by_iter[iteration] = diagnoses

            counts = Counter(d.category for d in diagnoses)
            # Prefer a dominant category not already tried if available
            ordered_cats = [cat for cat, _ in counts.most_common()]
            chosen_cat = next(
                (cat for cat in ordered_cats if cat not in tried_categories),
                ordered_cats[0],
            )
            tried_categories.add(chosen_cat)

            target_cases = [
                c
                for c, d in zip(failed, diagnoses)
                if d.category == chosen_cat
            ]
            addressed_ids = [c.case_id for c in target_cases]

            candidate_agent, what_changed, why_changed, patch_details = (
                self._apply_targeted_patch(current_agent, chosen_cat, target_cases)
            )
            candidate_runner = AgentRunner(
                candidate_agent,
                llm=runner_llm or self.llm,
                embedder=runner.embedder,
            )
            next_card = self.judge.evaluate(
                candidate_runner, eval_set, iteration=iteration
            )
            print(
                f"  [Optimizer] Iter {iteration} ({chosen_cat.value}): "
                f"{next_card.passed_cases}/{next_card.total_cases} "
                f"({next_card.pass_rate:.1%}), overall={next_card.overall_score:.3f}",
                flush=True,
            )
            scorecards.append(next_card)

            changes.append(
                OptimizationChange(
                    iteration=iteration,
                    failure_category=chosen_cat,
                    what_changed=what_changed,
                    why_changed=why_changed,
                    failures_addressed=addressed_ids,
                    score_before=current_card.overall_score,
                    score_after=next_card.overall_score,
                    patch_details=patch_details,
                )
            )

            # Honest check: keep improvement if pass_rate or overall_score improved
            improved = (next_card.pass_rate > best_card.pass_rate) or (
                next_card.pass_rate == best_card.pass_rate
                and next_card.overall_score > best_card.overall_score
            )
            if improved:
                best_agent = candidate_agent
                best_card = next_card
                current_agent = candidate_agent
                current_card = next_card
            else:
                # Keep current_agent if it wasn't worse, else revert to best_agent
                if next_card.overall_score >= current_card.overall_score:
                    current_agent = candidate_agent
                    current_card = next_card
                else:
                    current_agent = best_agent.model_copy(deep=True)

            if best_card.pass_rate >= target:
                stopped_reason = "target_pass_rate_met"
                break

            # If all 4 categories were exhausted without reaching target
            if len(tried_categories) == len(FailureCategory) and iteration < budget:
                stopped_reason = "no_further_untried_patch_categories"
                break
        else:
            if best_card.pass_rate < target:
                stopped_reason = "max_iterations_reached_below_target"

        return best_agent, OptimizationLog(
            max_iterations=budget,
            target_pass_rate=target,
            iterations_executed=len(changes),
            stopped_reason=stopped_reason,
            initial_score=initial_card.overall_score,
            final_score=best_card.overall_score,
            scorecards=scorecards,
            diagnoses_by_iteration=diagnoses_by_iter,
            changes=changes,
        )

    @staticmethod
    def save_log(opt_log: OptimizationLog, output_path: str | Path) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(opt_log.model_dump_json(indent=2), encoding="utf-8")
        return out
