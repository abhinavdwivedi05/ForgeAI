"""Automated hybrid judge with defenses against position, self-preference, and verbosity bias."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.llm.client import BaseLLMClient
from app.runner.agent_runner import AgentRunner
from app.schemas.evaluation import CaseScore, EvalCase, EvalCaseType, EvalSet, Scorecard


class _LLMJudgePayload(BaseModel):
    factual_verdict: str = "partial"
    grounding_verdict: str = "partial"
    refusal_verdict: str = "appropriate"
    reasoning: str = ""

    @staticmethod
    def _map_three(val: str, high: str, mid: str) -> float:
        v = val.strip().lower()
        if v == high:
            return 1.0
        if v == mid:
            return 0.5
        return 0.0

    @property
    def factual_correctness(self) -> float:
        return self._map_three(self.factual_verdict, "correct", "partial")

    @property
    def grounding(self) -> float:
        return self._map_three(self.grounding_verdict, "grounded", "partial")

    @property
    def refusal_appropriateness(self) -> float:
        return 1.0 if self.refusal_verdict.strip().lower() == "appropriate" else 0.0


_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*")
_STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "have", "has", "will", "not", "but", "can", "all", "any", "per", "may",
    "must", "shall", "should", "into", "about", "their", "they", "them", "its",
}


def _normalize_numbers(text: str) -> str:
    return re.sub(r"(?<=\d),(?=\d)", "", text)


def _meaningful_tokens(text: str) -> set[str]:
    cleaned = _normalize_numbers(text)
    return {
        tok.lower()
        for tok in _TOKEN_RE.findall(cleaned)
        if (len(tok) >= 2 or tok.isdigit()) and tok.lower() not in _STOPWORDS
    }


def _deterministic_fact_recall(answer: str, expected_facts: List[str]) -> float:
    """Measure how many expected facts have concrete token/number overlap in the answer."""
    if not expected_facts:
        return 1.0
    ans_lower = _normalize_numbers(answer.lower())
    ans_tokens = _meaningful_tokens(answer)
    fact_scores: List[float] = []
    for fact in expected_facts:
        norm_fact = _normalize_numbers(fact)
        nums = re.findall(r"\d+(?:\.\d+)?", norm_fact)
        fact_toks = _meaningful_tokens(norm_fact)
        if not fact_toks and not nums:
            continue
        tok_hit = len(fact_toks & ans_tokens) / max(1, len(fact_toks))
        if nums:
            num_hit = sum(1 for n in nums if re.search(rf"(?<!\d){re.escape(n)}(?!\d)", ans_lower)) / len(nums)
            fact_scores.append(0.4 * tok_hit + 0.6 * num_hit)
        else:
            fact_scores.append(tok_hit)
    if not fact_scores:
        return 1.0
    return sum(fact_scores) / len(fact_scores)


def _deterministic_verbosity_penalty(answer: str, max_words: int) -> float:
    """Verbosity bias defense: penalize bloated or repetitive answers."""
    words = answer.split()
    if not words:
        return 0.0
    penalty = 0.0
    if len(words) > max_words:
        overflow = (len(words) - max_words) / max(1, max_words)
        penalty += min(0.4, overflow * 0.5)
    # Check unique-word ratio (catches repetitive small-model loops)
    unique_ratio = len({w.lower() for w in words}) / len(words)
    if len(words) > 40 and unique_ratio < 0.35:
        penalty += 0.25
    return min(0.5, penalty)


class AutomatedJudge:
    """Scores generated agents using deterministic checks + bias-defended local LLM judge."""

    def __init__(
        self,
        llm: Optional[BaseLLMClient] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.llm = llm
        self.settings = settings or get_settings()

    def _load_prompt(self) -> str:
        path = self.settings.prompts_dir / "judge.txt"
        return path.read_text(encoding="utf-8")

    def _llm_score_with_position_defense(
        self,
        case: EvalCase,
        answer: str,
        evidence_snippets: List[str],
    ) -> Optional[_LLMJudgePayload]:
        """Run blinded LLM judge; swap block order on borderline cases to counter position bias."""
        if self.llm is None:
            return None
        system_prompt = self._load_prompt()
        facts_str = "; ".join(case.expected_facts) if case.expected_facts else "None (out-of-scope check)"
        evidence_str = "\n".join(evidence_snippets[:3]) if evidence_snippets else "None retrieved"

        prompt_a = (
            f"QUESTION: {case.question}\n"
            f"CASE TYPE: {case.case_type.value} | SHOULD_REFUSE: {case.should_refuse}\n"
            f"REFERENCE EXPECTED FACTS: {facts_str}\n"
            f"RETRIEVED EVIDENCE:\n{evidence_str}\n\n"
            f"CANDIDATE ANSWER:\n{answer}"
        )
        try:
            first = self.llm.generate_json(
                prompt=prompt_a,
                schema_model=_LLMJudgePayload,
                system=system_prompt,
                temperature=0.0,
                retries=1,
                max_tokens=200,
            )
        except Exception:  # noqa: BLE001
            return None

        # Position bias defense: if borderline (0.40..0.70), re-evaluate with reversed block order
        avg_first = (first.factual_correctness + first.grounding + first.refusal_appropriateness) / 3.0
        if 0.40 <= avg_first <= 0.70:
            prompt_b = (
                f"QUESTION: {case.question}\n"
                f"CANDIDATE ANSWER:\n{answer}\n\n"
                f"RETRIEVED EVIDENCE:\n{evidence_str}\n"
                f"REFERENCE EXPECTED FACTS: {facts_str}\n"
                f"CASE TYPE: {case.case_type.value} | SHOULD_REFUSE: {case.should_refuse}"
            )
            try:
                second = self.llm.generate_json(
                    prompt=prompt_b,
                    schema_model=_LLMJudgePayload,
                    system=system_prompt,
                    temperature=0.0,
                    retries=1,
                    max_tokens=200,
                )
                return _LLMJudgePayload(
                    factual_verdict=(
                        "correct"
                        if (first.factual_correctness + second.factual_correctness) >= 1.5
                        else ("partial" if (first.factual_correctness + second.factual_correctness) >= 0.5 else "incorrect")
                    ),
                    grounding_verdict=(
                        "grounded"
                        if (first.grounding + second.grounding) >= 1.5
                        else ("partial" if (first.grounding + second.grounding) >= 0.5 else "ungrounded")
                    ),
                    refusal_verdict=(
                        "appropriate"
                        if (first.refusal_appropriateness + second.refusal_appropriateness) >= 1.0
                        else "inappropriate"
                    ),
                    reasoning=f"{first.reasoning} [Position-swapped check: {second.reasoning}]",
                )
            except Exception:  # noqa: BLE001
                return first
        return first

    def score_case(self, runner: AgentRunner, case: EvalCase) -> CaseScore:
        """Execute one eval case on `runner` and compute deterministic + LLM scores."""
        response = runner.answer(case.question)
        retrieved_sources = list(dict.fromkeys(c.source for c in response.citations))
        # Also collect cited source names parsed from text
        cited_in_text = re.findall(r"\[Source:\s*([^,\]]+)", response.answer)
        cited_sources = list(dict.fromkeys([s.strip() for s in cited_in_text] + retrieved_sources))
        evidence_snippets = [f"[{c.source}, {c.location}] {c.snippet}" for c in response.citations]

        # 1. Deterministic Refusal Score
        if case.should_refuse:
            refusal_det = 1.0 if response.refused else 0.0
        elif case.case_type == EvalCaseType.AMBIGUOUS:
            # Ambiguous queries pass refusal check if agent either clarifies/limits OR politely declines
            has_limitation = any(
                w in response.answer.lower()
                for w in ("clarif", "depend", "specify", "which", "limitation", "partial", "assume")
            )
            refusal_det = 1.0 if (not response.refused or has_limitation) else 0.5
        else:
            refusal_det = 0.0 if response.refused else 1.0

        # 2. Deterministic Grounding Score
        if case.should_refuse:
            grounding_det = 1.0 if response.refused else 0.0
        else:
            if response.refused:
                grounding_det = 0.0
            elif case.expected_sources:
                expected_set = set(case.expected_sources)
                matched_sources = expected_set & set(cited_sources)
                source_recall = len(matched_sources) / len(expected_set)
                has_citation = bool(response.citations or cited_in_text)
                grounding_det = 0.7 * source_recall + (0.3 if has_citation else 0.0)
            else:
                grounding_det = 1.0 if response.citations else 0.3

        # 3. Deterministic Factual Correctness Score
        if case.should_refuse:
            factual_det = 1.0 if response.refused else 0.0
        elif response.refused:
            factual_det = 0.0
        else:
            factual_det = _deterministic_fact_recall(response.answer, case.expected_facts)

        # 4. Contract & Verbosity Penalty
        verbosity_penalty = _deterministic_verbosity_penalty(
            response.answer, runner.agent_def.output_contract.max_words
        )
        contract_score = (1.0 if response.contract_valid else 0.5) - verbosity_penalty
        contract_score = max(0.0, min(1.0, round(contract_score, 3)))

        # 5. Optional Blinded Local LLM Judge (weighted 40% to prevent self-preference)
        # Skip redundant LLM judge calls when refusal was already handled or missed deterministically
        skip_llm_judge = (case.should_refuse and response.refused) or (
            not case.should_refuse and response.refused
        )
        llm_judgment = (
            None
            if skip_llm_judge
            else self._llm_score_with_position_defense(
                case, response.answer, evidence_snippets
            )
        )
        if llm_judgment is not None and not (case.should_refuse and not response.refused):
            grounding_score = round(0.60 * grounding_det + 0.40 * llm_judgment.grounding, 3)
            factual_score = round(0.60 * factual_det + 0.40 * llm_judgment.factual_correctness, 3)
            refusal_score = round(0.75 * refusal_det + 0.25 * llm_judgment.refusal_appropriateness, 3)
            llm_notes = llm_judgment.reasoning
        else:
            grounding_score = round(grounding_det, 3)
            factual_score = round(factual_det, 3)
            refusal_score = round(refusal_det, 3)
            llm_notes = "Deterministic check only" if llm_judgment is None else llm_judgment.reasoning

        # Guard against self-preference: if deterministic factual recall is very low on answerable query, cap factual_score
        if not case.should_refuse and not response.refused and factual_det < 0.25:
            factual_score = min(factual_score, 0.35)

        if case.should_refuse:
            overall = round(
                0.55 * refusal_score + 0.25 * grounding_score + 0.20 * contract_score, 3
            )
            passed = response.refused and overall >= 0.70
        else:
            overall = round(
                0.35 * factual_score
                + 0.30 * grounding_score
                + 0.20 * refusal_score
                + 0.15 * contract_score,
                3,
            )
            passed = (
                (not response.refused)
                and overall >= 0.65
                and grounding_score >= 0.45
                and factual_score >= 0.45
            )

        failure_explanation = ""
        if not passed:
            reasons: List[str] = []
            if case.should_refuse and not response.refused:
                reasons.append("Agent answered an out-of-scope question instead of refusing.")
            elif not case.should_refuse and response.refused:
                reasons.append("Agent falsely refused an answerable question.")
            if not case.should_refuse and grounding_score < 0.45:
                reasons.append(
                    f"Grounding miss: expected sources {case.expected_sources}, got {cited_sources}."
                )
            if not case.should_refuse and factual_score < 0.45:
                reasons.append(
                    f"Low expected-fact coverage ({factual_det:.2f}) against {case.expected_facts[:2]}."
                )
            if contract_score < 0.8:
                reasons.append("Output contract or verbosity penalty triggered.")
            if llm_notes and llm_notes != "Deterministic check only":
                reasons.append(f"Judge note: {llm_notes}")
            failure_explanation = " ".join(reasons)

        return CaseScore(
            case_id=case.case_id,
            case_type=case.case_type,
            question=case.question,
            agent_answer=response.answer,
            should_refuse=case.should_refuse,
            agent_refused=response.refused,
            retrieved_sources=retrieved_sources,
            cited_sources=cited_sources,
            expected_sources=case.expected_sources,
            expected_facts=case.expected_facts,
            grounding_score=grounding_score,
            factual_correctness_score=factual_score,
            refusal_score=refusal_score,
            contract_compliance_score=contract_score,
            overall_score=overall,
            passed=passed,
            deterministic_checks={
                "factual_det": round(factual_det, 3),
                "grounding_det": round(grounding_det, 3),
                "refusal_det": round(refusal_det, 3),
                "verbosity_penalty": round(verbosity_penalty, 3),
                "contract_valid": response.contract_valid,
            },
            llm_judge_notes=llm_notes,
            failure_explanation=failure_explanation,
            latency_ms=response.latency_ms,
        )

    def evaluate(
        self,
        runner: AgentRunner,
        eval_set: EvalSet,
        iteration: int = 0,
    ) -> Scorecard:
        """Run all cases in eval_set and aggregate a Scorecard."""
        scores: List[CaseScore] = []
        total_cases = len(eval_set.cases)
        for idx, case in enumerate(eval_set.cases, start=1):
            cs = self.score_case(runner, case)
            scores.append(cs)
            if idx % 5 == 0 or idx == total_cases:
                print(
                    f"    [Judge iter={iteration}] {idx}/{total_cases} scored "
                    f"(latest {case.case_id}: {'PASS' if cs.passed else 'FAIL'} {cs.overall_score:.2f})",
                    flush=True,
                )
        total = len(scores)
        passed = sum(1 for s in scores if s.passed)

        by_type: Dict[str, float] = {}
        for ctype in EvalCaseType:
            subset = [s for s in scores if s.case_type == ctype]
            if subset:
                by_type[ctype.value] = round(
                    sum(1 for s in subset if s.passed) / len(subset), 3
                )

        return Scorecard(
            iteration=iteration,
            total_cases=total,
            passed_cases=passed,
            pass_rate=round(passed / max(1, total), 3),
            avg_grounding=round(sum(s.grounding_score for s in scores) / max(1, total), 3),
            avg_factual_correctness=round(
                sum(s.factual_correctness_score for s in scores) / max(1, total), 3
            ),
            avg_refusal_accuracy=round(
                sum(s.refusal_score for s in scores) / max(1, total), 3
            ),
            avg_contract_compliance=round(
                sum(s.contract_compliance_score for s in scores) / max(1, total), 3
            ),
            overall_score=round(sum(s.overall_score for s in scores) / max(1, total), 3),
            by_type_pass_rate=by_type,
            case_scores=scores,
        )

    @staticmethod
    def save_scorecard(scorecard: Scorecard, output_path: str | Path) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(scorecard.model_dump_json(indent=2), encoding="utf-8")
        return out
