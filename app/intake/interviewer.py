"""Intake interviewer: inspects documents, asks <=5 clarifying questions, builds RequirementsDoc."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.ingestion.loader import inspect_folder
from app.llm.client import BaseLLMClient
from app.schemas.requirements import (
    ClarifyingQuestion,
    DocumentSummary,
    OutputContract,
    RequirementsDoc,
)


class _ClarifyingQuestionsOutput(BaseModel):
    missing_requirements_notes: List[str] = Field(default_factory=list)
    questions: List[ClarifyingQuestion] = Field(default_factory=list)


class _ExtractedRequirementsOutput(BaseModel):
    agent_name: str = "custom_assistant"
    agent_purpose: str = ""
    scope: str = ""
    intended_audience: str = "internal staff"
    tone: str = "professional, concise, factual"
    must_answer_topics: List[str] = Field(default_factory=list)
    must_refuse_topics: List[str] = Field(default_factory=list)
    required_tools: List[str] = Field(default_factory=list)
    output_contract: OutputContract = Field(default_factory=OutputContract)


def _format_doc_summaries(summaries: List[DocumentSummary]) -> str:
    lines: List[str] = []
    for s in summaries:
        terms = ", ".join(s.key_terms[:6])
        lines.append(
            f"- {s.filename} ({s.file_type}, {s.unit_count} units, {s.char_count} chars) "
            f"| key_terms: [{terms}] | preview: {s.preview[:180]}"
        )
    return "\n".join(lines)


class IntakeInterviewer:
    """Requirement 1: inspects brief + documents, asks <=5 questions, outputs RequirementsDoc."""

    MAX_QUESTIONS = 5

    def __init__(self, llm: BaseLLMClient, settings: Optional[Settings] = None) -> None:
        self.llm = llm
        self.settings = settings or get_settings()

    def _load_prompt(self, filename: str) -> str:
        path = self.settings.prompts_dir / filename
        return path.read_text(encoding="utf-8")

    def inspect_and_propose_questions(
        self,
        brief: str,
        document_folder: str | Path,
    ) -> tuple[List[DocumentSummary], List[ClarifyingQuestion], List[str]]:
        """Inspect documents and generate up to 5 clarifying questions."""
        summaries = inspect_folder(document_folder)
        prompt_template = self._load_prompt("clarifying_questions.txt")

        user_prompt = (
            f"USER BRIEF:\n{brief.strip()}\n\n"
            f"AVAILABLE DOCUMENTS ({len(summaries)} files):\n"
            f"{_format_doc_summaries(summaries)}\n\n"
            "Generate between 2 and 5 clarifying questions (never more than 5)."
        )
        parsed = self.llm.generate_json(
            prompt=user_prompt,
            schema_model=_ClarifyingQuestionsOutput,
            system=prompt_template,
            temperature=0.1,
        )
        questions = parsed.questions[: self.MAX_QUESTIONS]
        for idx, q in enumerate(questions, start=1):
            if not q.id:
                q.id = f"q{idx}"
        return summaries, questions, parsed.missing_requirements_notes

    def run_dialogue(
        self,
        brief: str,
        document_folder: str | Path,
        answers: Optional[Dict[str, str]] = None,
        input_fn: Optional[Callable[[str], str]] = None,
        unattended: bool = False,
    ) -> RequirementsDoc:
        """Run full intake interview (interactive CLI, pre-supplied answers, or unattended)."""
        summaries, questions, missing_notes = self.inspect_and_propose_questions(
            brief=brief,
            document_folder=document_folder,
        )

        answered_questions: List[ClarifyingQuestion] = []
        for q in questions:
            ans: Optional[str] = None
            if answers and q.id in answers:
                ans = answers[q.id].strip()
            elif answers and q.question in answers:
                ans = answers[q.question].strip()
            elif not unattended and input_fn is not None:
                raw = input_fn(f"\n[{q.id}] {q.question}\n  (Reason: {q.reason})\n  Your answer (Enter for default): ")
                ans = raw.strip() if raw.strip() else "Use strict grounding based strictly on the provided documents."
            else:
                ans = "Strict grounding on provided documents only; refuse unsupported requests with source citations."
            answered_questions.append(
                ClarifyingQuestion(
                    id=q.id,
                    question=q.question,
                    reason=q.reason,
                    answer=ans,
                )
            )

        return self.synthesize_requirements(
            brief=brief,
            summaries=summaries,
            answered_questions=answered_questions,
            missing_notes=missing_notes,
        )

    def synthesize_requirements(
        self,
        brief: str,
        summaries: List[DocumentSummary],
        answered_questions: List[ClarifyingQuestion],
        missing_notes: Optional[List[str]] = None,
    ) -> RequirementsDoc:
        """Synthesize structured RequirementsDoc from brief, docs, and Q&A."""
        prompt_template = self._load_prompt("requirements_extraction.txt")
        qa_text = "\n".join(
            f"- {q.id}: {q.question} -> Answer: {q.answer or 'Not specified'}"
            for q in answered_questions
        )
        user_prompt = (
            f"USER BRIEF:\n{brief.strip()}\n\n"
            f"AVAILABLE DOCUMENTS:\n{_format_doc_summaries(summaries)}\n\n"
            f"CLARIFYING Q&A:\n{qa_text or 'None'}\n\n"
            "Synthesize the complete structured requirements JSON."
        )
        extracted = self.llm.generate_json(
            prompt=user_prompt,
            schema_model=_ExtractedRequirementsOutput,
            system=prompt_template,
            temperature=0.1,
        )

        # Ensure non-empty defaults even on compact models and prevent supported topics from leaking into must_refuse_topics
        must_answer = [t.strip() for t in extracted.must_answer_topics if t.strip()]
        if not must_answer:
            must_answer = [brief.strip()]

        answer_lower = {t.lower() for t in must_answer}
        source_variants = set()
        for s in summaries:
            stem = s.filename.rsplit(".", 1)[0].lower()
            source_variants.add(s.filename.lower())
            source_variants.add(stem)
            source_variants.add(stem.replace("_", " ").replace("-", " "))
        must_refuse = [
            t.strip()
            for t in extracted.must_refuse_topics
            if t.strip()
            and t.strip().lower() not in answer_lower
            and not any(v in t.lower().replace("_", " ").replace("-", " ") or t.lower().replace("_", " ").replace("-", " ") in v for v in source_variants)
            and not t.strip().lower().endswith((".pdf", ".csv", ".txt", ".md"))
        ]
        # Extract explicit "Do not provide ..." clauses from the brief into must_refuse
        lower_brief = brief.lower()
        for marker in ("do not provide ", "do not answer ", "must refuse ", "excluding "):
            if marker in lower_brief:
                tail = brief[lower_brief.index(marker) + len(marker) :].split(".")[0].strip()
                if tail and tail not in must_refuse:
                    must_refuse.append(tail)
        if not must_refuse:
            must_refuse = [
                "Topics not supported by the uploaded documents",
                "Speculative or unverified external claims",
            ]

        sources = [s.filename for s in summaries]
        return RequirementsDoc(
            agent_name=extracted.agent_name or "domain_assistant",
            brief=brief.strip(),
            agent_purpose=extracted.agent_purpose or brief.strip(),
            scope=extracted.scope or f"Answer questions strictly grounded in {', '.join(sources)}.",
            intended_audience=extracted.intended_audience or "Target operational staff",
            tone=extracted.tone or "professional, concise, factual",
            must_answer_topics=must_answer,
            must_refuse_topics=must_refuse,
            available_knowledge_sources=sources,
            required_tools=extracted.required_tools,
            output_contract=extracted.output_contract,
            clarifying_qa=answered_questions[: self.MAX_QUESTIONS],
            missing_requirements_notes=missing_notes or [],
        )
