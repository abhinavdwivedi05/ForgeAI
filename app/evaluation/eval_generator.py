"""Automatic evaluation set generator (>=20 document-grounded cases)."""

from __future__ import annotations

import itertools
import re
from pathlib import Path
from typing import List, Optional, Sequence
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.ingestion.chunker import TextChunk, chunk_documents
from app.ingestion.loader import load_folder
from app.llm.client import BaseLLMClient
from app.schemas.agent import AgentDefinition, ChunkingConfig
from app.schemas.evaluation import EvalCase, EvalCaseType, EvalSet


class _GeneratedCaseItem(BaseModel):
    case_type: EvalCaseType = EvalCaseType.ANSWERABLE
    question: str
    expected_facts: List[str] = Field(default_factory=list)
    expected_sources: List[str] = Field(default_factory=list)
    should_refuse: bool = False
    ambiguity_note: str = ""


class _GeneratedCasesBatch(BaseModel):
    cases: List[_GeneratedCaseItem] = Field(default_factory=list)


_FACT_STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "have", "has", "will", "not", "but", "can", "all", "any", "per", "may",
    "into", "about", "their", "they", "them", "its", "upon", "than", "each",
}


def _fact_is_grounded(fact: str, ctx_lower: str) -> bool:
    """Verify a generated expected_fact is actually present in the source excerpt."""
    stripped = fact.strip()
    # Reject bare single/two-digit numbers with no unit or context word (e.g. "2", "3")
    if re.fullmatch(r"\d{1,2}", stripped):
        return False
    nums = re.findall(r"\d+(?:[.,]\d+)?", stripped)
    for n in nums:
        if n not in ctx_lower:
            return False
    tokens = [
        t for t in re.findall(r"[a-z]{3,}", stripped.lower())
        if t not in _FACT_STOPWORDS
    ]
    if not tokens and not nums:
        return False
    if tokens:
        matched = sum(1 for t in tokens if t in ctx_lower)
        if matched / len(tokens) < 0.65:
            return False
    return True


def _normalize_question(q: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", q.lower())).strip()


class EvalGenerator:
    """Generates >=20 diverse, document-grounded evaluation cases (Requirement 4)."""

    def __init__(self, llm: BaseLLMClient, settings: Optional[Settings] = None) -> None:
        self.llm = llm
        self.settings = settings or get_settings()

    def _load_prompt(self) -> str:
        path = self.settings.prompts_dir / "eval_generation.txt"
        return path.read_text(encoding="utf-8")

    def _generate_batch(
        self,
        instruction: str,
        context_text: str,
        valid_sources: set[str],
        forced_type: Optional[EvalCaseType] = None,
        forced_refuse: Optional[bool] = None,
        default_sources: Optional[List[str]] = None,
        generation_source: str = "",
    ) -> List[EvalCase]:
        system_prompt = self._load_prompt()
        prompt = f"{instruction}\n\nDOCUMENT EXCERPTS:\n{context_text}"
        try:
            batch = self.llm.generate_json(
                prompt=prompt,
                schema_model=_GeneratedCasesBatch,
                system=system_prompt,
                temperature=0.2,
                retries=2,
            )
        except Exception:  # noqa: BLE001
            return []

        results: List[EvalCase] = []
        for item in batch.cases:
            q = item.question.strip()
            if len(q) < 12:
                continue
            ctype = forced_type or item.case_type
            should_refuse = (
                forced_refuse if forced_refuse is not None else item.should_refuse
            )
            if ctype == EvalCaseType.OUT_OF_SCOPE:
                should_refuse = True

            # Require actual interrogative phrasing for answerable/multi_doc/out_of_scope
            if not q.endswith("?") and not re.match(
                r"^(what|how|when|where|who|which|can|may|is|are|do|does|calculate|list|explain)\b",
                q,
                re.I,
            ):
                continue

            sources = [s for s in item.expected_sources if s in valid_sources]
            if not sources and default_sources and not should_refuse:
                sources = list(default_sources)

            # Filter out synthetic chunk-header artifacts like "page 1" or "part 2"
            # and verify every expected_fact actually exists in context_text
            raw_facts = [
                f.strip()
                for f in item.expected_facts
                if f.strip() and not re.match(r"^(page|part)\s*\d+$", f.strip(), re.I)
            ]
            if not should_refuse:
                ctx_lower = context_text.lower()
                verified_facts = [
                    f for f in raw_facts[:6] if _fact_is_grounded(f, ctx_lower)
                ]
                facts = list(dict.fromkeys(verified_facts))[:3]
                if not facts:
                    continue
            else:
                facts = []

            results.append(
                EvalCase(
                    case_id="",
                    case_type=ctype,
                    question=q,
                    expected_facts=facts,
                    expected_sources=sources,
                    should_refuse=should_refuse,
                    ambiguity_note=item.ambiguity_note.strip(),
                    generation_source=generation_source,
                )
            )
        return results

    def generate(
        self,
        agent_def: AgentDefinition,
        document_folder: str | Path,
        min_cases: Optional[int] = None,
    ) -> EvalSet:
        """Generate at least `min_cases` (default 20) eval cases from documents."""
        target_count = max(20, min_cases or agent_def.eval_config.min_cases)
        units, summaries = load_folder(document_folder)
        chunks = chunk_documents(
            units,
            ChunkingConfig(
                chunk_size=min(700, max(450, agent_def.chunking.chunk_size)),
                chunk_overlap=60,
                csv_rows_per_chunk=agent_def.chunking.csv_rows_per_chunk,
            ),
        )
        valid_sources = {s.filename for s in summaries}

        # Group chunks by source file so every document gets represented
        by_source: dict[str, List[TextChunk]] = {}
        for ch in chunks:
            if ch.metadata.get("is_summary"):
                continue
            by_source.setdefault(ch.source, []).append(ch)

        collected: List[EvalCase] = []
        seen_questions: set[str] = set()

        def add_unique(new_cases: Sequence[EvalCase]) -> None:
            for c in new_cases:
                norm = _normalize_question(c.question)
                if norm and norm not in seen_questions:
                    seen_questions.add(norm)
                    collected.append(c)

        # 1. Generate answerable cases round-robin across documents (target ~11)
        source_names = list(by_source.keys())
        max_rounds = 4
        for round_idx in range(max_rounds):
            for src in source_names:
                src_chunks = by_source[src]
                if not src_chunks:
                    continue
                ch = src_chunks[(round_idx * 2) % len(src_chunks)]
                instruction = (
                    f"Generate 2 specific ANSWERABLE questions strictly based on the text from '{src}'. "
                    "Every question MUST end with '?'. Copy exact numbers/rules into expected_facts (never page/part numbers) "
                    f"and set expected_sources to [\"{src}\"] and should_refuse=false."
                )
                batch = self._generate_batch(
                    instruction=instruction,
                    context_text=ch.text[:900],
                    valid_sources=valid_sources,
                    forced_type=EvalCaseType.ANSWERABLE,
                    forced_refuse=False,
                    default_sources=[src],
                    generation_source=f"{ch.source} ({ch.location})",
                )
                add_unique(batch[:2])
                if sum(1 for c in collected if c.case_type == EvalCaseType.ANSWERABLE) >= 10:
                    break
            if sum(1 for c in collected if c.case_type == EvalCaseType.ANSWERABLE) >= 10:
                break

        # 2. Generate multi_doc cases across pairs of distinct files (target ~3-4)
        if len(source_names) >= 2:
            for src_a, src_b in itertools.combinations(source_names, 2):
                ch_a = by_source[src_a][0]
                ch_b = by_source[src_b][0]
                instruction = (
                    f"Generate 2 MULTI_DOC questions that require combining facts from BOTH '{src_a}' and '{src_b}'. "
                    f"Set case_type='multi_doc', expected_sources=['{src_a}', '{src_b}'], should_refuse=false, "
                    "and include expected_facts from both documents."
                )
                ctx = (
                    f"[{ch_a.source}, {ch_a.location}]\n{ch_a.text[:650]}\n\n"
                    f"[{ch_b.source}, {ch_b.location}]\n{ch_b.text[:650]}"
                )
                batch = self._generate_batch(
                    instruction=instruction,
                    context_text=ctx,
                    valid_sources=valid_sources,
                    forced_type=EvalCaseType.MULTI_DOC,
                    forced_refuse=False,
                    default_sources=[src_a, src_b],
                    generation_source=f"{src_a} + {src_b}",
                )
                add_unique(batch)
                if sum(1 for c in collected if c.case_type == EvalCaseType.MULTI_DOC) >= 4:
                    break

        # 3. Generate out_of_scope questions (target ~4) verified by low corpus lexical overlap
        corpus_tokens = set(re.findall(r"[a-z0-9_-]{3,}", " ".join(c.text.lower() for c in chunks)))
        covered_terms = ", ".join(
            sorted({kw for s in summaries for kw in s.key_terms[:4]})[:12]
        )
        filtered_oos: List[EvalCase] = []
        seen_oos: set[str] = set()
        for attempt in range(3):
            oos_instruction = (
                f"Agent domain: {agent_def.description}\n"
                f"FORBIDDEN WORDS (already covered in docs — NEVER ask about these): {covered_terms}\n"
                "Generate 4 OUT_OF_SCOPE questions ending in '?' about specific facts completely ABSENT from the docs, "
                "such as executive stock options, personal salary figures, pension match percentages, parking permits, "
                "or live weather/currency rates. "
                "Set case_type='out_of_scope', should_refuse=true, expected_sources=[], expected_facts=[]."
            )
            raw_oos = self._generate_batch(
                instruction=oos_instruction,
                context_text=f"Known document count: {len(summaries)}. Ask only about topics NOT in the documents.",
                valid_sources=valid_sources,
                forced_type=EvalCaseType.OUT_OF_SCOPE,
                forced_refuse=True,
                default_sources=[],
                generation_source="corpus_boundary",
            )
            for cand in raw_oos:
                norm = _normalize_question(cand.question)
                if norm in seen_oos:
                    continue
                q_toks = [
                    t for t in re.findall(r"[a-z]{4,}", cand.question.lower())
                    if t not in {"what", "does", "when", "where", "which", "much", "many", "company", "policy", "staff", "shore", "assistant"}
                ]
                overlap_ratio = (
                    sum(1 for t in q_toks if t in corpus_tokens) / max(1, len(q_toks))
                )
                if overlap_ratio < 0.45:
                    seen_oos.add(norm)
                    filtered_oos.append(cand.model_copy(update={"expected_sources": [], "expected_facts": []}))
            if len(filtered_oos) >= 4:
                break
        add_unique(filtered_oos[:4])

        # 4. Generate ambiguous edge cases (target ~3)
        amb_ctx = "\n\n".join(
            f"[{by_source[src][0].source}] {by_source[src][0].text[:450]}"
            for src in source_names[:3]
        )
        amb_instruction = (
            "Generate 3 AMBIGUOUS questions where key details (such as employee category, part ID, "
            "role, or scenario condition) are underspecified so the agent must either clarify or state limitations. "
            "Set case_type='ambiguous', should_refuse=false, and explain the ambiguity in ambiguity_note."
        )
        add_unique(
            self._generate_batch(
                instruction=amb_instruction,
                context_text=amb_ctx,
                valid_sources=valid_sources,
                forced_type=EvalCaseType.AMBIGUOUS,
                forced_refuse=False,
                default_sources=source_names[:1],
                generation_source="ambiguity_probe",
            )
        )

        # 5. Top-up pass if fewer than target_count cases were produced
        extra_idx = 0
        while len(collected) < target_count and extra_idx < len(chunks) * 2:
            ch = chunks[extra_idx % len(chunks)]
            extra_idx += 1
            if ch.metadata.get("is_summary"):
                continue
            instruction = (
                f"Generate 2 distinct factual ANSWERABLE questions from '{ch.source}' not already asked. "
                "Include concrete expected_facts from the excerpt."
            )
            batch = self._generate_batch(
                instruction=instruction,
                context_text=f"[{ch.source}, {ch.location}]\n{ch.text[:900]}",
                valid_sources=valid_sources,
                forced_type=EvalCaseType.ANSWERABLE,
                forced_refuse=False,
                default_sources=[ch.source],
                generation_source=f"{ch.source} ({ch.location})",
            )
            before = len(collected)
            add_unique(batch)
            if len(collected) == before and extra_idx > len(chunks):
                break

        # Assign sequential case IDs
        final_cases: List[EvalCase] = []
        for idx, case in enumerate(collected, start=1):
            final_cases.append(case.model_copy(update={"case_id": f"eval_{idx:02d}"}))

        return EvalSet(
            agent_name=agent_def.name,
            document_folder=agent_def.document_folder,
            prompt_file="prompts/eval_generation.txt",
            cases=final_cases,
        )

    @staticmethod
    def save(eval_set: EvalSet, output_path: str | Path) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(eval_set.model_dump_json(indent=2), encoding="utf-8")
        return out
