"""Agent generator: builds a factory-independent declarative AgentDefinition JSON."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Optional
from pydantic import BaseModel, Field

from app.config import PROJECT_ROOT, Settings, get_settings
from app.ingestion.loader import inspect_folder
from app.llm.client import BaseLLMClient
from app.schemas.agent import (
    AgentDefinition,
    ChunkingConfig,
    EvalConfig,
    RefusalBehavior,
    RetrievalConfig,
)
from app.schemas.requirements import (
    GroundabilityReport,
    GroundabilityStatus,
    RequirementsDoc,
)
from app.tools.selector import select_tools


class _GeneratedPromptPayload(BaseModel):
    description: str = ""
    system_prompt: str = ""
    refusal_phrases: List[str] = Field(default_factory=list)


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return slug or "forgeai_agent"


def _portable_folder_ref(document_folder: str | Path) -> str:
    resolved = Path(document_folder).resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(resolved)


class AgentGenerator:
    """Generates a standalone, declarative AgentDefinition from verified requirements."""

    def __init__(
        self,
        llm: Optional[BaseLLMClient] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.llm = llm
        self.settings = settings or get_settings()

    def _load_prompt(self) -> str:
        path = self.settings.prompts_dir / "agent_generation.txt"
        return path.read_text(encoding="utf-8")

    def generate(
        self,
        requirements: RequirementsDoc,
        groundability: GroundabilityReport,
        document_folder: str | Path,
        allow_partial: bool = True,
    ) -> AgentDefinition:
        """Produce a declarative AgentDefinition; refuses to generate if groundability fails."""
        if not groundability.can_proceed:
            raise ValueError(
                "Groundability guard blocked agent generation due to unsupported requirements: "
                + "; ".join(groundability.blocking_gaps)
            )
        if not allow_partial and groundability.overall_status != GroundabilityStatus.SUPPORTED:
            raise ValueError("Agent generation blocked because requirements are only partially supported.")

        doc_summaries = inspect_folder(document_folder)
        selected_tools = select_tools(requirements, doc_summaries)
        tool_names = [t.name for t in selected_tools]

        has_csv = any(d.file_type == "csv" for d in doc_summaries)
        chunking = ChunkingConfig(
            chunk_size=500 if not has_csv else 550,
            chunk_overlap=100,
            csv_rows_per_chunk=2 if has_csv else 5,
        )
        retrieval = RetrievalConfig(
            top_k=5 if len(doc_summaries) > 1 else 4,
            min_score_threshold=0.20,
            hybrid_alpha=0.55 if has_csv else 0.65,
            embedding_model=self.settings.embedding_model,
        )

        # Filter out unsupported topics so the agent knows to refuse them
        unsupported_topics = [
            item.topic_or_claim
            for item in groundability.items
            if item.status == GroundabilityStatus.UNSUPPORTED
        ]
        refuse_topics = list(
            dict.fromkeys(requirements.must_refuse_topics + unsupported_topics)
        )

        description = requirements.agent_purpose
        raw_prompt = ""
        refusal_phrases = [
            "cannot answer",
            "not covered in the provided documents",
            "insufficient information",
            "outside my scope",
            "do not contain information",
        ]

        if self.llm is not None:
            user_prompt = (
                f"AGENT NAME: {requirements.agent_name}\n"
                f"PURPOSE: {requirements.agent_purpose}\n"
                f"SCOPE: {requirements.scope}\n"
                f"AUDIENCE: {requirements.intended_audience}\n"
                f"TONE: {requirements.tone}\n"
                f"MUST ANSWER TOPICS: {requirements.must_answer_topics}\n"
                f"MUST REFUSE TOPICS: {refuse_topics}\n"
                f"ATTACHED TOOLS: {tool_names}\n"
                f"OUTPUT CONTRACT: {requirements.output_contract.model_dump()}\n"
            )
            try:
                generated = self.llm.generate_json(
                    prompt=user_prompt,
                    schema_model=_GeneratedPromptPayload,
                    system=self._load_prompt(),
                    temperature=0.1,
                    retries=2,
                )
                if generated.description.strip():
                    description = generated.description.strip()
                if generated.system_prompt.strip() and "complete system prompt text" not in generated.system_prompt.lower():
                    raw_prompt = generated.system_prompt.strip()
                if generated.refusal_phrases:
                    refusal_phrases = list(
                        dict.fromkeys(refusal_phrases + generated.refusal_phrases)
                    )
            except Exception:  # noqa: BLE001
                raw_prompt = ""

        # Always enforce deterministic grounding, citation, and refusal guardrails in system_prompt
        guardrail_block = (
            f"You are {requirements.agent_name}. Purpose: {requirements.agent_purpose}\n"
            f"Intended audience: {requirements.intended_audience}. Tone: {requirements.tone}.\n"
            f"Scope: {requirements.scope}\n"
            f"Authorized tools: {', '.join(tool_names) if tool_names else 'None (document RAG only)'}.\n"
            "STRICT GROUNDING RULES:\n"
            "1. Answer ONLY using facts explicitly found in the RETRIEVED CONTEXT or VERIFIED TOOL OUTPUTS.\n"
            "2. NEVER invent policies, numbers, prices, stock counts, dates, or procedures not present in the context.\n"
            "3. If the context does not contain enough information, or the question asks about any restricted topic "
            f"({'; '.join(refuse_topics[:6])}), respond with: \"{requirements.output_contract.refusal_message_template}\"\n"
            "4. If the query is ambiguous or only partially supported, state the exact limitation clearly.\n"
            f"5. Cite sources using {requirements.output_contract.citation_style} and keep answers concise (<= {requirements.output_contract.max_words} words)."
        )

        final_prompt = (
            f"{raw_prompt}\n\n{guardrail_block}" if raw_prompt else guardrail_block
        )

        return AgentDefinition(
            agent_id=_slugify(requirements.agent_name),
            name=requirements.agent_name,
            version=1,
            description=description,
            system_prompt=final_prompt.strip(),
            document_folder=_portable_folder_ref(document_folder),
            document_sources=[s.filename for s in doc_summaries],
            chunking=chunking,
            retrieval=retrieval,
            tools=selected_tools,
            output_contract=requirements.output_contract,
            refusal_behavior=RefusalBehavior(
                refuse_when_ungrounded=True,
                min_grounding_score=retrieval.min_score_threshold,
                refusal_phrases=refusal_phrases,
                strictness="strict",
            ),
            eval_config=EvalConfig(
                min_cases=self.settings.min_eval_cases,
                pass_threshold=self.settings.target_pass_rate,
                judge_mode="hybrid",
            ),
            llm_model=self.settings.ollama_model,
            temperature=0.1,
        )

    @staticmethod
    def save(agent_def: AgentDefinition, output_path: str | Path) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(agent_def.model_dump_json(indent=2), encoding="utf-8")
        return out
