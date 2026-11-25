"""Generic runner that loads any declarative AgentDefinition JSON and executes grounded queries."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Dict, List, Optional

from app.config import PROJECT_ROOT
from app.ingestion.chunker import TextChunk, chunk_documents
from app.ingestion.loader import load_folder
from app.llm.client import BaseLLMClient, OllamaClient
from app.retrieval.embeddings import EmbeddingProvider
from app.retrieval.index import HybridRetriever, RetrievedChunk
from app.schemas.agent import AgentDefinition
from app.schemas.report import ChatResponse, Citation, ToolCallTrace
from app.tools.registry import ToolRegistry, get_default_registry


_CALC_EXPR_RE = re.compile(r"(\d+(?:\.\d+)?\s*[-+*/]\s*\d+(?:\.\d+)?(?:\s*[-+*/]\s*\d+(?:\.\d+)?)*)")
_DATE_QUERY_RE = re.compile(r"\b(today|current date|what date|what day|deadline from today)\b", re.I)
_HTTP_QUERY_RE = re.compile(r"\b(weather|forecast|temperature|wind|country currency|country info)\b", re.I)
_CSV_QUERY_RE = re.compile(
    r"\b(part|sku|sp-|price|cost|stock|qty|quantity|supplier|sup-|catalogue|catalog|lead time|warehouse|row|engine|filter|gasket|pump|injector|valve|seal|radar|alarm|how much|available)\b",
    re.I,
)


_QUERY_STOPWORDS = {
    "what", "when", "where", "which", "who", "how", "does", "do", "is", "are",
    "can", "may", "many", "much", "there", "their", "they", "this", "that",
    "with", "from", "into", "about", "for", "and", "the", "per", "any", "all",
    "policy", "policies", "company", "staff", "employees", "employee", "shore",
    "based", "average", "typical", "minimum", "maximum", "number", "days", "year",
    "time", "required", "allowed", "eligible", "give", "tell", "list", "show",
}


def _has_subject_overlap(query: str, chunks: List[RetrievedChunk]) -> bool:
    """Detect whether retrieved chunks actually mention the query's specific subject nouns."""
    q_tokens = [
        t for t in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_-]{3,}", query.lower())
        if t not in _QUERY_STOPWORDS
    ]
    if not q_tokens or not chunks:
        return True
    corpus = " ".join(c.chunk.text.lower() for c in chunks)
    hits = sum(1 for t in q_tokens if t in corpus or t[:5] in corpus)
    return (hits / len(q_tokens)) >= 0.25


def resolve_document_folder(folder_ref: str) -> Path:
    """Resolve relative or absolute document folder paths portably."""
    p = Path(folder_ref)
    if p.exists():
        return p
    candidate = PROJECT_ROOT / folder_ref
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Configured document_folder not found: {folder_ref}")


class AgentRunner:
    """Factory-independent runtime for any produced AgentDefinition."""

    def __init__(
        self,
        agent_def: AgentDefinition,
        llm: Optional[BaseLLMClient] = None,
        registry: Optional[ToolRegistry] = None,
        embedder: Optional[EmbeddingProvider] = None,
    ) -> None:
        self.agent_def = agent_def
        self.llm = llm or OllamaClient(model=agent_def.llm_model)
        self.registry = registry or get_default_registry()
        self.enabled_tools: Dict[str, Dict] = {
            t.name: t.config for t in agent_def.tools if t.enabled
        }
        self.doc_folder = resolve_document_folder(agent_def.document_folder)
        self.embedder = embedder or EmbeddingProvider(
            model_name=agent_def.retrieval.embedding_model
        )
        self.chunks: List[TextChunk] = []
        self.retriever: HybridRetriever = self._build_retriever()

    @classmethod
    def from_json(
        cls,
        json_path: str | Path,
        llm: Optional[BaseLLMClient] = None,
        embedder: Optional[EmbeddingProvider] = None,
    ) -> "AgentRunner":
        """Load any AgentDefinition JSON file and initialize its runner."""
        raw = Path(json_path).read_text(encoding="utf-8")
        agent_def = AgentDefinition.model_validate_json(raw)
        return cls(agent_def=agent_def, llm=llm, embedder=embedder)

    def _build_retriever(self) -> HybridRetriever:
        units, _ = load_folder(self.doc_folder)
        self.chunks = chunk_documents(units, self.agent_def.chunking)
        return HybridRetriever(
            chunks=self.chunks,
            config=self.agent_def.retrieval,
            embedder=self.embedder,
        )

    def rebuild_index(self) -> None:
        """Rebuild chunker and FAISS+BM25 index after optimizer updates parameters."""
        self.retriever = self._build_retriever()

    def _run_applicable_tools(self, query: str) -> List[ToolCallTrace]:
        traces: List[ToolCallTrace] = []

        if "csv_lookup" in self.enabled_tools and _CSV_QUERY_RE.search(query):
            res = self.registry.execute(
                "csv_lookup",
                query=query,
                document_folder=str(self.doc_folder),
                max_rows=6,
            )
            traces.append(
                ToolCallTrace(
                    tool_name="csv_lookup",
                    arguments={"query": query},
                    output=res.output,
                )
            )

        if "current_date" in self.enabled_tools and _DATE_QUERY_RE.search(query):
            res = self.registry.execute("current_date")
            traces.append(
                ToolCallTrace(
                    tool_name="current_date",
                    arguments={},
                    output=res.output,
                )
            )

        if "calculator" in self.enabled_tools:
            match = _CALC_EXPR_RE.search(query)
            if match:
                expr = match.group(1)
                res = self.registry.execute("calculator", expression=expr)
                traces.append(
                    ToolCallTrace(
                        tool_name="calculator",
                        arguments={"expression": expr},
                        output=res.output,
                    )
                )

        if "public_http_api" in self.enabled_tools and _HTTP_QUERY_RE.search(query):
            res = self.registry.execute("public_http_api", endpoint="open_meteo")
            traces.append(
                ToolCallTrace(
                    tool_name="public_http_api",
                    arguments={"endpoint": "open_meteo"},
                    output=res.output,
                )
            )

        return traces

    def _detect_refusal(self, answer_text: str) -> bool:
        lower = answer_text.lower()
        return any(
            phrase.lower() in lower
            for phrase in self.agent_def.refusal_behavior.refusal_phrases
        )

    def _validate_contract(self, answer: str, citations: List[Citation], refused: bool) -> bool:
        words = len(answer.split())
        if words > int(self.agent_def.output_contract.max_words * 1.25):
            return False
        if not refused and not citations:
            return False
        return True

    def answer(self, query: str) -> ChatResponse:
        """Execute a user query using retrieval, attached tools, and strict grounding."""
        start = time.perf_counter()
        retrieved: List[RetrievedChunk] = self.retriever.search(query)
        tool_traces = self._run_applicable_tools(query)

        has_csv_hits = any(
            t.tool_name == "csv_lookup" and "No matching CSV rows" not in t.output
            for t in tool_traces
        )
        has_other_tool_hits = any(
            t.tool_name != "csv_lookup" and t.output for t in tool_traces
        )

        # Grounding gate: refuse immediately if retrieval found nothing above threshold,
        # OR if weak similarity retrieved chunks that miss all specific query subject words
        top_score = retrieved[0].score if retrieved else 0.0
        weak_subject_match = bool(retrieved) and top_score < 0.44 and not _has_subject_overlap(query, retrieved)
        if (
            self.agent_def.refusal_behavior.refuse_when_ungrounded
            and (
                (not retrieved and not has_csv_hits and not has_other_tool_hits)
                or (weak_subject_match and not has_csv_hits and not has_other_tool_hits)
            )
        ):
            elapsed = round((time.perf_counter() - start) * 1000.0, 2)
            refusal_msg = self.agent_def.output_contract.refusal_message_template
            return ChatResponse(
                answer=refusal_msg,
                citations=[],
                refused=True,
                refusal_reason="No retrieved chunks met the minimum grounding threshold.",
                tool_calls=tool_traces,
                contract_valid=True,
                latency_ms=elapsed,
            )

        citations = [
            Citation(
                source=r.chunk.source,
                location=r.chunk.location,
                snippet=r.chunk.text[:220],
                score=r.score,
            )
            for r in retrieved
        ]

        context_parts = [
            f"[{i}] Source: {r.chunk.source} ({r.chunk.location}, score={r.score})\n{r.chunk.text}"
            for i, r in enumerate(retrieved, start=1)
        ]
        tool_parts = [
            f"[Tool: {t.tool_name}] {t.output}" for t in tool_traces
        ]

        user_prompt = (
            f"RETRIEVED CONTEXT:\n"
            f"{chr(10).join(context_parts) if context_parts else 'None'}\n\n"
            f"TOOL OUTPUTS:\n"
            f"{chr(10).join(tool_parts) if tool_parts else 'None'}\n\n"
            f"USER QUESTION:\n{query}\n\n"
            "Instructions:\n"
            "- Answer ONLY from the RETRIEVED CONTEXT and TOOL OUTPUTS above.\n"
            "- Include source citations like [Source: filename, location].\n"
            "- If the context does not answer the question, refuse using the configured refusal message."
        )

        llm_res = self.llm.generate(
            prompt=user_prompt,
            system=self.agent_def.system_prompt,
            temperature=self.agent_def.temperature,
            json_mode=False,
            max_tokens=280,
        )
        raw_answer = llm_res.text.strip()
        refused = self._detect_refusal(raw_answer)

        # Ensure output contract citation formatting on non-refusal answers
        final_answer = raw_answer
        if not refused and citations and "[Source:" not in final_answer:
            cite_lines = ", ".join(
                f"[Source: {c.source}, {c.location}]"
                for c in citations[:3]
            )
            final_answer = f"{final_answer}\n\nCitations: {cite_lines}"

        if refused:
            citations_out: List[Citation] = []
        else:
            citations_out = citations

        elapsed = round((time.perf_counter() - start) * 1000.0, 2)
        contract_valid = self._validate_contract(final_answer, citations_out, refused)

        return ChatResponse(
            answer=final_answer,
            citations=citations_out,
            refused=refused,
            refusal_reason="Model refused due to insufficient or out-of-scope evidence." if refused else None,
            tool_calls=tool_traces,
            contract_valid=contract_valid,
            latency_ms=elapsed,
        )
