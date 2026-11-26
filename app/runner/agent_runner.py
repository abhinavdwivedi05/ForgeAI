"""Generic runner that loads any declarative AgentDefinition JSON and executes grounded queries."""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.config import PROJECT_ROOT
from app.ingestion.chunker import TextChunk, chunk_documents
from app.ingestion.loader import load_folder
from app.llm.client import BaseLLMClient, OllamaClient
from app.retrieval.embeddings import EmbeddingProvider
from app.retrieval.index import HybridRetriever, RetrievedChunk
from app.schemas.agent import AgentDefinition
from app.schemas.report import ChatResponse, Citation, ToolCallTrace
from app.tools.registry import ToolRegistry, ToolResult, get_default_registry

logger = logging.getLogger(__name__)


_CALC_EXPR_RE = re.compile(r"(\d+(?:\.\d+)?\s*[-+*/]\s*\d+(?:\.\d+)?(?:\s*[-+*/]\s*\d+(?:\.\d+)?)*)")
_DATE_QUERY_RE = re.compile(r"\b(today|current date|what date|what day|deadline from today)\b", re.I)
_HTTP_QUERY_RE = re.compile(r"\b(weather|forecast|temperature|wind|country currency|country info)\b", re.I)
_CSV_QUERY_RE = re.compile(
    r"\b(part|sku|sp-\d+|sup-\d+|price|cost|stock|qty|quantity|supplier|catalogue|catalog|lead time|warehouse|row|engine|filter|gasket|pump|injector|valve|seal|radar|alarm|magnetron|battery|scanner|how much|available)\b",
    re.I,
)
_QUERY_ID_RE = re.compile(r"\b[a-zA-Z]{1,6}[-_]\d{2,}[a-zA-Z0-9-]*\b")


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

    def _run_applicable_tools(self, query: str) -> Tuple[List[ToolCallTrace], List[Dict[str, Any]]]:
        traces: List[ToolCallTrace] = []
        csv_matches: List[Dict[str, Any]] = []

        if "csv_lookup" in self.enabled_tools and _CSV_QUERY_RE.search(query):
            args = {
                "query": query,
                "document_folder": str(self.doc_folder),
                "max_rows": 6,
            }
            logger.debug("Executing tool csv_lookup with args=%s", args)
            res: ToolResult = self.registry.execute("csv_lookup", **args)
            if isinstance(res.raw, list):
                csv_matches = res.raw
            logger.debug(
                "Tool csv_lookup result: success=%s matches=%d output=%r",
                res.success,
                len(csv_matches),
                res.output,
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

        return traces, csv_matches

    def _detect_refusal(self, answer_text: str) -> bool:
        lower = answer_text.lower()
        extra_markers = (
            "[refused]",
            "not available from the provided",
            "not explicitly stated in the provided",
            "not found in the provided",
            "does not exist in the provided",
        )
        if any(marker in lower for marker in extra_markers):
            return True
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

    @staticmethod
    def _format_authoritative_csv_answer(
        query: str,
        csv_matches: List[Dict[str, Any]],
        tool_traces: List[ToolCallTrace],
    ) -> str:
        """Build a concise, strictly grounded fallback answer directly from exact CSV row(s)."""
        primary = csv_matches[0]
        data = primary.get("data", {})
        filename = primary.get("file", "catalogue.csv")
        row_num = primary.get("row", "?")
        q_lower = query.lower()

        details = []
        if "part_id" in data and "part_name" in data:
            details.append(f"{data['part_id']} ({data['part_name']})")
        elif data:
            first_k, first_v = next(iter(data.items()))
            details.append(f"{first_k}: {first_v}")

        # Highlight queried fields first, then include key attributes
        if any(w in q_lower for w in ("price", "cost", "how much")) and "unit_price_usd" in data:
            details.append(f"has a unit price of ${data['unit_price_usd']} USD")
        if any(w in q_lower for w in ("stock", "qty", "quantity", "available")) and "stock_qty" in data:
            details.append(f"has {data['stock_qty']} units in stock (reorder level: {data.get('reorder_level', 'N/A')})")
        if "lead" in q_lower and "lead_time_days" in data:
            details.append(f"has a lead time of {data['lead_time_days']} days")
        if "supplier" in q_lower and "supplier_id" in data:
            details.append(f"is supplied by {data['supplier_id']}")
        if "warehouse" in q_lower and "warehouse_location" in data:
            details.append(f"is located at {data['warehouse_location']}")
        if "engine" in q_lower and "compatible_engine" in data:
            details.append(f"is compatible with {data['compatible_engine']}")

        if len(details) == 1:
            summary_fields = ", ".join(f"{k}: {v}" for k, v in data.items())
            body = f"Based on {filename}, {summary_fields}."
        else:
            body = f"Based on the authoritative CSV record, {' '.join(details)}."

        calc_traces = [t for t in tool_traces if t.tool_name == "calculator" and t.output]
        if calc_traces:
            body = f"{body} Calculation: {calc_traces[0].output}."

        return f"{body}\n\nCitations: [Source: {filename}, row {row_num}]"

    def answer(self, query: str) -> ChatResponse:
        """Execute a user query using retrieval, attached tools, and strict grounding."""
        start = time.perf_counter()
        retrieved: List[RetrievedChunk] = self.retriever.search(query)
        tool_traces, csv_matches = self._run_applicable_tools(query)

        has_csv_hits = len(csv_matches) > 0
        csv_ran = any(t.tool_name == "csv_lookup" for t in tool_traces)
        has_other_tool_hits = any(
            t.tool_name != "csv_lookup" and t.output for t in tool_traces
        )

        # If query references an explicit identifier (e.g. SP-9999) not found in CSV OR retrieved text, refuse cleanly
        queried_ids = [m.lower() for m in _QUERY_ID_RE.findall(query)]
        if queried_ids and not has_csv_hits:
            retrieved_blob = " ".join(r.chunk.text.lower() for r in retrieved)
            missing_ids = [qid for qid in queried_ids if qid not in retrieved_blob]
            if missing_ids:
                elapsed = round((time.perf_counter() - start) * 1000.0, 2)
                return ChatResponse(
                    answer=(
                        f"{self.agent_def.output_contract.refusal_message_template} "
                        f"No record matching {', '.join(m.upper() for m in missing_ids)} was found."
                    ),
                    citations=[],
                    refused=True,
                    refusal_reason=f"Requested identifier(s) not found: {missing_ids}",
                    tool_calls=tool_traces,
                    contract_valid=True,
                    latency_ms=elapsed,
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

        # When csv_lookup returned exact row match(es), prioritize CSV row citations and avoid distracting unrelated CSV chunks
        citations: List[Citation] = []
        if has_csv_hits:
            for m in csv_matches[:3]:
                row_snippet = " | ".join(f"{k}: {v}" for k, v in m["data"].items())
                citations.append(
                    Citation(
                        source=m["file"],
                        location=f"row {m['row']}",
                        snippet=row_snippet[:220],
                        score=1.0 if m.get("exact_id_match") else 0.9,
                    )
                )
            filtered_retrieved = [
                r for r in retrieved
                if r.chunk.file_type != "csv"
                or any(
                    str(m["data"].get("part_id", "")).lower() in r.chunk.text.lower()
                    for m in csv_matches
                    if m["data"].get("part_id")
                )
            ]
        else:
            filtered_retrieved = retrieved

        for r in filtered_retrieved:
            citations.append(
                Citation(
                    source=r.chunk.source,
                    location=r.chunk.location,
                    snippet=r.chunk.text[:220],
                    score=r.score,
                )
            )

        context_parts = [
            f"[{i}] Source: {r.chunk.source} ({r.chunk.location}, score={r.score})\n{r.chunk.text}"
            for i, r in enumerate(filtered_retrieved, start=1)
        ]
        tool_parts = [
            f"[Tool: {t.tool_name}] {t.output}" for t in tool_traces
        ]

        if has_csv_hits:
            # Put authoritative tool output FIRST so compact local models do not get distracted by PDF chunks
            user_prompt = (
                f"AUTHORITATIVE TOOL OUTPUTS (EXACT DATABASE RECORDS):\n"
                f"{chr(10).join(tool_parts)}\n\n"
                f"SUPPORTING RETRIEVED CONTEXT:\n"
                f"{chr(10).join(context_parts) if context_parts else 'None'}\n\n"
                f"USER QUESTION:\n{query}\n\n"
                "Instructions:\n"
                "- Use the AUTHORITATIVE TOOL OUTPUTS above as the primary source of truth.\n"
                "- State the exact matching value(s) (such as unit_price_usd) directly.\n"
                "- Cite the exact CSV row as [Source: <filename>, row <N>].\n"
                "- Do NOT claim the item is missing when it appears in AUTHORITATIVE TOOL OUTPUTS."
            )
        else:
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

        logger.debug("LLM user_prompt passed:\n%s", user_prompt)
        llm_res = self.llm.generate(
            prompt=user_prompt,
            system=self.agent_def.system_prompt,
            temperature=self.agent_def.temperature,
            json_mode=False,
            max_tokens=280,
        )
        raw_answer = llm_res.text.strip()
        refused = self._detect_refusal(raw_answer)

        # Consistency guard: if csv_lookup returned an authoritative match, never let the model falsely refuse
        # or contradict the exact matched row
        if has_csv_hits and refused:
            logger.warning(
                "Model contradicted successful csv_lookup (%s); enforcing authoritative tool record.",
                [m["data"].get("part_id") for m in csv_matches[:2]],
            )
            raw_answer = self._format_authoritative_csv_answer(
                query, csv_matches, tool_traces
            )
            refused = False
        elif has_csv_hits and len(csv_matches) == 1:
            # Verify the model didn't invent a wrong price or omit the exact matched part/price when price was asked
            row_data = csv_matches[0]["data"]
            price_val = str(row_data.get("unit_price_usd", "")).strip()
            part_id_val = str(row_data.get("part_id", "")).strip()
            asking_price = any(w in query.lower() for w in ("price", "cost", "how much"))
            if asking_price and price_val:
                norm_ans = raw_answer.replace(",", "")
                price_short = price_val.rstrip("0").rstrip(".") if "." in price_val else price_val
                if price_val not in norm_ans and price_short not in norm_ans:
                    logger.warning(
                        "Model omitted/mismatched authoritative price (%s) for %s; enforcing authoritative record.",
                        price_val,
                        part_id_val,
                    )
                    raw_answer = self._format_authoritative_csv_answer(
                        query, csv_matches, tool_traces
                    )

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
