"""Requirement- and evidence-driven tool selection with strict guardrails."""

from __future__ import annotations

import re
from typing import List, Sequence

from app.schemas.agent import ToolSpec
from app.schemas.requirements import DocumentSummary, RequirementsDoc
from app.tools.registry import ToolRegistry, get_default_registry


_CALC_KEYWORDS = re.compile(
    r"\b(price|cost|total|calculate|calculation|budget|discount|quote|pricing|quantity|sum|percentage|surcharge|fee|amount)\b",
    re.IGNORECASE,
)
_DATE_KEYWORDS = re.compile(
    r"\b(today|current date|deadline|eta|lead time|delivery date|expir|schedule|window|days from now)\b",
    re.IGNORECASE,
)
_HTTP_API_KEYWORDS = re.compile(
    r"\b(weather|forecast|wind|temperature|open-meteo|meteo|live api|http api|external api|restcountries|port weather)\b",
    re.IGNORECASE,
)


def select_tools(
    requirements: RequirementsDoc,
    doc_summaries: Sequence[DocumentSummary],
    registry: ToolRegistry | None = None,
) -> List[ToolSpec]:
    """Attach ONLY the tools genuinely needed by the brief, requirements, and documents."""
    reg = registry or get_default_registry()
    available = set(reg.list_names())

    combined_text = " ".join(
        [
            requirements.brief,
            requirements.agent_purpose,
            requirements.scope,
            " ".join(requirements.must_answer_topics),
        ]
    )
    has_csv = any(doc.file_type.lower() == "csv" for doc in doc_summaries)
    requested = set(requirements.required_tools)

    selected: List[ToolSpec] = []

    # 1. csv_lookup: strictly requires actual CSV data in the document folder
    if "csv_lookup" in available and has_csv:
        meta = reg.get_metadata("csv_lookup")
        selected.append(
            ToolSpec(
                name="csv_lookup",
                description=meta["description"],
                enabled=True,
                rationale="CSV dataset present in knowledge folder; needed for exact row/catalogue lookup.",
            )
        )

    # 2. calculator: only if calculation/pricing/numeric math is requested
    if "calculator" in available and (
        "calculator" in requested or bool(_CALC_KEYWORDS.search(combined_text))
    ):
        meta = reg.get_metadata("calculator")
        selected.append(
            ToolSpec(
                name="calculator",
                description=meta["description"],
                enabled=True,
                rationale="Brief/requirements involve pricing, quantities, or arithmetic calculations.",
            )
        )

    # 3. current_date: only if date/deadline/lead-time reasoning is requested
    if "current_date" in available and (
        "current_date" in requested or bool(_DATE_KEYWORDS.search(combined_text))
    ):
        meta = reg.get_metadata("current_date")
        selected.append(
            ToolSpec(
                name="current_date",
                description=meta["description"],
                enabled=True,
                rationale="Brief/requirements reference deadlines, dates, or lead times.",
            )
        )

    # 4. public_http_api: strict opt-in ONLY when live weather/external public API is explicitly required
    if "public_http_api" in available and bool(_HTTP_API_KEYWORDS.search(combined_text)):
        meta = reg.get_metadata("public_http_api")
        selected.append(
            ToolSpec(
                name="public_http_api",
                description=meta["description"],
                enabled=True,
                rationale="Brief explicitly requires live weather or public HTTP API data.",
            )
        )

    return selected
