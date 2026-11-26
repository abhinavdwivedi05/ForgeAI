"""Safe, bounded tool registry for generated agents."""

from __future__ import annotations

import ast
import csv
import logging
import operator
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)


@dataclass
class ToolResult:
    """Result returned from executing a registered tool."""

    tool_name: str
    success: bool
    output: str
    raw: Any = None


_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_ALLOWED_FUNCS = {"round": round, "min": min, "max": max, "abs": abs}


def _safe_eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        left = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return float(_ALLOWED_BINOPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY:
        return float(_ALLOWED_UNARY[type(node.op)](_safe_eval_node(node.operand)))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _ALLOWED_FUNCS
        and not node.keywords
    ):
        args = [_safe_eval_node(arg) for arg in node.args]
        return float(_ALLOWED_FUNCS[node.func.id](*args))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def run_calculator(expression: str) -> ToolResult:
    """Safely evaluate an arithmetic expression without eval()."""
    cleaned = expression.strip().replace(",", "")
    if not cleaned:
        return ToolResult("calculator", False, "Empty expression")
    try:
        tree = ast.parse(cleaned, mode="eval")
        value = _safe_eval_node(tree)
        if value.is_integer():
            formatted = str(int(value))
        else:
            formatted = f"{value:.4f}".rstrip("0").rstrip(".")
        return ToolResult("calculator", True, f"{cleaned} = {formatted}", raw=value)
    except Exception as exc:  # noqa: BLE001
        return ToolResult("calculator", False, f"Calculation error: {exc}")


def run_current_date(tz: str = "UTC") -> ToolResult:
    """Return the current date and day of week."""
    now = datetime.now(timezone.utc)
    if tz.lower() == "local":
        now = datetime.now()
    formatted = now.strftime("%Y-%m-%d (%A)")
    return ToolResult("current_date", True, formatted, raw=now.date().isoformat())


_CSV_QUERY_STOPWORDS = {
    "what", "when", "where", "which", "who", "whom", "whose", "how", "why",
    "is", "are", "was", "were", "be", "been", "being", "do", "does", "did",
    "can", "could", "may", "might", "will", "would", "shall", "should",
    "have", "has", "had", "the", "a", "an", "of", "for", "in", "on", "at",
    "to", "from", "by", "with", "and", "or", "not", "this", "that", "these",
    "those", "there", "their", "many", "much", "unit", "price", "cost",
    "stock", "qty", "quantity", "reorder", "level", "lead", "time", "days",
    "supplier", "warehouse", "location", "category", "system", "compatible",
    "engine", "part", "parts", "item", "items", "usd", "calculate", "total",
    "quote", "find", "lookup", "show", "tell", "give", "me", "please",
}

_ID_TOKEN_RE = re.compile(r"\b[a-zA-Z]{1,6}[-_]\d{2,}[a-zA-Z0-9-]*\b")


def run_csv_lookup(
    query: str,
    document_folder: str,
    max_rows: int = 8,
) -> ToolResult:
    """Look up matching rows across CSV files inside document_folder."""
    folder = Path(document_folder)
    if not folder.exists():
        return ToolResult("csv_lookup", False, f"Folder not found: {document_folder}")

    csv_files = sorted(folder.rglob("*.csv"))
    if not csv_files:
        return ToolResult("csv_lookup", False, "No CSV files found in document folder.")

    cleaned_query = re.sub(r"[^\w\s.-]", " ", query)
    raw_tokens = [t.lower() for t in cleaned_query.split() if len(t) >= 2]
    id_tokens = list(dict.fromkeys(m.lower() for m in _ID_TOKEN_RE.findall(cleaned_query)))
    content_terms = [
        t for t in raw_tokens
        if t not in _CSV_QUERY_STOPWORDS and t not in id_tokens
    ]

    logger.debug(
        "csv_lookup args: query=%r folder=%r id_tokens=%s content_terms=%s",
        query,
        document_folder,
        id_tokens,
        content_terms,
    )

    matches: List[Dict[str, Any]] = []
    for csv_path in csv_files:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader, start=1):
                # Match strictly against cell values (not column headers)
                cell_values = [str(v or "").strip() for v in row.values()]
                values_lower = " ".join(cell_values).lower()
                value_tokens = set(re.findall(r"[a-z0-9][a-z0-9_.-]*", values_lower))

                if id_tokens:
                    # Require every queried identifier (e.g. SP-1001, SP-9999) to match a real cell token
                    id_hits = sum(
                        1
                        for code in id_tokens
                        if code in value_tokens
                        or any(str(v).strip().lower() == code for v in cell_values)
                    )
                    if id_hits < len(id_tokens):
                        continue
                    term_hits = sum(
                        1
                        for t in content_terms
                        if t in value_tokens or (len(t) >= 4 and t in values_lower)
                    )
                    score = 100 * id_hits + term_hits
                else:
                    if not content_terms:
                        continue
                    term_hits = sum(
                        1
                        for t in content_terms
                        if t in value_tokens or (len(t) >= 4 and t in values_lower)
                    )
                    if term_hits == 0:
                        continue
                    score = term_hits

                matches.append(
                    {
                        "file": csv_path.name,
                        "row": idx,
                        "score": score,
                        "exact_id_match": bool(id_tokens),
                        "data": dict(row),
                    }
                )

    matches.sort(key=lambda m: m["score"], reverse=True)
    top = matches[:max_rows]
    logger.debug(
        "csv_lookup matched %d row(s); returning top %d: %s",
        len(matches),
        len(top),
        [(m["file"], m["row"], m["data"].get("part_id")) for m in top],
    )

    if not top:
        if id_tokens:
            return ToolResult(
                "csv_lookup",
                True,
                f"No matching CSV rows found for identifier(s): {', '.join(t.upper() for t in id_tokens)}.",
                raw=[],
            )
        return ToolResult("csv_lookup", True, "No matching CSV rows found.", raw=[])

    lines = []
    for m in top:
        cols = " | ".join(f"{k}: {v}" for k, v in m["data"].items())
        lines.append(f"[{m['file']} row {m['row']}] {cols}")
    output = "\n".join(lines)
    logger.debug("csv_lookup tool output:\n%s", output)
    return ToolResult("csv_lookup", True, output, raw=top)


def run_public_http_api(
    endpoint: str = "open_meteo",
    latitude: float = 51.9244,
    longitude: float = 4.4777,
    country: Optional[str] = None,
) -> ToolResult:
    """Call a keyless public HTTP API (Open-Meteo weather or REST Countries)."""
    try:
        if endpoint == "restcountries" and country:
            url = f"https://restcountries.com/v3.1/name/{country.strip()}"
            resp = httpx.get(url, timeout=10.0)
            resp.raise_for_status()
            data = resp.json()[0]
            name = data.get("name", {}).get("common", country)
            currencies = ", ".join(data.get("currencies", {}).keys())
            region = data.get("region", "")
            summary = f"Country: {name} | Region: {region} | Currencies: {currencies}"
            return ToolResult("public_http_api", True, summary, raw=data)

        url = (
            "https://api.open-meteo.com/v1/forecast"
            f"?latitude={latitude}&longitude={longitude}&current_weather=true"
        )
        resp = httpx.get(url, timeout=10.0)
        resp.raise_for_status()
        data = resp.json()
        cw = data.get("current_weather", {})
        summary = (
            f"Open-Meteo ({latitude}, {longitude}): "
            f"temp={cw.get('temperature')}C, windspeed={cw.get('windspeed')} km/h, "
            f"time={cw.get('time')}"
        )
        return ToolResult("public_http_api", True, summary, raw=cw)
    except Exception as exc:  # noqa: BLE001
        return ToolResult("public_http_api", False, f"Public HTTP API error: {exc}")


class ToolRegistry:
    """Registry holding ForgeAI's available runtime tools."""

    def __init__(self) -> None:
        self._tools: Dict[str, Dict[str, Any]] = {}

    def register(
        self,
        name: str,
        description: str,
        fn: Callable[..., ToolResult],
        when_to_use: str,
    ) -> None:
        self._tools[name] = {
            "name": name,
            "description": description,
            "fn": fn,
            "when_to_use": when_to_use,
        }

    def list_names(self) -> List[str]:
        return list(self._tools.keys())

    def get_metadata(self, name: str) -> Dict[str, Any]:
        if name not in self._tools:
            raise KeyError(f"Unknown tool '{name}'")
        meta = dict(self._tools[name])
        meta.pop("fn", None)
        return meta

    def execute(self, name: str, **kwargs: Any) -> ToolResult:
        if name not in self._tools:
            return ToolResult(name, False, f"Tool '{name}' is not registered.")
        fn = self._tools[name]["fn"]
        return fn(**kwargs)


def get_default_registry() -> ToolRegistry:
    """Create and populate the standard 4-tool ForgeAI registry."""
    reg = ToolRegistry()
    reg.register(
        name="csv_lookup",
        description="Look up exact rows and columns from CSV datasets in the knowledge folder.",
        fn=run_csv_lookup,
        when_to_use="Attach ONLY when CSV files exist and queries require tabular/catalogue lookup.",
    )
    reg.register(
        name="calculator",
        description="Safely compute arithmetic expressions, totals, percentages, and pricing.",
        fn=run_calculator,
        when_to_use="Attach when queries require arithmetic, pricing totals, quantities, or numeric calculations.",
    )
    reg.register(
        name="public_http_api",
        description="Query keyless public HTTP APIs (Open-Meteo weather or REST Countries).",
        fn=run_public_http_api,
        when_to_use="Attach ONLY when live weather, marine forecast, or external country API lookups are explicitly requested.",
    )
    reg.register(
        name="current_date",
        description="Retrieve the current UTC/local date for deadlines, schedules, or lead times.",
        fn=run_current_date,
        when_to_use="Attach when queries involve current dates, deadlines, expiry, or ETA calculations.",
    )
    return reg
