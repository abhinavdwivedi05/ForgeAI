"""Document loaders for PDF (PyMuPDF), CSV, TXT, and Markdown."""

from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pymupdf

from app.schemas.requirements import DocumentSummary

SUPPORTED_EXTENSIONS = {".pdf", ".csv", ".txt", ".md"}

STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "have", "has", "will", "not", "but", "can", "all", "any", "per", "may",
    "must", "shall", "should", "into", "about", "their", "they", "them", "its",
    "you", "your", "our", "who", "what", "when", "where", "which", "how",
}


@dataclass
class DocumentUnit:
    """Logical extracted unit (PDF page, CSV table/section, or text document)."""

    source: str
    relative_path: str
    file_type: str
    location: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


def _extract_key_terms(text: str, top_n: int = 8) -> List[str]:
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", text.lower())
    filtered = [t for t in tokens if t not in STOPWORDS]
    counts = Counter(filtered)
    return [word for word, _ in counts.most_common(top_n)]


def _load_pdf(path: Path, root: Path) -> Tuple[List[DocumentUnit], int]:
    units: List[DocumentUnit] = []
    doc = pymupdf.open(str(path))
    try:
        page_count = len(doc)
        for idx in range(page_count):
            page = doc[idx]
            text = page.get_text("text").strip()
            if text:
                units.append(
                    DocumentUnit(
                        source=path.name,
                        relative_path=str(path.relative_to(root)).replace("\\", "/"),
                        file_type="pdf",
                        location=f"page {idx + 1}",
                        text=text,
                        metadata={"page": idx + 1, "total_pages": page_count},
                    )
                )
    finally:
        doc.close()
    return units, page_count


def _load_csv(path: Path, root: Path) -> Tuple[List[DocumentUnit], int]:
    units: List[DocumentUnit] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        rows = list(reader)

    if not rows:
        return units, 0

    header_line = ", ".join(fieldnames)
    summary_text = (
        f"CSV Catalogue/Table: {path.name}\n"
        f"Columns ({len(fieldnames)}): {header_line}\n"
        f"Total Rows: {len(rows)}"
    )
    units.append(
        DocumentUnit(
            source=path.name,
            relative_path=str(path.relative_path if hasattr(path, "relative_path") else path.relative_to(root)).replace("\\", "/"),
            file_type="csv",
            location="table summary",
            text=summary_text,
            metadata={"columns": fieldnames, "row_count": len(rows), "is_summary": True},
        )
    )

    row_lines: List[str] = []
    for idx, row in enumerate(rows, start=1):
        formatted = " | ".join(
            f"{k}: {(v or '').strip()}" for k, v in row.items() if k is not None
        )
        row_lines.append(f"Row {idx}: {formatted}")

    units.append(
        DocumentUnit(
            source=path.name,
            relative_path=str(path.relative_to(root)).replace("\\", "/"),
            file_type="csv",
            location=f"rows 1-{len(rows)}",
            text="\n".join(row_lines),
            metadata={
                "columns": fieldnames,
                "row_count": len(rows),
                "rows": rows,
                "is_summary": False,
            },
        )
    )
    return units, len(rows)


def _load_text(path: Path, root: Path, file_type: str) -> Tuple[List[DocumentUnit], int]:
    content = path.read_text(encoding="utf-8", errors="replace").strip()
    if not content:
        return [], 0
    lines = content.splitlines()
    return [
        DocumentUnit(
            source=path.name,
            relative_path=str(path.relative_to(root)).replace("\\", "/"),
            file_type=file_type,
            location=f"lines 1-{len(lines)}",
            text=content,
            metadata={"line_count": len(lines)},
        )
    ], len(lines)


def load_folder(folder_path: str | Path) -> Tuple[List[DocumentUnit], List[DocumentSummary]]:
    """Load all supported documents from a folder into logical units and summaries."""
    root = Path(folder_path)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Document folder does not exist: {folder_path}")

    files = sorted(
        p for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in SUPPORTED_EXTENSIONS
        and p.name.lower() != "brief.txt"
    )
    if not files:
        raise ValueError(
            f"No supported documents ({', '.join(sorted(SUPPORTED_EXTENSIONS))}) found in {folder_path}"
        )

    all_units: List[DocumentUnit] = []
    summaries: List[DocumentSummary] = []

    for file_path in files:
        ext = file_path.suffix.lower()
        if ext == ".pdf":
            units, unit_count = _load_pdf(file_path, root)
            ftype = "pdf"
        elif ext == ".csv":
            units, unit_count = _load_csv(file_path, root)
            ftype = "csv"
        else:
            ftype = ext.lstrip(".")
            units, unit_count = _load_text(file_path, root, ftype)

        all_units.extend(units)
        combined_text = "\n".join(u.text for u in units)
        summaries.append(
            DocumentSummary(
                filename=file_path.name,
                relative_path=str(file_path.relative_to(root)).replace("\\", "/"),
                file_type=ftype,
                unit_count=unit_count,
                char_count=len(combined_text),
                key_terms=_extract_key_terms(combined_text),
                preview=combined_text[:350].replace("\n", " ").strip(),
            )
        )

    return all_units, summaries


def inspect_folder(folder_path: str | Path) -> List[DocumentSummary]:
    """Return document summaries without exposing full raw units."""
    _, summaries = load_folder(folder_path)
    return summaries
