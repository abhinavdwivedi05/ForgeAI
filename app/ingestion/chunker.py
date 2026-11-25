"""Configurable document chunker preserving source and location metadata."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List

from app.ingestion.loader import DocumentUnit
from app.schemas.agent import ChunkingConfig


@dataclass
class TextChunk:
    """Retrievable chunk with citation metadata."""

    chunk_id: str
    source: str
    relative_path: str
    file_type: str
    location: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


def _split_text_with_overlap(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """Split text on paragraph/sentence boundaries respecting chunk_size and overlap."""
    normalized = re.sub(r"\n{3,}", "\n\n", text.strip())
    if len(normalized) <= chunk_size:
        return [normalized] if normalized else []

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", normalized) if p.strip()]
    chunks: List[str] = []
    current = ""

    def flush_with_overlap(buf: str) -> str:
        chunks.append(buf.strip())
        if chunk_overlap <= 0:
            return ""
        return buf[-chunk_overlap:].strip()

    for para in paragraphs:
        if len(para) > chunk_size:
            sentences = re.split(r"(?<=[.!?])\s+", para)
            for sent in sentences:
                if len(sent) > chunk_size:
                    if current:
                        current = flush_with_overlap(current)
                    step = max(1, chunk_size - chunk_overlap)
                    for i in range(0, len(sent), step):
                        part = sent[i : i + chunk_size].strip()
                        if part:
                            chunks.append(part)
                    current = ""
                elif len(current) + len(sent) + 1 <= chunk_size:
                    current = f"{current} {sent}".strip()
                else:
                    if current:
                        current = flush_with_overlap(current)
                    current = f"{current} {sent}".strip() if current else sent
        elif len(current) + len(para) + 2 <= chunk_size:
            current = f"{current}\n\n{para}".strip()
        else:
            if current:
                current = flush_with_overlap(current)
            current = f"{current}\n\n{para}".strip() if current else para

    if current.strip():
        chunks.append(current.strip())
    return chunks


def _chunk_csv_unit(unit: DocumentUnit, rows_per_chunk: int, start_idx: int) -> List[TextChunk]:
    if unit.metadata.get("is_summary"):
        return [
            TextChunk(
                chunk_id=f"{unit.source}::summary::{start_idx}",
                source=unit.source,
                relative_path=unit.relative_path,
                file_type=unit.file_type,
                location=unit.location,
                text=unit.text,
                metadata=dict(unit.metadata),
            )
        ]

    lines = [ln for ln in unit.text.splitlines() if ln.strip()]
    columns = unit.metadata.get("columns", [])
    header = f"Columns: {', '.join(columns)}" if columns else ""
    out: List[TextChunk] = []
    for i in range(0, len(lines), rows_per_chunk):
        batch = lines[i : i + rows_per_chunk]
        start_row = i + 1
        end_row = i + len(batch)
        body = f"[{unit.source}] {header}\n" + "\n".join(batch)
        out.append(
            TextChunk(
                chunk_id=f"{unit.source}::rows_{start_row}_{end_row}::{start_idx + len(out)}",
                source=unit.source,
                relative_path=unit.relative_path,
                file_type=unit.file_type,
                location=f"rows {start_row}-{end_row}",
                text=body,
                metadata={"start_row": start_row, "end_row": end_row},
            )
        )
    return out


def chunk_documents(units: List[DocumentUnit], config: ChunkingConfig) -> List[TextChunk]:
    """Chunk loaded DocumentUnits into TextChunks using the given ChunkingConfig."""
    chunks: List[TextChunk] = []
    for unit in units:
        if unit.file_type == "csv":
            chunks.extend(
                _chunk_csv_unit(unit, config.csv_rows_per_chunk, len(chunks))
            )
            continue

        pieces = _split_text_with_overlap(
            unit.text, config.chunk_size, config.chunk_overlap
        )
        for piece_idx, piece in enumerate(pieces, start=1):
            loc = unit.location if len(pieces) == 1 else f"{unit.location}, part {piece_idx}"
            chunks.append(
                TextChunk(
                    chunk_id=f"{unit.source}::{unit.location}::{len(chunks)}",
                    source=unit.source,
                    relative_path=unit.relative_path,
                    file_type=unit.file_type,
                    location=loc,
                    text=piece,
                    metadata=dict(unit.metadata),
                )
            )
    return chunks
