"""Offline tests for document ingestion (PDF, CSV, MD) and chunking."""

from pathlib import Path
from app.ingestion.chunker import chunk_documents
from app.ingestion.loader import inspect_folder, load_folder
from app.schemas.agent import ChunkingConfig
from scripts.generate_demo_data import generate_demo1_hr, generate_demo2_procurement


def test_pdf_and_csv_ingestion_and_chunking(tmp_path: Path) -> None:
    d1 = generate_demo1_hr()
    units, summaries = load_folder(d1)
    assert len(summaries) == 3
    assert all(s.file_type == "pdf" for s in summaries)
    assert all(s.char_count > 200 for s in summaries)

    chunks = chunk_documents(units, ChunkingConfig(chunk_size=400, chunk_overlap=50))
    assert len(chunks) >= 6
    assert all(c.source.endswith(".pdf") and "page" in c.location for c in chunks)

    d2 = generate_demo2_procurement()
    units2, summaries2 = load_folder(d2)
    file_types = {s.file_type for s in summaries2}
    assert file_types == {"csv", "pdf"}
    chunks2 = chunk_documents(units2, ChunkingConfig(chunk_size=450, csv_rows_per_chunk=4))
    csv_chunks = [c for c in chunks2 if c.file_type == "csv"]
    assert len(csv_chunks) >= 5
    assert any("SP-1001" in c.text for c in csv_chunks)


def test_inspect_folder_missing_raises(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    try:
        inspect_folder(missing)
        assert False, "Expected FileNotFoundError"
    except FileNotFoundError:
        pass
