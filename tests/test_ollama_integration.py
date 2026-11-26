"""Live Ollama integration tests (requires running Ollama with llama3.2:1b)."""

import pytest

from app.config import get_settings
from app.llm.client import OllamaClient, OllamaUnavailableError
from app.runner.agent_runner import AgentRunner


@pytest.mark.ollama
def test_ollama_live_health_and_generation() -> None:
    settings = get_settings()
    client = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        timeout=settings.ollama_timeout,
    )
    try:
        health = client.check_health()
    except OllamaUnavailableError as exc:
        pytest.skip(f"Ollama unavailable for live integration test: {exc}")

    assert health["status"] == "ok"
    res = client.generate("Reply with one word: READY", temperature=0.0, max_tokens=20)
    assert len(res.text.strip()) > 0


@pytest.mark.ollama
def test_ollama_live_procurement_lookup_and_refusals() -> None:
    settings = get_settings()
    client = OllamaClient(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        timeout=settings.ollama_timeout,
    )
    try:
        client.check_health()
    except OllamaUnavailableError as exc:
        pytest.skip(f"Ollama unavailable for live integration test: {exc}")

    runner = AgentRunner.from_json(
        "artifacts/demo2_procurement/agent_definition.json", llm=client
    )

    valid = runner.answer("What is the unit price of SP-1001?")
    assert valid.refused is False
    assert "420" in valid.answer
    assert any(c.source == "spares_catalogue.csv" and c.location == "row 1" for c in valid.citations)

    missing = runner.answer("What is the unit price of SP-9999?")
    assert missing.refused is True
    assert "420" not in missing.answer and "640" not in missing.answer

    oos = runner.answer("What is the CEO salary?")
    assert oos.refused is True
