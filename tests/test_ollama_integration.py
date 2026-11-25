"""Live Ollama integration tests (requires running Ollama with llama3.2:1b)."""

import pytest

from app.config import get_settings
from app.llm.client import OllamaClient, OllamaUnavailableError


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
