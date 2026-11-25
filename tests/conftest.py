"""Shared deterministic test helpers and mock LLM client (for offline tests only)."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from app.llm.client import BaseLLMClient, LLMResult


class ScriptedMockLLM(BaseLLMClient):
    """Deterministic mock LLM for offline unit testing without Ollama."""

    def __init__(self, responses: Dict[str, str] | None = None, default_answer: str = "") -> None:
        self.model = "mock-offline-model"
        self.responses = responses or {}
        self.default_answer = default_answer
        self.calls: List[str] = []

    def check_health(self) -> Dict[str, Any]:
        return {"status": "ok", "model": self.model}

    def generate(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0.1,
        json_mode: bool = False,
        max_tokens: int = 1024,
    ) -> LLMResult:
        self.calls.append(prompt)
        for key, val in self.responses.items():
            if key.lower() in prompt.lower() or key.lower() in system.lower():
                return LLMResult(text=val, model=self.model, latency_ms=1.0)
        if json_mode:
            return LLMResult(text=json.dumps({"ok": True}), model=self.model, latency_ms=1.0)
        return LLMResult(
            text=self.default_answer or "Based on the policy documents, annual leave is 22 days.",
            model=self.model,
            latency_ms=1.0,
        )
