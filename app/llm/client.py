"""Local Ollama LLM client with structured JSON validation and explicit health errors."""

from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Type, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class OllamaUnavailableError(RuntimeError):
    """Raised when Ollama or the configured local model is unavailable."""


@dataclass
class LLMResult:
    """Raw LLM generation response with usage metadata."""

    text: str
    model: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0


def extract_json_payload(raw_text: str) -> Any:
    """Extract and parse a JSON object or array from model output."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = cleaned.find(open_ch)
        end = cleaned.rfind(close_ch)
        if start != -1 and end > start:
            candidate = cleaned[start : end + 1]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue

    raise ValueError(f"Could not extract valid JSON from LLM response: {raw_text[:250]}")


class BaseLLMClient(ABC):
    """Interface for local or test-injected LLM backends."""

    model: str

    @abstractmethod
    def check_health(self) -> Dict[str, Any]:
        """Verify backend availability and return status info."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0.1,
        json_mode: bool = False,
        max_tokens: int = 1024,
    ) -> LLMResult:
        """Generate text from the model."""

    def generate_json(
        self,
        prompt: str,
        schema_model: Type[T],
        system: str = "",
        temperature: float = 0.1,
        retries: int = 3,
        max_tokens: int = 1200,
    ) -> T:
        """Generate and validate JSON output against a Pydantic model."""
        last_error = ""
        current_prompt = prompt
        for attempt in range(1, retries + 1):
            result = self.generate(
                prompt=current_prompt,
                system=system,
                temperature=temperature,
                json_mode=True,
                max_tokens=max_tokens,
            )
            try:
                payload = extract_json_payload(result.text)
                return schema_model.model_validate(payload)
            except (ValueError, ValidationError) as exc:
                last_error = str(exc)
                if attempt < retries:
                    current_prompt = (
                        f"{prompt}\n\n"
                        f"PREVIOUS OUTPUT FAILED VALIDATION:\n{last_error}\n"
                        f"Return ONLY valid JSON matching the required fields."
                    )
        raise ValueError(
            f"Failed to produce valid {schema_model.__name__} after {retries} attempts: {last_error}"
        )


class OllamaClient(BaseLLMClient):
    """HTTP client for local Ollama inference."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2:1b",
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_latency_ms = 0.0
        self.call_count = 0

    def check_health(self) -> Dict[str, Any]:
        """Verify Ollama daemon is reachable and the target model is installed."""
        url = f"{self.base_url}/api/tags"
        try:
            resp = httpx.get(url, timeout=10.0)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError(
                f"Cannot reach Ollama at {self.base_url}. "
                "Start Ollama (`ollama serve` or launch the Ollama desktop app) and verify "
                f"FORGEAI_OLLAMA_BASE_URL={self.base_url}. Original error: {exc}"
            ) from exc

        data = resp.json()
        models: List[str] = [m.get("name", "") for m in data.get("models", [])]
        if not models:
            raise OllamaUnavailableError(
                f"Ollama is running at {self.base_url}, but no models are installed. "
                f"Run: `ollama pull {self.model}`"
            )

        matched = any(
            m == self.model or m.split(":")[0] == self.model.split(":")[0]
            for m in models
        )
        if self.model not in models and not matched:
            raise OllamaUnavailableError(
                f"Configured model '{self.model}' is not installed in Ollama. "
                f"Available models: {models}. Install with: `ollama pull {self.model}` "
                "or set FORGEAI_OLLAMA_MODEL to one of the available models."
            )
        if self.model not in models and matched:
            # Prefer exact tag if user omitted tag
            exact = next(
                m for m in models if m.split(":")[0] == self.model.split(":")[0]
            )
            self.model = exact

        return {"status": "ok", "base_url": self.base_url, "model": self.model, "installed_models": models}

    def generate(
        self,
        prompt: str,
        system: str = "",
        temperature: float = 0.1,
        json_mode: bool = False,
        max_tokens: int = 1024,
    ) -> LLMResult:
        """Call Ollama /api/chat and record token and latency metrics."""
        messages: List[Dict[str, str]] = []
        if system.strip():
            messages.append({"role": "system", "content": system.strip()})
        messages.append({"role": "user", "content": prompt})

        body: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": 2048,
            },
        }
        if json_mode:
            body["format"] = "json"

        start = time.perf_counter()
        try:
            resp = httpx.post(
                f"{self.base_url}/api/chat",
                json=body,
                timeout=self.timeout,
            )
            if resp.status_code == 404:
                raise OllamaUnavailableError(
                    f"Model '{self.model}' not found on Ollama ({self.base_url}). "
                    f"Run `ollama pull {self.model}`."
                )
            resp.raise_for_status()
        except OllamaUnavailableError:
            raise
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError(
                f"Ollama inference request failed at {self.base_url} for model '{self.model}'. "
                f"Ensure Ollama is running (`ollama serve`) and model is pulled (`ollama pull {self.model}`). "
                f"Error: {exc}"
            ) from exc

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        payload = resp.json()
        text = payload.get("message", {}).get("content", "")
        prompt_tokens = int(payload.get("prompt_eval_count") or 0)
        completion_tokens = int(payload.get("eval_count") or 0)

        self.call_count += 1
        self.total_latency_ms += elapsed_ms
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens

        return LLMResult(
            text=text,
            model=self.model,
            latency_ms=round(elapsed_ms, 2),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
