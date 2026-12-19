"""Provider-agnostic LLM client supporting Groq, Gemini, OpenAI, and Ollama."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol

from openai import OpenAI

from solution.config import LLMSettings, estimate_cost_usd, get_llm_settings


@dataclass
class LLMResponse:
    """Raw JSON text and token/latency telemetry from an LLM call."""

    content: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float
    model: str


class LLMClientProtocol(Protocol):
    """Protocol for dependency injection and easy mocking in tests."""

    def complete_json(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        ...


def extract_json_object(text: str) -> dict:
    """Extract a JSON object from raw text, stripping optional markdown fences."""
    cleaned = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.S)
    if fence:
        cleaned = fence.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


class OpenAICompatibleLLMClient:
    """Unified client for Groq, Gemini, OpenAI, and Ollama via OpenAI-compatible API."""

    def __init__(
        self,
        settings: LLMSettings | None = None,
        fallback_settings: LLMSettings | None = None,
    ) -> None:
        self.settings = settings or get_llm_settings()
        if fallback_settings is not None:
            self.fallback_settings = fallback_settings
        else:
            fb_provider = os.getenv("FALLBACK_LLM_PROVIDER", "").strip()
            fb_model = os.getenv("FALLBACK_LLM_MODEL", "").strip() or None
            self.fallback_settings = (
                get_llm_settings(provider_override=fb_provider, model_override=fb_model)
                if fb_provider
                else None
            )

    def complete_json(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Call primary provider and fall back if configured and primary fails."""
        try:
            return self._call_provider(self.settings, system_prompt, user_prompt)
        except Exception as primary_exc:
            if self.fallback_settings and self.fallback_settings.api_key:
                try:
                    return self._call_provider(self.fallback_settings, system_prompt, user_prompt)
                except Exception as fallback_exc:
                    raise RuntimeError(
                        f"Primary ({self.settings.provider}) failed: {primary_exc} | "
                        f"Fallback ({self.fallback_settings.provider}) failed: {fallback_exc}"
                    ) from fallback_exc
            raise

    @staticmethod
    def _call_provider(settings: LLMSettings, system_prompt: str, user_prompt: str) -> LLMResponse:
        if not settings.api_key:
            raise RuntimeError(
                f"Missing API key for provider '{settings.provider}'. "
                "Set it in your .env file (see .env.example)."
            )

        if settings.provider == "gemini":
            return OpenAICompatibleLLMClient._call_gemini_native(settings, system_prompt, user_prompt)

        client = OpenAI(api_key=settings.api_key, base_url=settings.base_url, timeout=14.0)
        t0 = time.perf_counter()
        try:
            resp = client.chat.completions.create(
                model=settings.model,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
        except Exception as exc:
            raise RuntimeError(f"[{settings.provider}/{settings.model} @ {settings.base_url}] {exc}") from exc
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        usage = getattr(resp, "usage", None)
        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
        content = resp.choices[0].message.content or "{}"
        return LLMResponse(
            content=content,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
            cost_usd=estimate_cost_usd(settings.model, in_tok, out_tok),
            model=f"{settings.provider}/{settings.model}",
        )

    @staticmethod
    def _call_gemini_native(settings: LLMSettings, system_prompt: str, user_prompt: str) -> LLMResponse:
        model_id = settings.model.removeprefix("models/")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={settings.api_key}"
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        body = None
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                with urllib.request.urlopen(req, timeout=14.0) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="ignore")
                last_exc = RuntimeError(f"[gemini/{model_id}] HTTP {exc.code}: {err_body[:300]}")
                if exc.code in (429, 503) and attempt == 0:
                    time.sleep(1.5)
                    continue
                raise last_exc from exc
            except Exception as exc:
                raise RuntimeError(f"[gemini/{model_id}] {exc}") from exc
        if body is None and last_exc is not None:
            raise last_exc

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        content = body["candidates"][0]["content"]["parts"][0]["text"]
        usage = body.get("usageMetadata", {})
        in_tok = int(usage.get("promptTokenCount", 0) or 0)
        out_tok = int(usage.get("candidatesTokenCount", 0) or 0)
        return LLMResponse(
            content=content,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency_ms,
            cost_usd=estimate_cost_usd(model_id, in_tok, out_tok),
            model=f"gemini/{model_id}",
        )
