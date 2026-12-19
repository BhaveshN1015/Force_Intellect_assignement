"""Configuration, paths, and provider settings for the AI Support Ticket Assistant."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env", override=True)

DEFAULT_INDEX_PATH = ROOT_DIR / ".cache" / "kb_index.json"
MODULES_DIR = ROOT_DIR / "data" / "modules"
VALID_MODULES = ("finance", "inventory", "sales", "procurement", "hr_payroll", "other")

MODULE_NOTE_IDS = {
    "finance": "MOD-FINANCE",
    "inventory": "MOD-INVENTORY",
    "sales": "MOD-SALES",
    "procurement": "MOD-PROCUREMENT",
    "hr_payroll": "MOD-HR_PAYROLL",
}

PROVIDER_DEFAULTS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-20b",
        "env_key": "GROQ_API_KEY",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "model": "gemini-3.5-flash-lite",
        "env_key": "GEMINI_API_KEY",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "env_key": "OPENAI_API_KEY",
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "model": "llama3.2",
        "env_key": "OLLAMA_API_KEY",
    },
}

# Approximate USD per 1M tokens (input, output) for cost telemetry.
# Free-tier / local models report 0.0 when no paid pricing applies, or estimated API cost.
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "llama-3.3-70b-versatile": (0.0, 0.0),
    "llama-3.1-8b-instant": (0.0, 0.0),
    "gemini-2.5-flash": (0.0, 0.0),
    "gemini-2.0-flash": (0.0, 0.0),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}


@dataclass(frozen=True)
class LLMSettings:
    """Resolved settings for an LLM provider."""

    provider: str
    model: str
    base_url: str
    api_key: str


def get_llm_settings(provider_override: str | None = None, model_override: str | None = None) -> LLMSettings:
    """Resolve provider, model, base_url, and API key from environment variables."""
    provider = (provider_override or os.getenv("LLM_PROVIDER") or "groq").strip().lower()
    defaults = PROVIDER_DEFAULTS.get(provider, PROVIDER_DEFAULTS["openai"])

    model = (model_override or os.getenv("LLM_MODEL") or defaults["model"]).strip()
    base_url = (os.getenv("LLM_BASE_URL") if not provider_override else None) or defaults["base_url"]

    api_key = os.getenv(defaults["env_key"], "").strip()
    if not api_key and provider == "ollama":
        api_key = "ollama"  # OpenAI client requires a non-empty string for local Ollama

    return LLMSettings(
        provider=provider,
        model=model,
        base_url=base_url,
        api_key=api_key,
    )


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate cost in USD based on token counts."""
    in_price, out_price = MODEL_PRICING_PER_1M.get(model, (0.0, 0.0))
    cost = (input_tokens * in_price + output_tokens * out_price) / 1_000_000
    return round(cost, 6)
