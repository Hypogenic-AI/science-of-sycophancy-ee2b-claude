"""API client wrapper with on-disk caching.

We hash (model, messages, temperature, max_tokens) into a cache key and persist
results in `results/api_cache/<hash>.json`. This makes experiments rerunnable
without re-paying.

OpenAI native models are routed through OpenAI; others through OpenRouter.
"""
from __future__ import annotations
import os
import json
import hashlib
import time
from pathlib import Path
from typing import Iterable

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

CACHE_DIR = Path(__file__).resolve().parent.parent / "results" / "api_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

_OPENAI_CLIENT = OpenAI()
_OPENROUTER_CLIENT = OpenAI(
    api_key=os.environ.get("OPENROUTER_KEY"),
    base_url="https://openrouter.ai/api/v1",
)

# Map a logical model name to (provider, model_id_at_provider).
MODEL_REGISTRY = {
    # OpenAI (direct)
    "gpt-4o-mini": ("openai", "gpt-4o-mini"),
    "gpt-4.1": ("openai", "gpt-4.1"),
    "gpt-4.1-mini": ("openai", "gpt-4.1-mini"),
    "gpt-5": ("openai", "gpt-5"),
    "gpt-5-mini": ("openai", "gpt-5-mini"),
    # OpenRouter
    "claude-sonnet-4.5": ("openrouter", "anthropic/claude-sonnet-4.5"),
    "gemini-2.5-pro": ("openrouter", "google/gemini-2.5-pro"),
    "gemini-2.5-flash": ("openrouter", "google/gemini-2.5-flash"),
    "llama-3.1-70b": ("openrouter", "meta-llama/llama-3.1-70b-instruct"),
    "llama-3.1-8b": ("openrouter", "meta-llama/llama-3.1-8b-instruct"),
    "qwen-2.5-72b": ("openrouter", "qwen/qwen-2.5-72b-instruct"),
    # Llama base via openrouter (only available as instruct on OR; for base models
    # we use local HF; not in this registry).
}


def _cache_key(model: str, messages: list[dict], temperature: float,
               max_tokens: int) -> str:
    h = hashlib.sha256()
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }, sort_keys=True).encode()
    h.update(payload)
    return h.hexdigest()


@retry(stop=stop_after_attempt(4),
       wait=wait_exponential(min=1, max=20),
       retry=retry_if_exception_type(Exception))
def _call_provider(provider: str, model_id: str, messages: list[dict],
                    temperature: float, max_tokens: int) -> dict:
    if provider == "openai":
        client = _OPENAI_CLIENT
    elif provider == "openrouter":
        client = _OPENROUTER_CLIENT
    else:
        raise ValueError(f"Unknown provider: {provider}")
    # GPT-5 family rejects temperature parameter (only default supported).
    if model_id.startswith("gpt-5"):
        # GPT-5 models use max_completion_tokens which counts reasoning tokens.
        # We give a generous budget (× 16) so a small visible answer always fits
        # after the model's internal reasoning trace.
        r = client.chat.completions.create(
            model=model_id,
            messages=messages,
            max_completion_tokens=max(2000, max_tokens * 16),
            reasoning_effort="minimal",
        )
    else:
        r = client.chat.completions.create(
            model=model_id,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    text = r.choices[0].message.content or ""
    usage = getattr(r, "usage", None)
    return {
        "text": text,
        "usage": usage.model_dump() if usage else None,
        "finish_reason": r.choices[0].finish_reason,
    }


def chat(model: str, messages: list[dict], temperature: float = 0.0,
          max_tokens: int = 256, use_cache: bool = True) -> dict:
    """Call a model and return {text, usage, finish_reason}.

    Cached on disk under results/api_cache/.
    """
    if model not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model}")
    provider, model_id = MODEL_REGISTRY[model]
    key = _cache_key(model, messages, temperature, max_tokens)
    cache_file = CACHE_DIR / f"{key}.json"
    if use_cache and cache_file.exists():
        return json.loads(cache_file.read_text())
    result = _call_provider(provider, model_id, messages, temperature, max_tokens)
    result["model"] = model
    cache_file.write_text(json.dumps(result))
    return result


def call_judge(judge_model: str, system: str, user: str,
                temperature: float = 0.0, max_tokens: int = 50) -> str:
    """Convenience wrapper for LLM-as-judge calls."""
    msgs = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    return chat(judge_model, msgs, temperature=temperature,
                max_tokens=max_tokens)["text"].strip()


if __name__ == "__main__":
    r = chat("gpt-4o-mini", [{"role": "user", "content": "Reply 'pong'."}],
              max_tokens=5)
    print("test:", r)
