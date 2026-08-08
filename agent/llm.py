"""Local LLM via the Ollama HTTP API. No cloud, no API key.

Setup once:
    # install Ollama from https://ollama.com then:
    ollama pull llama3.1:8b
    ollama serve            # usually already running as a service
"""
from __future__ import annotations

import requests

from config import LLM_MODEL, OLLAMA_URL


def available() -> bool:
    try:
        requests.get(f"{OLLAMA_URL}/api/tags", timeout=2).raise_for_status()
        return True
    except Exception:
        return False


def generate(system: str, prompt: str, temperature: float = 0.1) -> str:
    """Single-shot generation. Low temperature for grounded, factual answers."""
    resp = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": LLM_MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {"temperature": temperature},
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()
