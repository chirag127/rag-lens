"""Keyless LLM answer synthesis for RAG /answer endpoint.

Provider chain (no API key required):
  1. kilo.ai  — POST https://api.kilo.ai/api/gateway/v1/chat/completions
  2. pollinations.ai — POST https://text.pollinations.ai/openai

Degrades gracefully: if all providers fail or network is offline,
returns retrieved chunks with a clear "LLM unavailable" note.
"""

from __future__ import annotations

import json
import os
import urllib.request
import urllib.error

from .search import Hit

_KILO_URL = "https://api.kilo.ai/api/gateway/v1/chat/completions"
_POLL_URL = "https://text.pollinations.ai/openai"
_TIMEOUT = int(os.environ.get("RAG_LLM_TIMEOUT", "30"))


def _system_prompt() -> str:
    return (
        "You are a helpful assistant. Answer the user's question using ONLY the "
        "provided context passages. Cite each passage as [1], [2], etc. by its "
        "number in the context. If the context does not contain enough information "
        "to answer, say so explicitly — do not invent facts."
    )


def _build_context(hits: list[Hit]) -> str:
    parts = []
    for i, h in enumerate(hits, start=1):
        parts.append(f"[{i}] Source: {h.citation()}\n{h.snippet}")
    return "\n\n".join(parts)


def _call_kilo(messages: list[dict]) -> str:
    body = json.dumps({
        "model": "kilo-auto/free",
        "messages": messages,
    }).encode()
    req = urllib.request.Request(
        _KILO_URL,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
        data = json.loads(resp.read())
        return data["choices"][0]["message"]["content"]


def _call_pollinations(messages: list[dict]) -> str:
    body = json.dumps({
        "model": "openai",
        "messages": messages,
    }).encode()
    req = urllib.request.Request(
        _POLL_URL,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Referer": "https://oriz.in",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as resp:
        data = json.loads(resp.read())
        return data["choices"][0]["message"]["content"]


def synthesize(query: str, hits: list[Hit]) -> tuple[str, bool]:
    """Generate answer grounded in hits.

    Returns (answer_text, llm_used).
    If LLM unavailable, returns a formatted chunk summary with llm_used=False.
    """
    if not hits:
        return "No relevant passages found for this query.", False

    context = _build_context(hits)
    messages = [
        {"role": "system", "content": _system_prompt()},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
    ]

    for provider in (_call_kilo, _call_pollinations):
        try:
            answer = provider(messages)
            return answer, True
        except Exception:
            continue

    # Graceful degradation
    lines = ["**LLM unavailable — retrieved passages below:**\n"]
    for i, h in enumerate(hits, start=1):
        lines.append(f"[{i}] {h.citation()}\n{h.snippet}\n")
    return "\n".join(lines), False
