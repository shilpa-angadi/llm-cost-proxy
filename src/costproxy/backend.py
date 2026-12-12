"""The model backend the proxy sits in front of.

``StubBackend`` is the default: a deterministic, keyless "model" that derives a reply from the prompt,
so the whole proxy — cache, budgets, savings, eval — runs offline and gives the same answer every
time, which is what the tests need. ``OpenAIBackend`` is the real path: it forwards the request to any
OpenAI-compatible upstream over HTTP. The proxy only depends on the ``Backend`` protocol, so swapping
one for the other changes nothing above it.
"""

from __future__ import annotations

import hashlib
import os
from typing import Protocol

import httpx

from costproxy.models import ChatRequest
from costproxy.pricing import estimate_tokens


class Backend(Protocol):
    def complete(self, request: ChatRequest) -> tuple[str, int]:
        """Return the reply text and its completion-token count for ``request``."""
        ...


class StubBackend:
    """A deterministic offline stand-in for a real model. Same prompt in, same answer out."""

    def complete(self, request: ChatRequest) -> tuple[str, int]:
        prompt = request.prompt_text()
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:8]
        text = f"[stub:{digest}] answer to: {request.messages[-1].content}"
        return text, estimate_tokens(text)


class OpenAIBackend:
    """Forward to a real OpenAI-compatible upstream. Needs OPENAI_API_KEY in the environment."""

    def __init__(self, base_url: str = "https://api.openai.com/v1", timeout: float = 30.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    def complete(self, request: ChatRequest) -> tuple[str, int]:
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set; the openai backend cannot be used")
        payload = request.model_dump(exclude_none=True)
        resp = httpx.post(
            f"{self._base_url}/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {key}"},
            timeout=self._timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"]
        completion_tokens = data.get("usage", {}).get("completion_tokens") or estimate_tokens(text)
        return text, int(completion_tokens)


def make_backend(name: str) -> Backend:
    if name == "stub":
        return StubBackend()
    if name == "openai":
        return OpenAIBackend()
    raise ValueError(f"unknown backend {name!r}; use 'stub' or 'openai'")
