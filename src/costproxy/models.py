"""OpenAI-compatible request and response shapes — just the fields this proxy needs.

Deliberately a subset of the real schema: a client that speaks the chat-completions API can point at
this proxy unchanged, and the proxy ignores the parameters it does not act on rather than rejecting
them. Responses carry the extra ``cache`` block so a caller can see whether an answer was served from
the semantic cache and what it saved.
"""

from __future__ import annotations

import time
import uuid

from pydantic import BaseModel, Field


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    temperature: float = 1.0
    max_tokens: int | None = None

    def prompt_text(self) -> str:
        """The cache key text: every message joined, so the whole conversation shapes the match."""
        return "\n".join(f"{m.role}: {m.content}" for m in self.messages)


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class CacheInfo(BaseModel):
    hit: bool
    similarity: float | None = None
    cost_usd: float
    saved_usd: float


class Choice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str = "stop"


class ChatResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:24]}")
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[Choice]
    usage: Usage
    cache: CacheInfo
