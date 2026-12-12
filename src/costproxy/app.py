"""The HTTP surface: an OpenAI-compatible chat endpoint, a usage view, and a health check.

Point any OpenAI client at this app's base URL with its usual API key in the ``Authorization`` header;
that key is the budget identity. An over-budget key gets ``402 Payment Required`` and the backend is
never called. ``GET /v1/usage`` returns what a key has spent, saved and how many of its calls the
cache served.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException

from costproxy.budget import BudgetExceededError
from costproxy.models import ChatRequest, ChatResponse
from costproxy.proxy import CostProxy

app = FastAPI(title="llm-cost-proxy", version="0.1.0")
_proxy = CostProxy()


def get_proxy() -> CostProxy:
    return _proxy


def api_key(authorization: Annotated[str | None, Header()] = None) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token in Authorization header")
    token = authorization.split(" ", 1)[1].strip()
    if not token:
        raise HTTPException(status_code=401, detail="empty bearer token")
    return token


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/v1/chat/completions", response_model=ChatResponse)
def chat_completions(
    request: ChatRequest,
    key: Annotated[str, Depends(api_key)],
    proxy: Annotated[CostProxy, Depends(get_proxy)],
) -> ChatResponse:
    try:
        return proxy.complete(key, request)
    except BudgetExceededError as exc:
        raise HTTPException(status_code=402, detail=str(exc)) from exc


@app.get("/v1/usage")
def usage(
    key: Annotated[str, Depends(api_key)],
    proxy: Annotated[CostProxy, Depends(get_proxy)],
) -> dict[str, float]:
    return proxy.ledger.usage(key)
