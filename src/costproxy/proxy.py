"""The proxy core: cache → budget → backend, in that order, with the money decision before the spend.

One request flows like this: look it up in the semantic cache; on a hit, charge nothing, record the
saving, and return the cached answer. On a miss, price the call and check the key's budget *first* —
if it would exceed the cap, refuse without touching the backend — then call the backend, charge the
key, store the answer, and return it. The ordering is deliberate: the cache runs before billing so a
reused answer is free, and the budget runs before the backend so an over-budget key never spends.
"""

from __future__ import annotations

from costproxy.backend import Backend, make_backend
from costproxy.budget import BudgetLedger
from costproxy.cache import SemanticCache
from costproxy.config import Settings, get_settings
from costproxy.models import CacheInfo, ChatMessage, ChatRequest, ChatResponse, Choice, Usage
from costproxy.pricing import estimate_tokens, price


class CostProxy:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        backend: Backend | None = None,
        cache: SemanticCache | None = None,
        ledger: BudgetLedger | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.backend = backend or make_backend(self.settings.backend)
        self.cache = cache or SemanticCache(threshold=self.settings.similarity_threshold)
        self.ledger = ledger or BudgetLedger(default_cap=self.settings.default_budget_usd)

    def complete(self, key: str, request: ChatRequest) -> ChatResponse:
        """Handle one chat completion. Raises BudgetExceededError before spending if the key is capped."""
        prompt = request.prompt_text()
        prompt_tokens = estimate_tokens(prompt)

        hit = self.cache.lookup(prompt)
        if hit is not None:
            would_have_cost = price(prompt_tokens, hit.completion_tokens, self.settings)
            self.ledger.record_saving(key, would_have_cost.usd)
            return self._response(
                request,
                hit.answer,
                prompt_tokens,
                hit.completion_tokens,
                CacheInfo(hit=True, similarity=hit.similarity, cost_usd=0.0, saved_usd=would_have_cost.usd),
            )

        # Cache miss: decide affordability before the backend is ever called (fail closed).
        answer_tokens_guess = request.max_tokens or 64
        projected = price(prompt_tokens, answer_tokens_guess, self.settings)
        self.ledger.check(key, projected.usd)

        answer, completion_tokens = self.backend.complete(request)
        cost = price(prompt_tokens, completion_tokens, self.settings)
        self.ledger.charge(key, cost.usd)
        self.cache.add(prompt, answer, completion_tokens)
        return self._response(
            request,
            answer,
            prompt_tokens,
            completion_tokens,
            CacheInfo(hit=False, similarity=None, cost_usd=cost.usd, saved_usd=0.0),
        )

    def _response(
        self,
        request: ChatRequest,
        answer: str,
        prompt_tokens: int,
        completion_tokens: int,
        cache: CacheInfo,
    ) -> ChatResponse:
        return ChatResponse(
            model=request.model,
            choices=[Choice(message=ChatMessage(role="assistant", content=answer))],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
            cache=cache,
        )
