import pytest

from costproxy.budget import BudgetExceededError
from costproxy.config import Settings
from costproxy.models import ChatMessage, ChatRequest
from costproxy.proxy import CostProxy


def _req(text: str) -> ChatRequest:
    return ChatRequest(model="demo", messages=[ChatMessage(role="user", content=text)])


def test_miss_then_exact_repeat_is_a_free_hit() -> None:
    proxy = CostProxy(Settings(backend="stub", similarity_threshold=0.98, default_budget_usd=10.0))
    first = proxy.complete("k", _req("How do I reset my password?"))
    assert first.cache.hit is False
    assert first.cache.cost_usd > 0

    second = proxy.complete("k", _req("How do I reset my password?"))
    assert second.cache.hit is True
    assert second.cache.cost_usd == 0.0
    assert second.cache.saved_usd > 0
    assert second.choices[0].message.content == first.choices[0].message.content


def test_budget_refuses_before_the_backend_runs() -> None:
    proxy = CostProxy(Settings(backend="stub", default_budget_usd=0.0))
    with pytest.raises(BudgetExceededError):
        proxy.complete("k", _req("anything at all"))
    assert proxy.ledger.usage("k")["spent_usd"] == 0.0
    assert len(proxy.cache) == 0  # fail-closed: nothing cached, nothing spent
