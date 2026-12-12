from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from costproxy.app import app, get_proxy
from costproxy.config import Settings
from costproxy.proxy import CostProxy

_HEADERS = {"Authorization": "Bearer test-key"}
_BODY = {"model": "demo", "messages": [{"role": "user", "content": "How do I reset my password?"}]}


@pytest.fixture
def client() -> Iterator[TestClient]:
    proxy = CostProxy(Settings(backend="stub", similarity_threshold=0.98, default_budget_usd=10.0))
    app.dependency_overrides[get_proxy] = lambda: proxy
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_missing_bearer_is_401(client: TestClient) -> None:
    assert client.post("/v1/chat/completions", json=_BODY).status_code == 401


def test_completion_then_cache_hit(client: TestClient) -> None:
    first = client.post("/v1/chat/completions", json=_BODY, headers=_HEADERS)
    assert first.status_code == 200
    assert first.json()["cache"]["hit"] is False

    second = client.post("/v1/chat/completions", json=_BODY, headers=_HEADERS)
    assert second.json()["cache"]["hit"] is True
    assert second.json()["cache"]["cost_usd"] == 0.0


def test_over_budget_is_402(client: TestClient) -> None:
    app.dependency_overrides[get_proxy] = lambda: CostProxy(Settings(backend="stub", default_budget_usd=0.0))
    resp = client.post("/v1/chat/completions", json=_BODY, headers=_HEADERS)
    assert resp.status_code == 402


def test_usage_view_reports_calls_and_spend(client: TestClient) -> None:
    client.post("/v1/chat/completions", json=_BODY, headers=_HEADERS)
    usage = client.get("/v1/usage", headers=_HEADERS).json()
    assert usage["calls"] == 1
    assert usage["spent_usd"] > 0
