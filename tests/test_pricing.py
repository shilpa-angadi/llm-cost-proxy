from costproxy.config import Settings
from costproxy.pricing import estimate_tokens, price


def test_estimate_tokens_is_about_four_chars_each() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("a") == 1
    assert estimate_tokens("x" * 40) == 10


def test_price_uses_configured_rates() -> None:
    settings = Settings(price_prompt_per_1k=0.001, price_completion_per_1k=0.002)
    cost = price(1000, 500, settings)
    assert cost.usd == 0.002
    assert cost.total_tokens == 1500
