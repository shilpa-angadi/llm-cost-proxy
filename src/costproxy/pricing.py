"""Token counting and dollar cost.

Token counts are an estimate, not a real tokenizer: ~4 characters per token, the rule of thumb for
English text, so the proxy stays dependency-free and deterministic in tests. The number is used
only for budgeting and the savings view, where a stable estimate is fine; a deployment that needs
exact billing swaps in the upstream's reported ``usage`` instead. The estimate is labelled as such
everywhere it surfaces.
"""

from __future__ import annotations

from dataclasses import dataclass

from costproxy.config import Settings

_CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    """Estimated token count for ``text`` (~4 chars/token). Never less than 1 for non-empty text."""
    if not text:
        return 0
    return max(1, round(len(text) / _CHARS_PER_TOKEN))


@dataclass(frozen=True, slots=True)
class Cost:
    prompt_tokens: int
    completion_tokens: int
    usd: float

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def price(prompt_tokens: int, completion_tokens: int, settings: Settings) -> Cost:
    """Dollar cost of a call at the configured per-1k-token prices."""
    usd = (
        prompt_tokens / 1000 * settings.price_prompt_per_1k
        + completion_tokens / 1000 * settings.price_completion_per_1k
    )
    return Cost(prompt_tokens, completion_tokens, round(usd, 6))
