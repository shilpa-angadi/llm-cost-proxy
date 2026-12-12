"""Runtime settings, read from the environment with sensible, cheap-by-default values.

The two numbers that matter most are the cache ``similarity_threshold`` (how alike two prompts must
be to reuse an answer) and the per-key ``default_budget_usd`` (the spend cap that fails closed). Both
are deliberately conservative out of the box: a tight threshold keeps false hits rare, and a small
budget means a misconfigured client cannot run up a bill.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="COSTPROXY_", frozen=True)

    # Semantic cache: cosine similarity at or above this reuses the cached answer. Defaults high (0.98)
    # on purpose: the eval (evals/results.md) shows static embeddings cannot safely separate genuine
    # paraphrases from contrastive near-negatives ("turn on" vs "turn off"), so the safe operating
    # point reuses only near-identical prompts. Lower it only with the false-hit rate in front of you.
    similarity_threshold: float = 0.98
    # Per-key spend cap in USD; a request that would exceed it is refused (fails closed).
    default_budget_usd: float = 1.00
    # Model prices in USD per 1,000 tokens (defaults: a small hosted chat model, Dec 2026).
    price_prompt_per_1k: float = 0.0005
    price_completion_per_1k: float = 0.0015
    # Backend: "stub" is deterministic and keyless; "openai" proxies a real upstream.
    backend: str = "stub"


def get_settings() -> Settings:
    return Settings()
