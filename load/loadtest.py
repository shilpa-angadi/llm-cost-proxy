"""Drive the running proxy concurrently and report throughput, cache-hit rate and dollars saved.

Start the server first, then run this against it:

    uv run uvicorn costproxy.app:app --port 8000          # terminal 1
    uv run python load/loadtest.py --requests 500 --concurrency 20   # terminal 2

Requests are drawn from a small pool of prompts, so most repeat exactly and the cache (at its safe
near-duplicate threshold) serves them for free. The summary comes straight from the proxy's own
/v1/usage view, not from the client's guesses.
"""

from __future__ import annotations

import argparse
import asyncio
import random
import time

import httpx

PROMPTS = [
    "How do I reset my password?",
    "What is your refund policy?",
    "How do I cancel my subscription?",
    "Where is my order right now?",
    "What payment methods do you accept?",
    "How do I enable two-factor authentication?",
]


async def _one(client: httpx.AsyncClient, url: str, key: str) -> bool:
    prompt = random.choice(PROMPTS)
    resp = await client.post(
        url,
        headers={"Authorization": f"Bearer {key}"},
        json={"model": "demo", "messages": [{"role": "user", "content": prompt}]},
    )
    resp.raise_for_status()
    hit: bool = resp.json()["cache"]["hit"]
    return hit


async def _run(base: str, key: str, n: int, concurrency: int) -> None:
    url = f"{base}/v1/chat/completions"
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(timeout=30.0) as client:

        async def guarded() -> bool:
            async with sem:
                return await _one(client, url, key)

        start = time.perf_counter()
        results = await asyncio.gather(*(guarded() for _ in range(n)))
        elapsed = time.perf_counter() - start
        usage = (await client.get(f"{base}/v1/usage", headers={"Authorization": f"Bearer {key}"})).json()

    hits = sum(results)
    print(f"requests        {n}")
    print(f"wall time       {elapsed:.2f}s  ({n / elapsed:.0f} req/s)")
    print(f"client hit rate {hits / n:.1%}")
    print(f"proxy spent     ${usage['spent_usd']:.4f}")
    print(f"proxy saved     ${usage['saved_usd']:.4f}  ({usage['cache_hits']}/{usage['calls']} cached)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Load-test the llm-cost-proxy.")
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--key", default="loadtest-key")
    parser.add_argument("--requests", type=int, default=500)
    parser.add_argument("--concurrency", type=int, default=20)
    args = parser.parse_args()
    asyncio.run(_run(args.base, args.key, args.requests, args.concurrency))


if __name__ == "__main__":
    main()
