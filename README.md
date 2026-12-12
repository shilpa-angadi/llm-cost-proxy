# llm-cost-proxy

An OpenAI-compatible proxy that puts a **semantic cache** and **per-key budgets** in front of a chat
model, and — the part that actually matters — **measures how often the cache is wrong**.

A semantic cache saves money by reusing a past answer when a new prompt is "close enough." The
unglamorous risk is that *close enough* sometimes isn't: "add a user" and "remove a user" embed
almost identically and need opposite answers. Most caches never measure that. This one does: a
labelled set of hard-negative prompt pairs gives a **false-hit rate** at every similarity threshold,
and a CI gate fails the build if the cache gets greedier at the cost of serving wrong answers.

## What it does

- **OpenAI-compatible** — `POST /v1/chat/completions`. Point any OpenAI client at it unchanged; the
  bearer key in the `Authorization` header is the budget identity.
- **Semantic cache** — embeds the prompt with static vectors (model2vec, no torch, no API key) and
  reuses a stored answer when cosine similarity clears the threshold. The response says whether it
  was a hit, the similarity, and the dollars saved.
- **Per-key budgets, fail-closed** — every key has a spend cap. A call that would exceed it returns
  `402 Payment Required` *before* the backend is ever called. Cache hits are free and never charged.
- **Savings view** — `GET /v1/usage` returns spent, saved, calls, and how many were cache hits.
- **Keyless by default** — ships with a deterministic stub backend, so the whole thing runs offline.
  Set `COSTPROXY_BACKEND=openai` (and `OPENAI_API_KEY`) to proxy a real upstream.

## The measured false-hit rate

<!-- results:start -->
Measured on 24 labelled prompt pairs (12 paraphrases, 12 hard negatives). `true-hit` is the share of
paraphrases correctly reused; `false-hit` is the share of different-answer pairs *wrongly* reused.

| threshold | true-hit | false-hit |
| --- | --- | --- |
| 0.80 | 0.417 | 0.167 |
| 0.90 | 0.167 | 0.083 |
| **0.98** (default) | **0.000** | **0.000** |

**The finding:** static embeddings cannot safely separate these classes — the hard negatives have a
*higher* median similarity (0.74) than the paraphrases (0.62), and `"Turn on…"` vs `"Turn off…"` is
the single most similar pair of all (0.963). There is no threshold that is both useful and safe, so
the default (0.98) reuses only near-identical prompts (false-hit 0) and the gate holds it there. Full
write-up, the separation metric, and the cross-encoder fix are in [`evals/results.md`](evals/results.md).
<!-- results:end -->

Reproduce with `costproxy eval` (sweep) or `costproxy eval --check` (gate at the configured
threshold). The pair set is hand-written and small (n=24), so the rates are indicative, not precise —
labelled as such in `evals/results.md`.

## Run it

No API keys, no network.

```bash
uv sync
uv run uvicorn costproxy.app:app --port 8000      # serve the proxy
uv run costproxy eval                             # false-hit sweep across thresholds
uv run costproxy eval --check                     # CI gate at the configured threshold
```

Call it like OpenAI:

```bash
curl -s localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer demo-key" \
  -H "Content-Type: application/json" \
  -d '{"model":"gpt-4o-mini","messages":[{"role":"user","content":"How do I reset my password?"}]}'
```

## Load test

`load/loadtest.py` drives the running server concurrently with a mix of repeated and novel prompts
and prints throughput, the cache-hit rate and dollars saved. See the header of that file to run it.

## License

MIT © 2026 Shilpa Angadi. No third-party attribution is included in this repository.
