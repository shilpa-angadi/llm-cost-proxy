# Results — the semantic cache's false-hit rate

The question this repo exists to answer: **how often does the semantic cache serve a wrong answer?**
Measured on 24 hand-written prompt pairs — 12 genuine paraphrases (a cache hit is correct) and 12
hard negatives chosen to look alike but need different answers (a hit is *wrong*). Reproduce with
`costproxy eval`.

`n=24` is small; treat the rates as indicative, not precise.

## The tradeoff curve

| threshold | true-hit (coverage) | false-hit (harm) | separation (J) |
| --- | --- | --- | --- |
| 0.80 | 0.417 | 0.167 | 0.250 |
| 0.84 | 0.333 | 0.167 | 0.166 |
| 0.88 | 0.167 | 0.167 | 0.000 |
| 0.90 | 0.167 | 0.083 | 0.084 |
| 0.92 | 0.083 | 0.083 | 0.000 |
| 0.94 | 0.000 | 0.083 | −0.083 |
| 0.96 | 0.000 | 0.083 | −0.083 |
| **0.98** | **0.000** | **0.000** | **0.000** |

`true-hit` = fraction of paraphrases reused (the savings captured). `false-hit` = fraction of
different-answer pairs *wrongly* reused (wrong answers served). `J` = true-hit − false-hit, a
one-number read on how well the threshold separates the two classes (1.0 is perfect, 0 is a coin
flip).

## The finding: static embeddings cannot safely separate these classes

The separation is poor at every threshold — J peaks at **0.25**. The reason is in the raw
similarities:

```
paraphrase pairs   min 0.20   median 0.62   max 0.93
hard-negative pairs min 0.43   median 0.74   max 0.96
```

The hard negatives have a **higher** median similarity than the genuine paraphrases, and the two
ranges overlap almost completely. The worst case is `"Turn on email notifications"` vs
`"Turn off email notifications"` at **0.963** — the single highest similarity in the whole set, for a
pair that needs opposite answers. Static sentence embeddings are dominated by shared surface tokens
and do not encode polarity ("on"/"off", "add"/"remove", "import"/"export"), so the one word that
flips the meaning barely moves the vector.

The consequence is that there is **no threshold that is both useful and safe**: every setting that
reuses a meaningful share of paraphrases also reuses contrastive near-negatives.

## What this repo ships, and why

The default threshold is **0.98**. At that point the false-hit rate on the adversarial set is **0** —
the cache reuses only near-identical prompts, which is exactly when reuse is safe — and it still
captures the common real-world win of *exact repeats* (the same question asked twice costs nothing
the second time). The CI gate pins this: at 0.98 the false-hit ceiling is 0, so any change that lets a
wrong answer through fails the build.

Lowering the threshold to catch paraphrases is a deliberate decision a deployment can make **with the
false-hit number in front of it**, not a silent default. The real fix for safe paraphrase reuse is a
**cross-encoder confirmation step** — a model that reads the two prompts together and confirms they
mean the same thing before reusing an answer — which needs a torch model and is left out here on
purpose, the same keyless boundary the retrieval work (`rag-eval-lab`) draws. The value delivered is
the measurement that tells you when you need it.
