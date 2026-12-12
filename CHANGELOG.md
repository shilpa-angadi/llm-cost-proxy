# Changelog

2026-12-12 | initial build | semantic-cache proxy with a measured false-hit rate. HONEST finding: static embeddings cannot separate paraphrases from contrastive near-negatives ("turn on" vs "turn off" = 0.963, the most similar pair), so the default threshold is 0.98 (false-hit 0), reusing only near-identical prompts. 17 tests, false-hit gate. CI: lint / test / eval / attribution / secrets.
