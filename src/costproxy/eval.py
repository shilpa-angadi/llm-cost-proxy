"""Measure the semantic cache: how much it reuses correctly, and how often it is wrong.

Two numbers at a given similarity threshold:

* **true-hit rate** — of the genuine-paraphrase pairs, how many the cache reused (coverage: the
  savings the cache actually captures);
* **false-hit rate** — of the different-answer pairs, how many the cache *wrongly* reused (the harm:
  a stale or wrong answer served as if fresh).

They trade off against the threshold, so the sweep below shows both across a range and the CI gate
pins the operating point: at the configured threshold the false-hit rate must stay under its ceiling
and the true-hit rate over its floor. A change that makes the cache greedier (more savings) at the
cost of more wrong answers fails the build.
"""

from __future__ import annotations

from dataclasses import dataclass

from costproxy.cache import SemanticCache
from costproxy.evalset import PROMPT_PAIRS, PromptPair


@dataclass(frozen=True, slots=True)
class FalseHitReport:
    threshold: float
    n_same: int
    n_diff: int
    true_hit_rate: float
    false_hit_rate: float

    def as_row(self) -> str:
        return (
            f"threshold {self.threshold:.2f}  true-hit {self.true_hit_rate:.3f}  "
            f"false-hit {self.false_hit_rate:.3f}  (same={self.n_same}, diff={self.n_diff})"
        )


def _hits(pair: PromptPair, threshold: float) -> bool:
    cache = SemanticCache(threshold=threshold)
    cache.add(pair.seed, "cached-answer", completion_tokens=1)
    return cache.lookup(pair.query) is not None


def measure(threshold: float, pairs: tuple[PromptPair, ...] = PROMPT_PAIRS) -> FalseHitReport:
    same = [p for p in pairs if p.same_answer]
    diff = [p for p in pairs if not p.same_answer]
    true_hits = sum(_hits(p, threshold) for p in same)
    false_hits = sum(_hits(p, threshold) for p in diff)
    return FalseHitReport(
        threshold=threshold,
        n_same=len(same),
        n_diff=len(diff),
        true_hit_rate=round(true_hits / len(same), 4) if same else 0.0,
        false_hit_rate=round(false_hits / len(diff), 4) if diff else 0.0,
    )


def sweep(thresholds: list[float]) -> list[FalseHitReport]:
    return [measure(t) for t in thresholds]


@dataclass(frozen=True, slots=True)
class GateThresholds:
    max_false_hit_rate: float
    min_true_hit_rate: float


def check_gate(report: FalseHitReport, gate: GateThresholds) -> list[str]:
    failures: list[str] = []
    if report.false_hit_rate > gate.max_false_hit_rate:
        failures.append(f"false-hit rate {report.false_hit_rate:.3f} > ceiling {gate.max_false_hit_rate:.3f}")
    if report.true_hit_rate < gate.min_true_hit_rate:
        failures.append(f"true-hit rate {report.true_hit_rate:.3f} < floor {gate.min_true_hit_rate:.3f}")
    return failures
