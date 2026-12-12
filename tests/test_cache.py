from costproxy.cache import SemanticCache


def test_exact_repeat_is_a_hit() -> None:
    cache = SemanticCache(threshold=0.98)
    assert cache.lookup("How do I reset my password?") is None
    cache.add("How do I reset my password?", "answer-A", completion_tokens=5)
    hit = cache.lookup("How do I reset my password?")
    assert hit is not None
    assert hit.answer == "answer-A"
    assert hit.similarity >= 0.98


def test_contrastive_near_negative_does_not_hit_at_the_safe_threshold() -> None:
    # "turn on" and "turn off" embed almost identically; at the safe threshold the opposite request
    # must NOT reuse the stored answer.
    cache = SemanticCache(threshold=0.98)
    cache.add("Turn on email notifications", "notifications are ON", completion_tokens=3)
    assert cache.lookup("Turn off email notifications") is None


def test_lowering_the_threshold_lets_the_wrong_answer_through() -> None:
    # Documents the exact hazard the eval quantifies: drop the threshold and the contrastive
    # near-negative starts hitting, serving a wrong answer as if it were fresh.
    cache = SemanticCache(threshold=0.80)
    cache.add("Turn on email notifications", "notifications are ON", completion_tokens=3)
    assert cache.lookup("Turn off email notifications") is not None
