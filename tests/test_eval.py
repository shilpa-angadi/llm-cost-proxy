from costproxy.cli import GATE
from costproxy.config import get_settings
from costproxy.eval import check_gate, measure


def test_gate_passes_at_the_configured_threshold() -> None:
    threshold = get_settings().similarity_threshold
    assert check_gate(measure(threshold), GATE) == []


def test_false_hit_rate_is_zero_at_the_safe_threshold() -> None:
    assert measure(0.98).false_hit_rate == 0.0


def test_lowering_the_threshold_raises_the_false_hit_rate() -> None:
    # The repo's thesis, as a test: a greedier cache (lower threshold) serves more wrong answers.
    safe = measure(0.98)
    greedy = measure(0.80)
    assert greedy.false_hit_rate > safe.false_hit_rate
