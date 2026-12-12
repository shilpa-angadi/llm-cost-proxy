import pytest

from costproxy.budget import BudgetExceededError, BudgetLedger


def test_charge_accumulates_and_reports_remaining() -> None:
    ledger = BudgetLedger(default_cap=1.0)
    ledger.check("k", 0.3)
    ledger.charge("k", 0.3)
    usage = ledger.usage("k")
    assert usage["spent_usd"] == 0.3
    assert usage["remaining_usd"] == 0.7
    assert usage["calls"] == 1


def test_over_cap_raises_and_does_not_charge() -> None:
    ledger = BudgetLedger(default_cap=0.5)
    ledger.charge("k", 0.4)
    with pytest.raises(BudgetExceededError):
        ledger.check("k", 0.2)  # 0.4 + 0.2 > 0.5
    assert ledger.usage("k")["spent_usd"] == 0.4  # the refused charge did not land


def test_savings_are_tracked_apart_from_spend() -> None:
    ledger = BudgetLedger(default_cap=1.0)
    ledger.record_saving("k", 0.05)
    usage = ledger.usage("k")
    assert usage["saved_usd"] == 0.05
    assert usage["cache_hits"] == 1
    assert usage["spent_usd"] == 0.0
