"""Per-key spend tracking with a hard cap that fails closed.

Every API key gets a budget in dollars. A call that would push a key over its cap is refused *before*
the backend is hit, so a runaway client cannot run up a bill — the money-path default is to stop, not
to serve. Cache hits cost nothing and are never charged, which is the point of the cache.
"""

from __future__ import annotations

from dataclasses import dataclass, field


class BudgetExceededError(Exception):
    """Raised when a charge would take a key past its cap. The call is refused, not served."""

    def __init__(self, key: str, spent: float, cap: float, attempted: float) -> None:
        self.key = key
        self.spent = spent
        self.cap = cap
        self.attempted = attempted
        super().__init__(f"budget exceeded for key: ${spent:.4f} spent + ${attempted:.4f} > ${cap:.4f} cap")


@dataclass
class _Account:
    cap: float
    spent: float = 0.0
    saved: float = 0.0
    calls: int = 0
    cache_hits: int = 0


@dataclass
class BudgetLedger:
    """Tracks spend, savings and counts per key. In-memory; a deployment swaps in a store."""

    default_cap: float
    _accounts: dict[str, _Account] = field(default_factory=dict)

    def _account(self, key: str) -> _Account:
        return self._accounts.setdefault(key, _Account(cap=self.default_cap))

    def check(self, key: str, cost: float) -> None:
        """Raise BudgetExceededError if charging ``cost`` to ``key`` now would exceed its cap."""
        acct = self._account(key)
        if acct.spent + cost > acct.cap:
            raise BudgetExceededError(key, acct.spent, acct.cap, cost)

    def charge(self, key: str, cost: float) -> None:
        """Record a paid (cache-miss) call. Call ``check`` first; this does not re-check."""
        acct = self._account(key)
        acct.spent = round(acct.spent + cost, 6)
        acct.calls += 1

    def record_saving(self, key: str, saved: float) -> None:
        """Record a cache hit and the money it avoided spending."""
        acct = self._account(key)
        acct.saved = round(acct.saved + saved, 6)
        acct.calls += 1
        acct.cache_hits += 1

    def set_cap(self, key: str, cap: float) -> None:
        self._account(key).cap = cap

    def usage(self, key: str) -> dict[str, float]:
        acct = self._account(key)
        return {
            "cap_usd": acct.cap,
            "spent_usd": acct.spent,
            "remaining_usd": round(acct.cap - acct.spent, 6),
            "saved_usd": acct.saved,
            "calls": acct.calls,
            "cache_hits": acct.cache_hits,
        }
