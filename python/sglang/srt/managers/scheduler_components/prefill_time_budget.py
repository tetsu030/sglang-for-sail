"""Strict incremental Prefill cost in nanoseconds for the EP scheduler."""

import math
from dataclasses import dataclass

PREFILL_BUDGET_FALLBACK = 0
PREFILL_BUDGET_UNLIMITED = (1 << 63) - 1


@dataclass
class PrefillTimeBudget:
    quadratic: float
    linear: float
    remaining_ns: float
    row_cost_ns: float = 0.0

    def __post_init__(self) -> None:
        costs = (self.quadratic, self.linear, self.remaining_ns, self.row_cost_ns)
        if (
            not all(math.isfinite(value) and value >= 0 for value in costs)
            or (self.quadratic == 0 and self.linear == 0)
            or self.remaining_ns == 0
        ):
            raise ValueError("Expected nonnegative Prefill costs and a positive budget")

    @staticmethod
    def quote(cost: float) -> int:
        if cost == 0:
            return PREFILL_BUDGET_UNLIMITED
        if not math.isfinite(cost) or cost >= PREFILL_BUDGET_UNLIMITED:
            return PREFILL_BUDGET_FALLBACK
        return max(1, math.ceil(cost))

    def request_cost(self, prefix: int, tokens: int) -> float:
        if tokens == 0:
            return 0.0
        slope = self.linear + self.quadratic * (2 * prefix + tokens)
        return tokens * slope + self.row_cost_ns

    def limit(self, prefix: int, cap: int, suffix: int, replay: int = 0) -> int:
        cap = min(cap, suffix)
        if cap <= 0:
            return 0
        base = prefix - replay
        if self.request_cost(base, replay + cap) <= self.remaining_ns:
            return cap
        available = self.remaining_ns - self.row_cost_ns
        if available <= 0:
            return 0
        slope = self.linear + 2 * self.quadratic * base
        total = (2 * available) / (
            slope + math.sqrt(slope * slope + 4 * self.quadratic * available)
        )
        tokens = max(0, min(cap, int(total) - replay))
        # Floating-point inversion may land just over an integral boundary.
        if tokens and self.request_cost(base, replay + tokens) > self.remaining_ns:
            return tokens - 1
        return tokens

    def charge(self, prefix: int, tokens: int) -> None:
        self.remaining_ns -= self.request_cost(prefix, tokens)
