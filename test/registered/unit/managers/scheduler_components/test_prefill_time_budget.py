"""Test strict Prefill budgeting separately from KV allocation."""

import unittest

from sglang.srt.managers.scheduler_components.prefill_time_budget import (
    PREFILL_BUDGET_FALLBACK,
    PREFILL_BUDGET_UNLIMITED,
    PrefillTimeBudget,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestPrefillTimeBudget(unittest.TestCase):
    def test_integer_inverse_and_charge_include_replay(self):
        model = PrefillTimeBudget(0.03, 40_149.5, 1)
        cost = model.request_cost(100_000, 273)
        budget = PrefillTimeBudget(0.03, 40_149.5, cost, 50.0)
        budget.remaining_ns += 50.0
        self.assertEqual(budget.limit(100_017, 512, 1024, replay=17), 256)
        budget.charge(100_000, 273)
        self.assertAlmostEqual(budget.remaining_ns, 0)
        self.assertEqual(budget.limit(100_273, 256, 512), 0)

    def test_budget_covers_only_233_tokens(self):
        budget = PrefillTimeBudget(0, 2, 466)
        self.assertEqual(budget.limit(0, 512, 1024), 233)
        self.assertEqual(budget.limit(0, 512, 17), 17)

    def test_min_ignores_exhausted_queues_and_respects_fallback(self):
        fixed = PrefillTimeBudget.quote(0)
        quote = PrefillTimeBudget.quote(1024.25)
        self.assertEqual(fixed, PREFILL_BUDGET_UNLIMITED)
        self.assertEqual(min(fixed, fixed, quote), 1025)
        self.assertEqual(min(fixed, quote, PREFILL_BUDGET_FALLBACK), 0)

    def test_configuration_rejects_invalid_costs(self):
        for args in ((0, 0, 10), (0.03, 40, 0), (float("inf"), 1, 10)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                PrefillTimeBudget(*args)


if __name__ == "__main__":
    unittest.main()
