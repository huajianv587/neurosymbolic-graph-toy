"""Deterministic tests for Q-learning convergence, budgets, and policy comparisons."""

from __future__ import annotations

import unittest

from neurosym_toy.experiment import POLICY_ORDER, run_benchmark


class TestPoliciesAndLearning(unittest.TestCase):
    def test_matched_budget_and_behavioral_separation(self) -> None:
        results = run_benchmark(
            seeds=(11, 22, 33),
            train_episodes=1500,
            eval_episodes=150,
            eval_epsilon=0.10,
            violation_penalty=5.0,
        )
        expected_budget = 1500 + 150
        for name in POLICY_ORDER:
            bd = results["policies"][name]["aggregate"]["budget"]
            self.assertEqual(bd["total_oracle_calls"]["mean"], float(expected_budget))
            self.assertEqual(bd["total_oracle_calls"]["std"], 0.0)

        rand_ev = results["policies"]["random"]["aggregate"]["eval"]
        crand_ev = results["policies"]["constrained_random"]["aggregate"]["eval"]
        unq_ev = results["policies"]["unconstrained_q"]["aggregate"]["eval"]
        penq_ev = results["policies"]["penalty_q"]["aggregate"]["eval"]
        nsq_ev = results["policies"]["neurosymbolic_q"]["aggregate"]["eval"]

        # Symbolic shield guarantees high validity with near-zero violations.
        self.assertEqual(crand_ev["validity_rate"]["mean"], 1.0)
        self.assertEqual(nsq_ev["validity_rate"]["mean"], 1.0)
        self.assertEqual(nsq_ev["mean_violations_per_graph"]["mean"], 0.0)

        # Unconstrained Q reward-hacks the raw score at the cost of validity.
        self.assertGreater(
            unq_ev["mean_raw_score"]["mean"],
            rand_ev["mean_raw_score"]["mean"],
        )
        self.assertLess(unq_ev["validity_rate"]["mean"], 0.30)

        # Penalty Q reduces violations relative to unconstrained Q.
        self.assertLess(
            penq_ev["mean_violations_per_graph"]["mean"],
            unq_ev["mean_violations_per_graph"]["mean"],
        )
        self.assertGreater(
            penq_ev["validity_rate"]["mean"],
            unq_ev["validity_rate"]["mean"],
        )

        # Neuro-symbolic Q learns to beat constrained_random on mean valid score.
        self.assertGreater(
            nsq_ev["mean_valid_score"]["mean"],
            crand_ev["mean_valid_score"]["mean"],
        )
        self.assertGreater(
            nsq_ev["mean_valid_score"]["mean"],
            rand_ev["mean_valid_score"]["mean"],
        )


if __name__ == "__main__":
    unittest.main()
