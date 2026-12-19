"""Deterministic tests for symbolic constraints, shielding, and explanation traces."""

from __future__ import annotations

import random
import unittest

from neurosym_toy.constraints import (
    ALL_RULES,
    _has_valid_completion,
    allowed_actions,
    assess_action,
    evaluate_constraints,
    format_explanation,
)
from neurosym_toy.grammar import apply_action, initial_state
from neurosym_toy.graph import SynthGraph
from neurosym_toy.policies import RandomPolicy


class TestConstraints(unittest.TestCase):
    def test_all_six_rules_pass_on_valid_graph(self) -> None:
        # 5-node graph: R=G-M-G closed to R (cycle of 4), plus M-Z (buffered by M).
        g = SynthGraph(
            nodes=("R", "G", "M", "G", "Z"),
            edges=((0, 1, 2), (1, 2, 1), (2, 3, 1), (0, 3, 1), (2, 4, 1)),
        )
        report = evaluate_constraints(g)
        self.assertTrue(report.valid, report.violations)
        self.assertEqual(report.passed_rules, ALL_RULES)
        self.assertEqual(report.violations, ())

    def test_c1_capacity_violation(self) -> None:
        # Z has capacity 2; here Z has load 3.
        g = SynthGraph(
            nodes=("R", "G", "M", "Z"),
            edges=((0, 1, 1), (1, 2, 1), (0, 2, 1), (2, 3, 2), (0, 3, 1)),
        )
        report = evaluate_constraints(g)
        self.assertFalse(report.valid)
        self.assertIn("C1_CAPACITY", report.violated_rule_ids)

    def test_c2_no_volatile_pair_violation(self) -> None:
        g_zz = SynthGraph(
            nodes=("R", "G", "M", "Z", "Z"),
            edges=((0, 1, 1), (1, 2, 1), (0, 2, 1), (2, 3, 1), (3, 4, 1)),
        )
        self.assertIn("C2_NO_VOLATILE_PAIR", evaluate_constraints(g_zz).violated_rule_ids)

        g_zdbl = SynthGraph(
            nodes=("R", "G", "M", "Z"),
            edges=((0, 1, 1), (1, 2, 1), (0, 2, 1), (2, 3, 2)),
        )
        self.assertIn("C2_NO_VOLATILE_PAIR", evaluate_constraints(g_zdbl).violated_rule_ids)

    def test_c3_glyph_anchor_violation(self) -> None:
        # 4-node cycle with no G.
        g_no_g = SynthGraph(
            nodes=("R", "L", "M", "L"),
            edges=((0, 1, 1), (1, 2, 1), (2, 3, 1), (0, 3, 1)),
        )
        self.assertIn("C3_GLYPH_ANCHOR", evaluate_constraints(g_no_g).violated_rule_ids)

        # 3-node cycle with G (fewer than 4 nodes).
        g_small = SynthGraph(
            nodes=("R", "G", "M"),
            edges=((0, 1, 1), (1, 2, 1), (0, 2, 1)),
        )
        self.assertIn("C3_GLYPH_ANCHOR", evaluate_constraints(g_small).violated_rule_ids)

    def test_c4_modulator_balance_violation(self) -> None:
        g = SynthGraph(
            nodes=("R", "G", "L", "Z"),
            edges=((0, 1, 1), (1, 2, 1), (0, 2, 1), (2, 3, 1)),
        )
        self.assertIn("C4_MODULATOR_BALANCE", evaluate_constraints(g).violated_rule_ids)

    def test_c5_max_double_edges_violation(self) -> None:
        g = SynthGraph(
            nodes=("R", "G", "M", "L"),
            edges=((0, 1, 2), (1, 2, 1), (2, 3, 2), (0, 3, 2)),
        )
        self.assertIn("C5_MAX_DOUBLE_EDGES", evaluate_constraints(g).violated_rule_ids)

    def test_c6_ring_closure_violation(self) -> None:
        g = SynthGraph(
            nodes=("R", "G", "M", "L"),
            edges=((0, 1, 1), (1, 2, 1), (2, 3, 1)),
        )
        self.assertIn("C6_RING_CLOSURE", evaluate_constraints(g).violated_rule_ids)

    def test_shield_blocks_invalid_and_allows_known_optimal_trajectory(self) -> None:
        s0 = initial_state()
        # Early STOP violates C3 and C6.
        stop_check = assess_action(s0, "STOP")
        self.assertFalse(stop_check.allowed)
        self.assertTrue(any("C3_GLYPH_ANCHOR" in r for r in stop_check.reasons))

        # Double-edge to Z violates C2 immediately.
        z2_check = assess_action(s0, "ADD_Z_2")
        self.assertFalse(z2_check.allowed)
        self.assertTrue(any("C2_NO_VOLATILE_PAIR" in r for r in z2_check.reasons))

        # Known valid high-scoring 6-node trajectory:
        # 0(R) = 1(G) - 2(M) - 3(G) - 0(R), backtrack to 2(M), attach 4(Z),
        # wait: if focus=3(G) closes cycle to 0(R), backtrack to 2(M), attach 4(Z) -> step 6,
        # OR attach 4(Z) to 2(M) (step 6), STOP (step 7).
        trajectory = [
            "ADD_G_2",
            "ADD_M_1",
            "ADD_G_1",
            "CLOSE_CYCLE_2",
            "BACKTRACK",
            "ADD_Z_1",
            "STOP",
        ]
        state = initial_state()
        for action in trajectory:
            allowed = allowed_actions(state)
            self.assertIn(action, allowed, f"Shield unexpectedly blocked {action} at step {state.step}.")
            state = apply_action(state, action)
        self.assertTrue(evaluate_constraints(state.graph).valid)

    def test_constrained_random_500_rollouts_stress(self) -> None:
        policy = RandomPolicy(name="constrained_random", use_shield=True)
        rng = random.Random(12345)
        valid_count = 0
        dead_end_count = 0
        for _ in range(500):
            rec = policy.generate_episode(rng)
            if rec.constraint_report.valid:
                valid_count += 1
            if rec.dead_end:
                dead_end_count += 1
        self.assertEqual(dead_end_count, 0, f"Unexpected dead-ends: {dead_end_count}/500")
        self.assertEqual(valid_count, 500, f"Expected 500/500 valid, got {valid_count}/500")

    def test_dominance_pruned_completion_agrees_with_feasible_and_infeasible_states(self) -> None:
        from neurosym_toy.grammar import ConstructionState, cycle_target

        # MAX_NODES=6 with missing G and cycle -> infeasible regardless of remaining steps.
        g_bt = SynthGraph(
            nodes=("R", "L", "M", "Z", "M", "L"),
            edges=((0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (4, 5, 1)),
        )
        s_no_g = ConstructionState(graph=g_bt, focus_stack=(0, 1, 2, 3, 4, 5), step=5, done=False)
        self.assertFalse(_has_valid_completion(s_no_g))

        # MAX_NODES=6, G present at node 4, buffered Z at node 3 (adjacent to 2:M),
        # has_cycle=False, step=7 (rem=1): CLOSE_CYCLE_1/2 to 0(R) are the only valid completions.
        g_cyc = SynthGraph(
            nodes=("R", "L", "M", "Z", "G", "L"),
            edges=((0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (4, 5, 1)),
        )
        s_one_left = ConstructionState(graph=g_cyc, focus_stack=(0, 1, 2, 3, 4, 5), step=7, done=False)
        self.assertEqual(cycle_target(s_one_left), 0)
        self.assertTrue(_has_valid_completion(s_one_left))
        self.assertEqual(allowed_actions(s_one_left), ["CLOSE_CYCLE_1", "CLOSE_CYCLE_2"])
        after = apply_action(s_one_left, "CLOSE_CYCLE_1")
        self.assertTrue(evaluate_constraints(after.graph).valid)

    def test_explanation_trace_consistency(self) -> None:
        policy = RandomPolicy(name="constrained_random", use_shield=True)
        rng = random.Random(99)
        rec = policy.generate_episode(rng, seed=99, record_trace=True)
        self.assertIsNotNone(rec.explanation)
        exp = rec.explanation
        assert exp is not None
        self.assertEqual(len(exp.steps), rec.steps_taken)
        self.assertEqual(exp.final_graph, rec.graph)
        self.assertEqual(exp.canonical_signature, rec.signature)
        self.assertEqual(exp.score_breakdown, rec.score_breakdown)
        rendered = format_explanation(exp)
        self.assertIn("Explanation Trace", rendered)
        self.assertIn(rec.signature, rendered)
        self.assertIn("VALID", rendered)


if __name__ == "__main__":
    unittest.main()
