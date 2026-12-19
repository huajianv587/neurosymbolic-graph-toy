"""Deterministic tests for SynthGraph and the finite generative grammar."""

from __future__ import annotations

import unittest

from neurosym_toy.grammar import (
    ALL_ACTIONS,
    MAX_NODES,
    MAX_STEPS,
    apply_action,
    cycle_target,
    initial_state,
    syntactic_actions,
)
from neurosym_toy.graph import NODE_CAPACITIES, SynthGraph


class TestSynthGraph(unittest.TestCase):
    def test_fictional_node_symbols_avoid_common_elements(self) -> None:
        self.assertEqual(set(NODE_CAPACITIES.keys()), {"R", "L", "G", "M", "Z"})

    def test_edge_normalization_and_validation(self) -> None:
        g = SynthGraph(nodes=("R", "G", "M"), edges=((2, 1, 2), (1, 0, 1)))
        self.assertEqual(g.edges, ((0, 1, 1), (1, 2, 2)))
        self.assertEqual(g.node_load(1), 3)
        self.assertEqual(g.remaining_capacity(1), 0)
        self.assertTrue(g.has_edge(2, 1))
        self.assertFalse(g.has_edge(0, 2))

        with self.assertRaises(ValueError):
            SynthGraph(nodes=("R", "G"), edges=((0, 0, 1),))
        with self.assertRaises(ValueError):
            SynthGraph(nodes=("R", "G"), edges=((0, 1, 1), (1, 0, 2)))
        with self.assertRaises(ValueError):
            SynthGraph(nodes=("R", "G"), edges=((0, 1, 3),))
        with self.assertRaises(ValueError):
            SynthGraph(nodes=("X",), edges=())

    def test_cycle_detection_and_cycle_nodes(self) -> None:
        tree = SynthGraph(nodes=("R", "G", "M", "L"), edges=((0, 1, 1), (1, 2, 1), (2, 3, 1)))
        self.assertFalse(tree.has_cycle())
        self.assertEqual(tree.cycle_nodes(), frozenset())

        # Triangle (0-1-2) with tail 2-3-4 (tail edges are bridges, not on cycle).
        tailed_ring = SynthGraph(
            nodes=("R", "G", "M", "Z", "L"),
            edges=((0, 1, 1), (1, 2, 1), (0, 2, 1), (2, 3, 1), (3, 4, 1)),
        )
        self.assertTrue(tailed_ring.has_cycle())
        self.assertEqual(tailed_ring.cycle_nodes(), frozenset({0, 1, 2}))

    def test_isomorphism_canonical_signature(self) -> None:
        # Same graph with permuted node indices (swap 1 <-> 3).
        g1 = SynthGraph(
            nodes=("R", "G", "M", "L", "Z"),
            edges=((0, 1, 2), (1, 2, 1), (0, 2, 1), (2, 3, 1), (2, 4, 1)),
        )
        g2 = SynthGraph(
            nodes=("R", "L", "M", "G", "Z"),
            edges=((0, 3, 2), (3, 2, 1), (0, 2, 1), (2, 1, 1), (2, 4, 1)),
        )
        self.assertEqual(g1.canonical_signature(), g2.canonical_signature())
        self.assertEqual(g1.motif_fingerprint(), g2.motif_fingerprint())

        # Same node multiset and double edge count, different double-edge placement.
        g3 = SynthGraph(
            nodes=("R", "G", "M", "L"),
            edges=((0, 1, 2), (1, 2, 1), (2, 3, 1), (0, 3, 1)),
        )
        g4 = SynthGraph(
            nodes=("R", "G", "M", "L"),
            edges=((0, 1, 1), (1, 2, 2), (2, 3, 1), (0, 3, 1)),
        )
        self.assertNotEqual(g3.canonical_signature(), g4.canonical_signature())


class TestGrammar(unittest.TestCase):
    def test_initial_state_and_basic_transitions(self) -> None:
        s0 = initial_state()
        self.assertEqual(s0.graph.nodes, ("R",))
        self.assertEqual(s0.focus_stack, (0,))
        self.assertEqual(s0.step, 0)
        self.assertIsNone(cycle_target(s0))
        self.assertNotIn("BACKTRACK", syntactic_actions(s0))
        self.assertNotIn("CLOSE_CYCLE_1", syntactic_actions(s0))
        self.assertIn("STOP", syntactic_actions(s0))

        s1 = apply_action(s0, "ADD_G_2")
        s2 = apply_action(s1, "ADD_M_1")
        self.assertEqual(cycle_target(s2), 0)
        self.assertIn("CLOSE_CYCLE_1", syntactic_actions(s2))
        self.assertIn("CLOSE_CYCLE_2", syntactic_actions(s2))

        s3 = apply_action(s2, "CLOSE_CYCLE_1")
        self.assertTrue(s3.graph.has_cycle())
        self.assertIsNone(cycle_target(s3))
        self.assertNotIn("CLOSE_CYCLE_1", syntactic_actions(s3))

        s4 = apply_action(s3, "BACKTRACK")
        self.assertEqual(s4.focus_stack, (0, 1))
        s5 = apply_action(s4, "STOP")
        self.assertTrue(s5.done)
        self.assertEqual(syntactic_actions(s5), [])

    def test_max_nodes_and_max_steps_enforced(self) -> None:
        state = initial_state()
        for _ in range(MAX_NODES - 1):
            state = apply_action(state, "ADD_L_1")
        self.assertEqual(state.graph.num_nodes, MAX_NODES)
        for action in ALL_ACTIONS:
            if action.startswith("ADD_"):
                self.assertNotIn(action, syntactic_actions(state))

        # Consume remaining steps via BACKTRACK until MAX_STEPS.
        while state.step < MAX_STEPS:
            state = apply_action(state, "BACKTRACK")
        self.assertTrue(state.done)
        self.assertEqual(state.step, MAX_STEPS)
        self.assertEqual(syntactic_actions(state), [])


if __name__ == "__main__":
    unittest.main()
