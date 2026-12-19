"""Search policies: random baselines, unconstrained Q-learning, penalty Q, and neuro-symbolic Q."""

from __future__ import annotations

import random
from dataclasses import dataclass

from .constraints import (
    ConstraintReport,
    EpisodeExplanation,
    StepTrace,
    allowed_actions,
    assess_all_actions,
    evaluate_constraints,
    unbuffered_z_nodes,
)
from .grammar import (
    ALL_ACTIONS,
    MAX_STEPS,
    ConstructionState,
    apply_action,
    cycle_target,
    initial_state,
    syntactic_actions,
)
from .graph import SynthGraph
from .oracle import ScoreBreakdown, score_graph

StateKey = tuple[object, ...]


@dataclass(frozen=True)
class EpisodeRecord:
    """Result of executing a single graph-generation episode."""

    graph: SynthGraph
    signature: str
    fingerprint: frozenset[str]
    score_breakdown: ScoreBreakdown
    constraint_report: ConstraintReport
    dead_end: bool
    steps_taken: int
    explanation: EpisodeExplanation | None = None


def extract_state_key(state: ConstructionState) -> StateKey:
    """Compact Markov-inspired state abstraction for tabular Q-learning."""
    g = state.graph
    focus = state.focus
    focus_type = g.nodes[focus]
    focus_rem_cap = max(-1, g.remaining_capacity(focus))
    has_g = "G" in g.nodes
    has_cyc = g.has_cycle()
    unbuf_z = unbuffered_z_nodes(g)
    focus_is_unbuf_z = focus in unbuf_z
    dbl_edges = sum(1 for _, _, order in g.edges if order == 2)
    target = cycle_target(state)
    target_info = (
        (g.nodes[target], max(-1, min(g.remaining_capacity(target), 2)))
        if target is not None
        else None
    )
    return (
        MAX_STEPS - state.step,
        g.num_nodes,
        focus_type,
        focus_rem_cap,
        has_g,
        has_cyc,
        focus_is_unbuf_z,
        min(len(unbuf_z), 2),
        min(dbl_edges, 2),
        target_info,
    )


def _finalize_record(
    policy_name: str,
    seed: int,
    state: ConstructionState,
    dead_end: bool,
    traces: list[StepTrace] | None,
) -> EpisodeRecord:
    graph = state.graph
    signature = graph.canonical_signature()
    fingerprint = graph.motif_fingerprint()
    sb = score_graph(graph)
    report = evaluate_constraints(graph)
    explanation = None
    if traces is not None:
        explanation = EpisodeExplanation(
            policy_name=policy_name,
            seed=seed,
            steps=tuple(traces),
            final_graph=graph,
            canonical_signature=signature,
            constraint_report=report,
            score_breakdown=sb,
            dead_end=dead_end,
        )
    return EpisodeRecord(
        graph=graph,
        signature=signature,
        fingerprint=fingerprint,
        score_breakdown=sb,
        constraint_report=report,
        dead_end=dead_end,
        steps_taken=state.step,
        explanation=explanation,
    )


def _action_candidates(state: ConstructionState, use_shield: bool) -> list[str]:
    if use_shield:
        return allowed_actions(state)
    return syntactic_actions(state)


def _ordered_tie_choice(
    q_values: dict[tuple[StateKey, str], float],
    state_key: StateKey,
    candidates: list[str],
    rng: random.Random,
    tol: float = 1e-12,
) -> str:
    """Choose argmax Q action with deterministic random tie-breaking in ALL_ACTIONS order."""
    ordered = [a for a in ALL_ACTIONS if a in candidates]
    best_q = max(q_values.get((state_key, a), 0.0) for a in ordered)
    tied = [a for a in ordered if abs(q_values.get((state_key, a), 0.0) - best_q) <= tol]
    return rng.choice(tied)


class RandomPolicy:
    """Uniform random rollout policy with optional symbolic shielding."""

    def __init__(self, name: str, use_shield: bool) -> None:
        self.name = name
        self.use_shield = use_shield

    def train(self, train_episodes: int, rng: random.Random, seed: int = 0) -> list[EpisodeRecord]:
        """Run ``train_episodes`` random episodes so total oracle budget is matched."""
        return [self.generate_episode(rng, seed=seed, record_trace=False) for _ in range(train_episodes)]

    def generate_episode(
        self,
        rng: random.Random,
        epsilon: float = 1.0,
        seed: int = 0,
        record_trace: bool = False,
    ) -> EpisodeRecord:
        del epsilon  # Random policy ignores epsilon.
        state = initial_state()
        dead_end = False
        traces: list[StepTrace] | None = [] if record_trace else None

        while not state.done and state.step < MAX_STEPS:
            candidates = _action_candidates(state, self.use_shield)
            assessments = tuple(assess_all_actions(state)) if record_trace else ()

            if not candidates:
                dead_end = True
                if traces is not None:
                    traces.append(
                        StepTrace(
                            step=state.step,
                            focus_node=state.focus,
                            focus_type=state.graph.nodes[state.focus],
                            focus_stack=state.focus_stack,
                            graph_summary=state.graph.pretty_str(),
                            chosen_action="STOP",
                            decision_source="dead_end_stop",
                            assessments=assessments,
                        )
                    )
                if "STOP" in syntactic_actions(state):
                    state = apply_action(state, "STOP")
                break

            action = rng.choice(candidates)
            if traces is not None:
                source = "shielded_random" if self.use_shield else "random"
                traces.append(
                    StepTrace(
                        step=state.step,
                        focus_node=state.focus,
                        focus_type=state.graph.nodes[state.focus],
                        focus_stack=state.focus_stack,
                        graph_summary=state.graph.pretty_str(),
                        chosen_action=action,
                        decision_source=source,
                        assessments=assessments,
                    )
                )
            state = apply_action(state, action)

        return _finalize_record(self.name, seed, state, dead_end, traces)


class TabularQPolicy:
    """Episodic Tabular Q(lambda) policy with optional symbolic shielding and/or soft penalty."""

    def __init__(
        self,
        name: str,
        use_shield: bool,
        violation_penalty: float = 0.0,
        alpha: float = 0.25,
        gamma: float = 0.99,
        lam: float = 0.7,
        eps_start: float = 1.0,
        eps_end: float = 0.10,
        eval_epsilon: float = 0.10,
    ) -> None:
        self.name = name
        self.use_shield = use_shield
        self.violation_penalty = violation_penalty
        self.alpha = alpha
        self.gamma = gamma
        self.lam = lam
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eval_epsilon = eval_epsilon
        self.q_table: dict[tuple[StateKey, str], float] = {}

    def _terminal_reward(self, record: EpisodeRecord) -> float:
        raw = record.score_breakdown.total
        num_violations = len(record.constraint_report.violations)
        if self.violation_penalty > 0.0:
            return raw - self.violation_penalty * num_violations
        if self.use_shield and record.dead_end:
            return raw - 5.0 * max(1, num_violations)
        return raw

    def _epsilon_for_episode(self, idx: int, total: int) -> float:
        if total <= 1:
            return self.eps_end
        frac = idx / (total - 1)
        return self.eps_start + (self.eps_end - self.eps_start) * frac

    def train(self, train_episodes: int, rng: random.Random, seed: int = 0) -> list[EpisodeRecord]:
        """Train tabular Q-values over ``train_episodes`` and return all episode records."""
        records: list[EpisodeRecord] = []
        for ep_idx in range(train_episodes):
            epsilon = self._epsilon_for_episode(ep_idx, train_episodes)
            state = initial_state()
            dead_end = False
            transitions: list[tuple[StateKey, str, list[str]]] = []

            while not state.done and state.step < MAX_STEPS:
                s_key = extract_state_key(state)
                candidates = _action_candidates(state, self.use_shield)
                if not candidates:
                    dead_end = True
                    if "STOP" in syntactic_actions(state):
                        state = apply_action(state, "STOP")
                    break

                if rng.random() < epsilon:
                    action = rng.choice(candidates)
                else:
                    action = _ordered_tie_choice(self.q_table, s_key, candidates, rng)

                transitions.append((s_key, action, candidates))
                state = apply_action(state, action)

            record = _finalize_record(self.name, seed, state, dead_end, traces=None)
            records.append(record)
            terminal_reward = self._terminal_reward(record)

            # Backward episodic Q(lambda) update propagates terminal reward cleanly.
            g_ret = terminal_reward
            for i in range(len(transitions) - 1, -1, -1):
                s_key, action, cands = transitions[i]
                old_q = self.q_table.get((s_key, action), 0.0)
                self.q_table[(s_key, action)] = old_q + self.alpha * (g_ret - old_q)
                if i > 0:
                    max_q = max(self.q_table.get((s_key, a), 0.0) for a in cands)
                    g_ret = self.gamma * ((1.0 - self.lam) * max_q + self.lam * g_ret)

        return records

    def generate_episode(
        self,
        rng: random.Random,
        epsilon: float | None = None,
        seed: int = 0,
        record_trace: bool = False,
    ) -> EpisodeRecord:
        """Roll out one evaluation episode without updating Q-values."""
        eps = self.eval_epsilon if epsilon is None else epsilon
        state = initial_state()
        dead_end = False
        traces: list[StepTrace] | None = [] if record_trace else None

        while not state.done and state.step < MAX_STEPS:
            s_key = extract_state_key(state)
            candidates = _action_candidates(state, self.use_shield)
            assessments = tuple(assess_all_actions(state)) if record_trace else ()

            if not candidates:
                dead_end = True
                if traces is not None:
                    traces.append(
                        StepTrace(
                            step=state.step,
                            focus_node=state.focus,
                            focus_type=state.graph.nodes[state.focus],
                            focus_stack=state.focus_stack,
                            graph_summary=state.graph.pretty_str(),
                            chosen_action="STOP",
                            decision_source="dead_end_stop",
                            assessments=assessments,
                        )
                    )
                if "STOP" in syntactic_actions(state):
                    state = apply_action(state, "STOP")
                break

            if rng.random() < eps:
                action = rng.choice(candidates)
                source = f"explore(eps={eps:.2f})"
            else:
                action = _ordered_tie_choice(self.q_table, s_key, candidates, rng)
                q_val = self.q_table.get((s_key, action), 0.0)
                source = f"greedy_q(Q={q_val:.3f})"

            if traces is not None:
                traces.append(
                    StepTrace(
                        step=state.step,
                        focus_node=state.focus,
                        focus_type=state.graph.nodes[state.focus],
                        focus_stack=state.focus_stack,
                        graph_summary=state.graph.pretty_str(),
                        chosen_action=action,
                        decision_source=source,
                        assessments=assessments,
                    )
                )
            state = apply_action(state, action)

        return _finalize_record(self.name, seed, state, dead_end, traces)
