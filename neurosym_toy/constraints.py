"""Explicit symbolic constraints, action shielding, and explanation traces."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from .grammar import MAX_NODES, MAX_STEPS, ConstructionState, apply_action, syntactic_actions
from .graph import NODE_CAPACITIES, SynthGraph
from .oracle import ScoreBreakdown

ALL_RULES: tuple[str, ...] = (
    "C1_CAPACITY",
    "C2_NO_VOLATILE_PAIR",
    "C3_GLYPH_ANCHOR",
    "C4_MODULATOR_BALANCE",
    "C5_MAX_DOUBLE_EDGES",
    "C6_RING_CLOSURE",
)


@dataclass(frozen=True)
class ConstraintViolation:
    """Single symbolic constraint violation with human-readable explanation."""

    rule_id: str
    message: str
    nodes: tuple[int, ...] = ()


@dataclass(frozen=True)
class ConstraintReport:
    """Outcome of checking all six symbolic constraints on a graph."""

    valid: bool
    violations: tuple[ConstraintViolation, ...]
    passed_rules: tuple[str, ...]

    @property
    def violated_rule_ids(self) -> tuple[str, ...]:
        seen: list[str] = []
        for v in self.violations:
            if v.rule_id not in seen:
                seen.append(v.rule_id)
        return tuple(seen)


@dataclass(frozen=True)
class ActionAssessment:
    """Whether a syntactic action is allowed by the symbolic shield, and why."""

    action: str
    allowed: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class StepTrace:
    """Recorded decision step for human-inspectable explanation traces."""

    step: int
    focus_node: int
    focus_type: str
    focus_stack: tuple[int, ...]
    graph_summary: str
    chosen_action: str
    decision_source: str
    assessments: tuple[ActionAssessment, ...]


@dataclass(frozen=True)
class EpisodeExplanation:
    """Full explanation trace for a single constructed graph episode."""

    policy_name: str
    seed: int
    steps: tuple[StepTrace, ...]
    final_graph: SynthGraph
    canonical_signature: str
    constraint_report: ConstraintReport
    score_breakdown: ScoreBreakdown
    dead_end: bool


def unbuffered_z_nodes(graph: SynthGraph) -> list[int]:
    """Return indices of Z nodes that have no adjacent M node."""
    adj = graph.adjacency()
    result: list[int] = []
    for idx, ntype in enumerate(graph.nodes):
        if ntype != "Z":
            continue
        if not any(graph.nodes[nbr] == "M" for nbr, _ in adj[idx]):
            result.append(idx)
    return result


def check_monotonic_invariants(graph: SynthGraph) -> list[ConstraintViolation]:
    """Check constraints that, once broken, can never be repaired by adding edges/nodes."""
    violations: list[ConstraintViolation] = []

    # C1_CAPACITY: node load <= NODE_CAPACITIES[type]
    for idx, ntype in enumerate(graph.nodes):
        load = graph.node_load(idx)
        cap = NODE_CAPACITIES[ntype]
        if load > cap:
            violations.append(
                ConstraintViolation(
                    rule_id="C1_CAPACITY",
                    message=f"Node {idx}({ntype}) load {load} exceeds capacity {cap}.",
                    nodes=(idx,),
                )
            )

    # C2_NO_VOLATILE_PAIR: no Z-Z edge and no order-2 edge incident to Z
    for u, v, order in graph.edges:
        tu, tv = graph.nodes[u], graph.nodes[v]
        if tu == "Z" and tv == "Z":
            violations.append(
                ConstraintViolation(
                    rule_id="C2_NO_VOLATILE_PAIR",
                    message=f"Forbidden Z-Z link between nodes {u} and {v}.",
                    nodes=(u, v),
                )
            )
        elif (tu == "Z" or tv == "Z") and order == 2:
            violations.append(
                ConstraintViolation(
                    rule_id="C2_NO_VOLATILE_PAIR",
                    message=f"Forbidden double brace (=) incident to Volatile Z on edge {u}={v}.",
                    nodes=(u, v),
                )
            )

    # C5_MAX_DOUBLE_EDGES: at most 2 order-2 edges in the graph
    double_edges = [(u, v) for u, v, order in graph.edges if order == 2]
    if len(double_edges) > 2:
        involved = tuple(sorted({node for edge in double_edges for node in edge}))
        violations.append(
            ConstraintViolation(
                rule_id="C5_MAX_DOUBLE_EDGES",
                message=f"Graph has {len(double_edges)} double braces (=); maximum allowed is 2.",
                nodes=involved,
            )
        )

    return violations


def evaluate_constraints(graph: SynthGraph) -> ConstraintReport:
    """Evaluate all six symbolic constraints on a completed or partial graph."""
    violations: list[ConstraintViolation] = check_monotonic_invariants(graph)

    # C3_GLYPH_ANCHOR: at least 4 nodes and at least one G node
    has_g = "G" in graph.nodes
    if graph.num_nodes < 4 or not has_g:
        missing_parts: list[str] = []
        if graph.num_nodes < 4:
            missing_parts.append(f"has {graph.num_nodes} nodes (need >= 4)")
        if not has_g:
            missing_parts.append("contains no Glyph (G) node")
        violations.append(
            ConstraintViolation(
                rule_id="C3_GLYPH_ANCHOR",
                message="Glyph anchor requirement failed: " + " and ".join(missing_parts) + ".",
                nodes=(),
            )
        )

    # C4_MODULATOR_BALANCE: every Z node must be adjacent to at least one M node
    unbuf = unbuffered_z_nodes(graph)
    for z_idx in unbuf:
        violations.append(
            ConstraintViolation(
                rule_id="C4_MODULATOR_BALANCE",
                message=f"Volatile node {z_idx}(Z) lacks an adjacent Modulator (M).",
                nodes=(z_idx,),
            )
        )

    # C6_RING_CLOSURE: graph must contain at least one cycle
    if not graph.has_cycle():
        violations.append(
            ConstraintViolation(
                rule_id="C6_RING_CLOSURE",
                message="Graph is acyclic; at least one closed ring is required.",
                nodes=(),
            )
        )

    violated_ids = {v.rule_id for v in violations}
    passed = tuple(r for r in ALL_RULES if r not in violated_ids)
    return ConstraintReport(
        valid=(len(violations) == 0),
        violations=tuple(violations),
        passed_rules=passed,
    )


def _minimum_required_remaining_steps(state: ConstructionState) -> tuple[int, list[str]]:
    """Lower bound on remaining actions needed to satisfy all terminal constraints."""
    g = state.graph
    reasons: list[str] = []

    need_nodes = max(0, 4 - g.num_nodes)
    need_g = 0 if "G" in g.nodes else 1
    need_cycle = 0 if g.has_cycle() else 1
    unbuf_z = unbuffered_z_nodes(g)

    if need_nodes == 0 and need_g == 0 and need_cycle == 0 and not unbuf_z:
        return 0, []

    term_growth = max(need_nodes, need_g) + need_cycle
    term_balance = need_g + len(unbuf_z)
    base_needed = max(term_growth, term_balance)

    # Compute minimum backtracks to reach the highest node on focus_stack with capacity >= 1.
    backtracks_needed: int | None = None
    for dist, idx in enumerate(reversed(state.focus_stack)):
        if g.remaining_capacity(idx) >= 1:
            backtracks_needed = dist
            break

    if backtracks_needed is None:
        reasons.append("C1_CAPACITY: no node on focus stack has remaining capacity >= 1 to satisfy pending terminal rules.")
        return MAX_STEPS + 1, reasons

    total_needed = backtracks_needed + base_needed
    if state.remaining_steps < total_needed:
        if need_g:
            reasons.append(f"C3_GLYPH_ANCHOR: still need a G node within {state.remaining_steps} steps.")
        if need_nodes:
            reasons.append(f"C3_GLYPH_ANCHOR: still need {need_nodes} more node(s) within {state.remaining_steps} steps.")
        if need_cycle:
            reasons.append(f"C6_RING_CLOSURE: still need ring closure within {state.remaining_steps} steps.")
        if unbuf_z:
            reasons.append(
                f"C4_MODULATOR_BALANCE: still need to buffer {len(unbuf_z)} Z node(s) within {state.remaining_steps} steps."
            )
        if backtracks_needed > 0:
            reasons.append(
                f"LOOKAHEAD: need at least {backtracks_needed} backtrack(s) + {base_needed} action(s) "
                f"({total_needed} > {state.remaining_steps} remaining)."
            )
        else:
            reasons.append(
                f"LOOKAHEAD: need at least {total_needed} step(s), only {state.remaining_steps} remaining."
            )
    return total_needed, reasons


@lru_cache(maxsize=65536)
def _has_valid_completion_cached(
    graph: SynthGraph,
    focus_stack: tuple[int, ...],
    step: int,
    done: bool,
) -> bool:
    """Exact dominance-reduced completion check (cached on structural state).

    For feasibility of all 6 constraints (C1-C6):
    - Order-1 edges strictly dominate order-2 on C1, C2, C5 and are equivalent on C3, C4, C6.
    - ADD_L_1 strictly dominates ADD_Z_1 (same capacity or better, no C2/C4 obligation).
    - ADD_M_1 only helps when an unbuffered Z exists; ADD_G_1 only helps when no G exists.
    - CLOSE_CYCLE_1 only helps when no cycle exists yet OR an unbuffered Z exists
      (since an M-to-Z or Z-to-M edge can buffer Z without adding a node).
    """
    state = ConstructionState(graph=graph, focus_stack=focus_stack, step=step, done=done)
    if done or step >= MAX_STEPS:
        return evaluate_constraints(graph).valid

    if check_monotonic_invariants(graph):
        return False

    unbuf_z = unbuffered_z_nodes(graph)
    stack_set = set(focus_stack)
    for z_idx in unbuf_z:
        if z_idx not in stack_set or graph.remaining_capacity(z_idx) <= 0:
            return False

    has_g = "G" in graph.nodes
    if not has_g and graph.num_nodes >= MAX_NODES:
        return False

    needed, _ = _minimum_required_remaining_steps(state)
    if state.remaining_steps < needed:
        return False

    # If the current graph already satisfies all 6 rules, STOP is immediately feasible.
    if evaluate_constraints(graph).valid:
        return True

    syn = syntactic_actions(state)
    candidates: list[str] = []
    if unbuf_z and "ADD_M_1" in syn:
        candidates.append("ADD_M_1")
    if not has_g and "ADD_G_1" in syn:
        candidates.append("ADD_G_1")
    if (not graph.has_cycle() or unbuf_z) and "CLOSE_CYCLE_1" in syn:
        candidates.append("CLOSE_CYCLE_1")
    if "ADD_L_1" in syn:
        candidates.append("ADD_L_1")
    if "BACKTRACK" in syn:
        candidates.append("BACKTRACK")

    for action in candidates:
        next_state = apply_action(state, action)
        if _has_valid_completion_cached(
            next_state.graph,
            next_state.focus_stack,
            next_state.step,
            next_state.done,
        ):
            return True
    return False


def _has_valid_completion(state: ConstructionState) -> bool:
    """Exact sound feasibility check: does any legal sequence from ``state`` satisfy all 6 rules?"""
    return _has_valid_completion_cached(
        state.graph,
        state.focus_stack,
        state.step,
        state.done,
    )


def assess_action(state: ConstructionState, action: str) -> ActionAssessment:
    """Assess whether ``action`` is permitted by the symbolic constraint shield."""
    next_state = apply_action(state, action)
    next_g = next_state.graph
    reasons: list[str] = []

    # 1. Monotonic invariants must never be violated.
    for violation in check_monotonic_invariants(next_g):
        reasons.append(f"{violation.rule_id}: {violation.message}")
    if reasons:
        return ActionAssessment(action=action, allowed=False, reasons=tuple(reasons))

    # 2. If episode ends on this action, all terminal constraints must pass immediately.
    if next_state.done:
        report = evaluate_constraints(next_g)
        if not report.valid:
            reasons = [f"{v.rule_id}: {v.message}" for v in report.violations]
            return ActionAssessment(action=action, allowed=False, reasons=tuple(reasons))
        return ActionAssessment(action=action, allowed=True, reasons=("PASS: satisfies all 6 rules.",))

    # 3. Sound analytical lookahead checks for readable rule-specific explanations.
    unbuf_z = unbuffered_z_nodes(next_g)
    stack_set = set(next_state.focus_stack)
    for z_idx in unbuf_z:
        if z_idx not in stack_set:
            reasons.append(
                f"C4_MODULATOR_BALANCE: unbuffered Volatile node {z_idx}(Z) left focus stack and cannot gain an M neighbor."
            )
        elif next_g.remaining_capacity(z_idx) <= 0:
            reasons.append(
                f"C4_MODULATOR_BALANCE: unbuffered Volatile node {z_idx}(Z) has 0 remaining capacity to attach M."
            )

    if "G" not in next_g.nodes and next_g.num_nodes >= MAX_NODES:
        reasons.append(
            f"C3_GLYPH_ANCHOR: reached MAX_NODES={MAX_NODES} with no Glyph (G) node."
        )

    needed, lookahead_reasons = _minimum_required_remaining_steps(next_state)
    if next_state.remaining_steps < needed:
        reasons.extend(lookahead_reasons)

    if reasons:
        return ActionAssessment(action=action, allowed=False, reasons=tuple(reasons))

    # 4. Exact completion feasibility check across remaining steps to eliminate dead-ends.
    if not _has_valid_completion(next_state):
        return ActionAssessment(
            action=action,
            allowed=False,
            reasons=(
                f"LOOKAHEAD: no valid completion exists within {next_state.remaining_steps} remaining step(s).",
            ),
        )

    return ActionAssessment(action=action, allowed=True, reasons=("OK: invariants and lookahead satisfied.",))


def assess_all_actions(state: ConstructionState) -> list[ActionAssessment]:
    """Assess every syntactically legal action from ``state``."""
    return [assess_action(state, action) for action in syntactic_actions(state)]


@lru_cache(maxsize=65536)
def _allowed_actions_cached(
    graph: SynthGraph,
    focus_stack: tuple[int, ...],
    step: int,
    done: bool,
) -> tuple[str, ...]:
    state = ConstructionState(graph=graph, focus_stack=focus_stack, step=step, done=done)
    return tuple(a.action for a in assess_all_actions(state) if a.allowed)


def allowed_actions(state: ConstructionState) -> list[str]:
    """Return all actions permitted by the symbolic shield."""
    return list(
        _allowed_actions_cached(
            state.graph,
            state.focus_stack,
            state.step,
            state.done,
        )
    )


def format_explanation(explanation: EpisodeExplanation) -> str:
    """Format an EpisodeExplanation into a readable multi-line trace report."""
    lines: list[str] = []
    lines.append(f"=== Explanation Trace | policy={explanation.policy_name} | seed={explanation.seed} ===")
    for trace in explanation.steps:
        lines.append(
            f"[Step {trace.step}] focus={trace.focus_node}({trace.focus_type}) "
            f"stack={list(trace.focus_stack)} | {trace.graph_summary}"
        )
        allowed = [a.action for a in trace.assessments if a.allowed]
        pruned = [a for a in trace.assessments if not a.allowed]
        lines.append(f"  Allowed ({len(allowed)}): {allowed if allowed else 'NONE (dead-end)'}")
        if pruned:
            lines.append(f"  Pruned  ({len(pruned)}):")
            for item in pruned:
                lines.append(f"    - {item.action}: {'; '.join(item.reasons)}")
        lines.append(f"  Chosen  : {trace.chosen_action} ({trace.decision_source})")

    lines.append("--- Final Outcome ---")
    lines.append(f"Graph    : {explanation.final_graph.pretty_str()}")
    lines.append(f"Signature: {explanation.canonical_signature}")
    lines.append(f"Dead-end : {explanation.dead_end}")
    status = "VALID" if explanation.constraint_report.valid else "INVALID"
    lines.append(
        f"Validity : {status} | passed={list(explanation.constraint_report.passed_rules)}"
    )
    if explanation.constraint_report.violations:
        lines.append("Violations:")
        for v in explanation.constraint_report.violations:
            lines.append(f"  - [{v.rule_id}] {v.message}")
    sb = explanation.score_breakdown
    lines.append(
        f"Score    : {sb.total:.4f} "
        f"(nodes={sb.node_score:.2f}, edges={sb.edge_score:.2f}, "
        f"G-M={sb.gm_synergy:.2f}, cycle={sb.cycle_bonus:.2f}, "
        f"G-on-cycle={sb.glyph_on_cycle_bonus:.2f}, L-L={sb.linker_redundancy_penalty:.2f})"
    )
    return "\n".join(lines)
