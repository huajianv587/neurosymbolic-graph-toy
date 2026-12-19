"""Neuro-symbolic AI research prototype on a fictional graph grammar."""

from .constraints import (
    ALL_RULES,
    ActionAssessment,
    ConstraintReport,
    ConstraintViolation,
    EpisodeExplanation,
    StepTrace,
    allowed_actions,
    assess_action,
    assess_all_actions,
    check_monotonic_invariants,
    evaluate_constraints,
    format_explanation,
)
from .grammar import (
    ALL_ACTIONS,
    MAX_NODES,
    MAX_STEPS,
    ConstructionState,
    apply_action,
    cycle_target,
    initial_state,
    syntactic_actions,
)
from .graph import (
    ADDABLE_NODE_TYPES,
    EDGE_ORDERS,
    NODE_CAPACITIES,
    NODE_NAMES,
    SynthGraph,
)
from .oracle import ScoreBreakdown, score_graph

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "ADDABLE_NODE_TYPES",
    "ALL_ACTIONS",
    "ALL_RULES",
    "ActionAssessment",
    "ConstraintReport",
    "ConstraintViolation",
    "ConstructionState",
    "EDGE_ORDERS",
    "EpisodeExplanation",
    "MAX_NODES",
    "MAX_STEPS",
    "NODE_CAPACITIES",
    "NODE_NAMES",
    "ScoreBreakdown",
    "StepTrace",
    "SynthGraph",
    "allowed_actions",
    "apply_action",
    "assess_action",
    "assess_all_actions",
    "check_monotonic_invariants",
    "cycle_target",
    "evaluate_constraints",
    "format_explanation",
    "initial_state",
    "score_graph",
    "syntactic_actions",
]
