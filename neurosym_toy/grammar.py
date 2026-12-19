"""Finite stack-based generative grammar over fictional SynthGraph objects."""

from __future__ import annotations

from dataclasses import dataclass

from .graph import SynthGraph

MAX_NODES = 6
MAX_STEPS = 8

ALL_ACTIONS: tuple[str, ...] = (
    "ADD_L_1",
    "ADD_L_2",
    "ADD_G_1",
    "ADD_G_2",
    "ADD_M_1",
    "ADD_M_2",
    "ADD_Z_1",
    "ADD_Z_2",
    "CLOSE_CYCLE_1",
    "CLOSE_CYCLE_2",
    "BACKTRACK",
    "STOP",
)

ADD_ACTION_SPECS: dict[str, tuple[str, int]] = {
    "ADD_L_1": ("L", 1),
    "ADD_L_2": ("L", 2),
    "ADD_G_1": ("G", 1),
    "ADD_G_2": ("G", 2),
    "ADD_M_1": ("M", 1),
    "ADD_M_2": ("M", 2),
    "ADD_Z_1": ("Z", 1),
    "ADD_Z_2": ("Z", 2),
}

CYCLE_ACTION_ORDERS: dict[str, int] = {
    "CLOSE_CYCLE_1": 1,
    "CLOSE_CYCLE_2": 2,
}


@dataclass(frozen=True)
class ConstructionState:
    """Immutable state of the sequential graph construction process."""

    graph: SynthGraph
    focus_stack: tuple[int, ...]
    step: int = 0
    done: bool = False
    history: tuple[str, ...] = ()

    @property
    def focus(self) -> int:
        return self.focus_stack[-1]

    @property
    def remaining_steps(self) -> int:
        return max(0, MAX_STEPS - self.step)


def initial_state() -> ConstructionState:
    """Return the initial construction state containing only the Root node."""
    return ConstructionState(
        graph=SynthGraph.root_graph(),
        focus_stack=(0,),
        step=0,
        done=False,
        history=(),
    )


def cycle_target(state: ConstructionState) -> int | None:
    """Return the earliest ancestor in focus_stack[:-2] not adjacent to focus."""
    if len(state.focus_stack) < 3:
        return None
    focus = state.focus_stack[-1]
    for ancestor in state.focus_stack[:-2]:
        if not state.graph.has_edge(focus, ancestor):
            return ancestor
    return None


def syntactic_actions(state: ConstructionState) -> list[str]:
    """Return all grammatically valid actions from ``state`` (ignoring constraints)."""
    if state.done or state.step >= MAX_STEPS:
        return []
    actions: list[str] = []
    if state.graph.num_nodes < MAX_NODES:
        for action in (
            "ADD_L_1",
            "ADD_L_2",
            "ADD_G_1",
            "ADD_G_2",
            "ADD_M_1",
            "ADD_M_2",
            "ADD_Z_1",
            "ADD_Z_2",
        ):
            actions.append(action)
    if cycle_target(state) is not None:
        actions.append("CLOSE_CYCLE_1")
        actions.append("CLOSE_CYCLE_2")
    if len(state.focus_stack) > 1:
        actions.append("BACKTRACK")
    actions.append("STOP")
    return actions


def apply_action(state: ConstructionState, action: str) -> ConstructionState:
    """Apply a syntactically valid action and return the next ConstructionState."""
    legal = syntactic_actions(state)
    if action not in legal:
        raise ValueError(
            f"Action {action!r} is not syntactically legal in state step={state.step}, "
            f"nodes={state.graph.num_nodes}, stack={state.focus_stack}. Legal={legal}"
        )

    next_step = state.step + 1
    next_history = state.history + (action,)
    if action in ADD_ACTION_SPECS:
        node_type, order = ADD_ACTION_SPECS[action]
        next_graph = state.graph.add_node(state.focus, node_type, order)
        new_node_idx = next_graph.num_nodes - 1
        next_stack = state.focus_stack + (new_node_idx,)
        done = next_step >= MAX_STEPS
    elif action in CYCLE_ACTION_ORDERS:
        order = CYCLE_ACTION_ORDERS[action]
        target = cycle_target(state)
        assert target is not None
        next_graph = state.graph.add_edge(state.focus, target, order)
        next_stack = state.focus_stack
        done = next_step >= MAX_STEPS
    elif action == "BACKTRACK":
        next_graph = state.graph
        next_stack = state.focus_stack[:-1]
        done = next_step >= MAX_STEPS
    elif action == "STOP":
        next_graph = state.graph
        next_stack = state.focus_stack
        done = True
    else:  # pragma: no cover - guarded by legal check
        raise ValueError(f"Unhandled action: {action!r}")

    return ConstructionState(
        graph=next_graph,
        focus_stack=next_stack,
        step=next_step,
        done=done,
        history=next_history,
    )
