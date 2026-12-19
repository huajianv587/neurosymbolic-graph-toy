"""Synthetic scoring oracle over fictional SynthGraph objects.

DISCLAIMER: This oracle is an arbitrary mathematical reward function over toy
labeled graphs. It has zero chemical, physical, biological, or PFAS-related
meaning.
"""

from __future__ import annotations

from dataclasses import dataclass

from .graph import SynthGraph

NODE_VALUES: dict[str, float] = {
    "R": 0.0,
    "L": 0.3,
    "G": 1.4,
    "M": 0.6,
    "Z": 2.4,
}

EDGE_VALUES: dict[int, float] = {
    1: 0.3,
    2: 1.1,
}

GM_SYNERGY_BONUS = 1.4
CYCLE_BONUS = 1.0
GLYPH_ON_CYCLE_BONUS = 1.2
LINKER_REDUNDANCY_PENALTY = -0.5


@dataclass(frozen=True)
class ScoreBreakdown:
    """Decomposed synthetic oracle score for interpretability."""

    total: float
    node_score: float
    edge_score: float
    gm_synergy: float
    cycle_bonus: float
    glyph_on_cycle_bonus: float
    linker_redundancy_penalty: float
    components: tuple[tuple[str, float], ...]


def score_graph(graph: SynthGraph) -> ScoreBreakdown:
    """Compute the deterministic synthetic score for ``graph``."""
    node_score = sum(NODE_VALUES[t] for t in graph.nodes)
    edge_score = sum(EDGE_VALUES[order] for _, _, order in graph.edges)

    gm_pairs = 0
    ll_pairs = 0
    for u, v, _ in graph.edges:
        pair = {graph.nodes[u], graph.nodes[v]}
        if pair == {"G", "M"}:
            gm_pairs += 1
        elif graph.nodes[u] == "L" and graph.nodes[v] == "L":
            ll_pairs += 1

    gm_synergy = gm_pairs * GM_SYNERGY_BONUS
    linker_redundancy_penalty = ll_pairs * LINKER_REDUNDANCY_PENALTY

    cyc_nodes = graph.cycle_nodes()
    cycle_bonus = CYCLE_BONUS if cyc_nodes else 0.0
    glyph_on_cycle_count = sum(1 for idx in cyc_nodes if graph.nodes[idx] == "G")
    glyph_on_cycle_bonus = glyph_on_cycle_count * GLYPH_ON_CYCLE_BONUS

    total = (
        node_score
        + edge_score
        + gm_synergy
        + cycle_bonus
        + glyph_on_cycle_bonus
        + linker_redundancy_penalty
    )
    components = (
        ("node_score", node_score),
        ("edge_score", edge_score),
        ("gm_synergy", gm_synergy),
        ("cycle_bonus", cycle_bonus),
        ("glyph_on_cycle_bonus", glyph_on_cycle_bonus),
        ("linker_redundancy_penalty", linker_redundancy_penalty),
    )
    return ScoreBreakdown(
        total=total,
        node_score=node_score,
        edge_score=edge_score,
        gm_synergy=gm_synergy,
        cycle_bonus=cycle_bonus,
        glyph_on_cycle_bonus=glyph_on_cycle_bonus,
        linker_redundancy_penalty=linker_redundancy_penalty,
        components=components,
    )
