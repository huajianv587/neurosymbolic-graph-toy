"""Fictional finite typed graph data structure with exact isomorphism signatures.

NOTE: All node types (R, L, G, M, Z) and edge orders (1, 2) are purely synthetic
graph tokens invented for a toy neuro-symbolic search benchmark. They do NOT
represent chemical elements, atoms, bonds, or real molecules.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from itertools import permutations
from typing import Iterator

# Fictional node types chosen to avoid real chemical element symbols.
NODE_CAPACITIES: dict[str, int] = {
    "R": 4,
    "L": 4,
    "G": 3,
    "M": 3,
    "Z": 2,
}

NODE_NAMES: dict[str, str] = {
    "R": "Root",
    "L": "Linker",
    "G": "Glyph",
    "M": "Modulator",
    "Z": "Volatile",
}

ADDABLE_NODE_TYPES: tuple[str, ...] = ("L", "G", "M", "Z")
EDGE_ORDERS: tuple[int, ...] = (1, 2)

Edge = tuple[int, int, int]  # (u, v, order) with u < v


def _normalize_edges(edges: tuple[Edge, ...] | list[Edge]) -> tuple[Edge, ...]:
    normalized: list[Edge] = []
    for u, v, order in edges:
        if u == v:
            raise ValueError(f"Self-loop is not permitted on node {u}.")
        if order not in EDGE_ORDERS:
            raise ValueError(f"Unsupported edge order: {order}. Expected one of {EDGE_ORDERS}.")
        a, b = (u, v) if u < v else (v, u)
        normalized.append((a, b, order))
    normalized.sort()
    return tuple(normalized)


@dataclass(frozen=True)
class SynthGraph:
    """Immutable undirected labeled multiedge-free graph with integer edge orders."""

    nodes: tuple[str, ...]
    edges: tuple[Edge, ...]

    def __post_init__(self) -> None:
        for idx, ntype in enumerate(self.nodes):
            if ntype not in NODE_CAPACITIES:
                raise ValueError(f"Unknown fictional node type {ntype!r} at index {idx}.")
        object.__setattr__(self, "edges", _normalize_edges(self.edges))
        seen_pairs: set[tuple[int, int]] = set()
        n = len(self.nodes)
        for u, v, _ in self.edges:
            if not (0 <= u < n and 0 <= v < n):
                raise ValueError(f"Edge endpoint out of range for {n} nodes: ({u}, {v}).")
            if (u, v) in seen_pairs:
                raise ValueError(f"Duplicate edge between nodes {u} and {v}.")
            seen_pairs.add((u, v))

    @classmethod
    def root_graph(cls) -> SynthGraph:
        """Return the single-node root graph."""
        return cls(nodes=("R",), edges=())

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    @property
    def num_edges(self) -> int:
        return len(self.edges)

    def adjacency(self) -> list[list[tuple[int, int]]]:
        """Return adjacency lists mapping node index -> list of (neighbor, order)."""
        adj: list[list[tuple[int, int]]] = [[] for _ in range(self.num_nodes)]
        for u, v, order in self.edges:
            adj[u].append((v, order))
            adj[v].append((u, order))
        return adj

    def node_load(self, idx: int) -> int:
        """Sum of incident edge orders at node ``idx``."""
        if not (0 <= idx < self.num_nodes):
            raise IndexError(f"Node index {idx} out of range.")
        load = 0
        for u, v, order in self.edges:
            if u == idx or v == idx:
                load += order
        return load

    def remaining_capacity(self, idx: int) -> int:
        """Remaining abstract load capacity at node ``idx`` (may be negative if violated)."""
        return NODE_CAPACITIES[self.nodes[idx]] - self.node_load(idx)

    def has_edge(self, u: int, v: int) -> bool:
        """Return True if an edge exists between ``u`` and ``v``."""
        a, b = (u, v) if u < v else (v, u)
        for eu, ev, _ in self.edges:
            if eu == a and ev == b:
                return True
        return False

    def add_node(self, attach_idx: int, node_type: str, order: int) -> SynthGraph:
        """Return a new graph with ``node_type`` attached to ``attach_idx``."""
        if not (0 <= attach_idx < self.num_nodes):
            raise IndexError(f"Attachment node {attach_idx} out of range.")
        new_idx = self.num_nodes
        return SynthGraph(
            nodes=self.nodes + (node_type,),
            edges=self.edges + ((attach_idx, new_idx, order),),
        )

    def add_edge(self, u: int, v: int, order: int) -> SynthGraph:
        """Return a new graph with an edge of ``order`` added between ``u`` and ``v``."""
        if u == v:
            raise ValueError("Cannot add self-loop.")
        if self.has_edge(u, v):
            raise ValueError(f"Edge ({u}, {v}) already exists.")
        return SynthGraph(
            nodes=self.nodes,
            edges=self.edges + ((u, v, order),),
        )

    def has_cycle(self) -> bool:
        """Exact DFS cycle detection on the undirected graph."""
        adj = self.adjacency()
        visited = [False] * self.num_nodes
        for start in range(self.num_nodes):
            if visited[start]:
                continue
            stack: list[tuple[int, int]] = [(start, -1)]
            while stack:
                node, parent = stack.pop()
                if visited[node]:
                    return True
                visited[node] = True
                for nbr, _ in adj[node]:
                    if nbr == parent:
                        continue
                    if visited[nbr]:
                        return True
                    stack.append((nbr, node))
        return False

    def cycle_nodes(self) -> frozenset[int]:
        """Exact set of nodes belonging to at least one cycle (endpoints of non-bridge edges)."""
        if not self.edges:
            return frozenset()
        adj = self.adjacency()
        on_cycle: set[int] = set()
        for eu, ev, _ in self.edges:
            # Edge (eu, ev) lies on a cycle iff ev is reachable from eu without using (eu, ev).
            visited = {eu}
            queue: deque[int] = deque([eu])
            reachable = False
            while queue:
                cur = queue.popleft()
                for nbr, _ in adj[cur]:
                    if (cur == eu and nbr == ev) or (cur == ev and nbr == eu):
                        continue
                    if nbr == ev:
                        reachable = True
                        break
                    if nbr not in visited:
                        visited.add(nbr)
                        queue.append(nbr)
                if reachable:
                    break
            if reachable:
                on_cycle.add(eu)
                on_cycle.add(ev)
        return frozenset(on_cycle)

    def canonical_signature(self) -> str:
        """Isomorphism-exact canonical string via color-class refinement and search.

        Designed for small graphs (MAX_NODES <= 6). Two SynthGraph instances produce
        the exact same signature iff they are isomorphic preserving node types and
        edge orders.
        """
        n = self.num_nodes
        if n == 0:
            return ""
        adj = self.adjacency()
        # Initial vertex invariants: (node_type, degree, sorted incident edge orders)
        colors: dict[int, tuple[object, ...]] = {}
        for i in range(n):
            orders = tuple(sorted(order for _, order in adj[i]))
            colors[i] = (self.nodes[i], len(adj[i]), orders)

        # Iterative 1-WL color refinement until stable.
        for _ in range(n):
            refined: dict[int, tuple[object, ...]] = {}
            for i in range(n):
                nbr_sig = tuple(sorted((order, colors[nbr]) for nbr, order in adj[i]))
                refined[i] = (colors[i], nbr_sig)
            unique_sigs = sorted(set(refined.values()), key=repr)
            rank_map = {sig: r for r, sig in enumerate(unique_sigs)}
            new_colors = {i: (rank_map[refined[i]],) for i in range(n)}
            if new_colors == colors:
                break
            colors = new_colors

        # Group nodes by refined color rank (ordered deterministically by initial label tuple).
        color_groups: dict[tuple[object, ...], list[int]] = {}
        for i in range(n):
            key = (self.nodes[i], colors[i])
            color_groups.setdefault(key, []).append(i)
        ordered_groups = [color_groups[k] for k in sorted(color_groups, key=repr)]

        def _iter_orderings(groups: list[list[int]]) -> Iterator[tuple[int, ...]]:
            if not groups:
                yield ()
                return
            first, rest = groups[0], groups[1:]
            for p in permutations(first):
                for tail in _iter_orderings(rest):
                    yield p + tail

        best: tuple[tuple[str, ...], tuple[Edge, ...]] | None = None
        for ordering in _iter_orderings(ordered_groups):
            inv = {old_idx: new_idx for new_idx, old_idx in enumerate(ordering)}
            relabeled_nodes = tuple(self.nodes[old_idx] for old_idx in ordering)
            relabeled_edges = sorted(
                (
                    (inv[u], inv[v], order) if inv[u] < inv[v] else (inv[v], inv[u], order)
                )
                for u, v, order in self.edges
            )
            candidate = (relabeled_nodes, tuple(relabeled_edges))
            if best is None or candidate < best:
                best = candidate

        assert best is not None
        node_str = "".join(best[0])
        edge_str = ",".join(
            f"{u}{'-' if order == 1 else '='}{v}" for u, v, order in best[1]
        )
        return f"N:{node_str}|E:{edge_str}"

    def motif_fingerprint(self) -> frozenset[str]:
        """Structural motif feature set for Jaccard diversity calculation."""
        features: set[str] = set()
        node_counts = Counter(self.nodes)
        for ntype, count in node_counts.items():
            for milestone in range(1, count + 1):
                features.add(f"node:{ntype}:{milestone}")

        edge_counts: Counter[tuple[str, str, int]] = Counter()
        adj = self.adjacency()
        for u, v, order in self.edges:
            a, b = sorted((self.nodes[u], self.nodes[v]))
            edge_counts[(a, b, order)] += 1
        for (a, b, order), count in edge_counts.items():
            sym = "-" if order == 1 else "="
            for milestone in range(1, count + 1):
                features.add(f"edge:{a}{sym}{b}:{milestone}")

        for idx, ntype in enumerate(self.nodes):
            features.add(f"deg:{ntype}:{len(adj[idx])}")

        cyc_nodes = self.cycle_nodes()
        if cyc_nodes:
            features.add("has_cycle:1")
            features.add(f"cycle_size:{len(cyc_nodes)}")
            for ntype in sorted({self.nodes[i] for i in cyc_nodes}):
                features.add(f"cycle_node:{ntype}")
        else:
            features.add("has_cycle:0")
        return frozenset(features)

    def pretty_str(self) -> str:
        """Human-readable representation of nodes and edges."""
        node_part = ", ".join(f"{i}:{t}" for i, t in enumerate(self.nodes))
        if not self.edges:
            edge_part = "(none)"
        else:
            edge_part = ", ".join(
                f"{u}({self.nodes[u]}){'-' if o == 1 else '='}{v}({self.nodes[v]})"
                for u, v, o in self.edges
            )
        return f"nodes=[{node_part}] | edges=[{edge_part}]"
