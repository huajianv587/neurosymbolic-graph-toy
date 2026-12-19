# Neuro-Symbolic Toy Graph-Discovery Prototype

> **Disclaimer:** This is an **AI-assisted**, **fully synthetic**, standard-library-only research prototype inspired by the Chalmers PhD announcement **REF 2026-0543** (*neuro-symbolic AI for molecular discovery*). All node symbols (`R`, `L`, `G`, `M`, `Z`), edge orders (`1`, `2`), structural constraints (`C1`–`C6`), and oracle scores are completely fictional graph abstractions. **This repository contains no real molecules, no chemistry data, no experimental or physical validation, and is not a chemical or PFAS validation (it makes zero claims about PFAS degradation or real molecular discovery).**

---

## What This Prototype Demonstrates

A minimal, reproducible, zero-dependency (`stdlib` only, Python 3.15 tested) testbed comparing five search policies under **matched random seeds** and **matched total oracle budgets**:

1. **`random`**: uniform random actions over grammatically legal transitions (no learning, no constraint shield).
2. **`constrained_random`**: uniform random actions restricted to transitions permitted by the symbolic shield (constraint satisfaction without learning).
3. **`unconstrained_q`**: episodic tabular Q(λ) trained directly on the raw synthetic oracle score (shows reward hacking / constraint violation).
4. **`penalty_q`**: episodic tabular Q(λ) trained on `raw_score - violation_penalty * num_violations` (soft penalty ablation, no shield).
5. **`neurosymbolic_q`**: episodic tabular Q(λ) coupled with an exact dominance-pruned symbolic constraint shield and step-by-step human-readable explanation traces.

---

## Project Layout

- `.gitignore` — Excludes Python bytecode/caches, virtual environments, OS artifacts (e.g. `.DS_Store`), editor swap files, and local `.env` files.
- `neurosym_toy/graph.py` — Immutable `SynthGraph` with fictional node types (`R`, `L`, `G`, `M`, `Z`), normalized undirected weighted edges (`1`, `2`), exact cycle detection, non-bridge `cycle_nodes()`, exact 1-WL + permutation isomorphism `canonical_signature()`, and `motif_fingerprint()` for Jaccard diversity.
- `neurosym_toy/grammar.py` — Finite stack-based generative grammar (`MAX_NODES = 6`, `MAX_STEPS = 8`, 12 discrete actions: `ADD_{L,G,M,Z}_{1,2}`, `CLOSE_CYCLE_{1,2}`, `BACKTRACK`, `STOP`).
- `neurosym_toy/constraints.py` — Six explicit symbolic rules (`C1`–`C6`), monotonic and terminal checks, cached exact dominance-pruned completion lookahead (`_has_valid_completion_cached`), human-readable per-action `ActionAssessment` explanations, and `format_explanation()`.
- `neurosym_toy/oracle.py` — Arbitrary synthetic `score_graph()` returning a decomposed `ScoreBreakdown`.
- `neurosym_toy/policies.py` — `RandomPolicy` and episodic `TabularQPolicy` (Q(λ) with clamped negative capacities in `extract_state_key()` and deterministic tie-breaking).
- `neurosym_toy/metrics.py` — Per-seed and cross-seed `mean ± std` summaries for validity, dead-end rate, raw/valid score, greedy rollout diagnostics, uniqueness, pairwise Jaccard diversity, matched-budget top-1/top-10, and per-rule violation counts.
- `neurosym_toy/experiment.py` — Multi-seed benchmark runner using SHA-256-derived process-independent child seeds.
- `neurosym_toy/cli.py` / `run_experiment.py` — Runnable CLI with `benchmark` and `trace` subcommands.
- `tests/` — Deterministic `unittest` suite covering graph/grammar invariants, all six symbolic rules, shield soundness/dead-ends, learning & matched budgets, bit-exact reproducibility, and CLI smoke tests.
- `results/benchmark_results.json` — Saved JSON output from the local 5-seed benchmark run.

---

## Fictional Domain & Rules

### Node Types & Load Capacities

| Token | Name | Max incident edge-order sum |
|---|---|---|
| `R` | Root | 4 |
| `L` | Linker | 4 |
| `G` | Glyph | 3 |
| `M` | Modulator | 3 |
| `Z` | Volatile | 2 |

### Symbolic Constraints

| Rule ID | Type | Rule |
|---|---|---|
| `C1_CAPACITY` | Monotonic | Every node's incident edge-order sum must be ≤ its capacity. |
| `C2_NO_VOLATILE_PAIR` | Monotonic | No `Z-Z` edge and no order-2 (`=`) edge incident to any `Z`. |
| `C3_GLYPH_ANCHOR` | Terminal | At least 4 nodes and at least one `G` node. |
| `C4_MODULATOR_BALANCE` | Terminal | Every `Z` node must be adjacent to at least one `M` node. |
| `C5_MAX_DOUBLE_EDGES` | Monotonic | At most 2 order-2 (`=`) edges in the entire graph. |
| `C6_RING_CLOSURE` | Terminal | Graph must contain at least one cycle. |

### Synthetic Scoring Oracle

- Node values: `R: 0.0`, `L: 0.3`, `G: 1.4`, `M: 0.6`, `Z: 2.4`
- Edge values: order `1` → `+0.3`, order `2` → `+1.1`
- `G-M` synergy: `+1.4` per edge connecting a `G` and an `M`
- Cycle bonus: `+1.0` if any cycle exists
- Glyph-on-cycle bonus: `+1.2` per `G` node belonging to at least one cycle
- Linker redundancy penalty: `-0.5` per `L-L` edge

`Z` carries the highest node reward (`2.4`) and order-2 edges carry high edge reward (`1.1`), creating deliberate tension against `C1`, `C2`, `C4`, and `C5` so an unconstrained learner strongly reward-hacks invalid graphs.

---

## How to Run (Standard Library Only)

No installations or network access are required. Run from the repository root:

```bash
# Run deterministic unit test suite
python3 -m unittest discover -s tests -v

# Run full 5-seed matched-budget benchmark and save JSON + sample trace
python3 run_experiment.py benchmark --output results/benchmark_results.json --show-trace

# Inspect a step-by-step explanation trace for any policy and seed
python3 run_experiment.py trace --policy neurosymbolic_q --seed 11
python3 run_experiment.py trace --policy unconstrained_q --seed 11
```

---

## Observed Local Results

Commands executed on Python `3.15.0` with no external packages:

- **Test suite** (`python3 -m unittest discover -s tests -v`): **21/21 passed in 3.996s** (wall time `4.171s`).
- **Benchmark** (`python3 run_experiment.py benchmark --output results/benchmark_results.json --show-trace`): completed in **7.061s** wall time.
- **Configuration**: `seeds = [11, 22, 33, 44, 55]`, `train_episodes = 2000`, `eval_episodes = 200`, `matched_total_oracle_budget = 2200`, `eval_epsilon = 0.1`, `violation_penalty = 5.0` (`Q(λ)`: `alpha=0.25`, `gamma=0.99`, `lam=0.7`, linear epsilon decay `1.0 → 0.10`).

### 1. Evaluation Phase (`mean ± std` across 5 seeds)

| Policy | Validity | Dead-End | Raw Score | Valid Score | Best Valid | Unique Valid | Jaccard Div. | Violations / Graph |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `random` | `0.018 ± 0.007` | `0.000 ± 0.000` | `8.898 ± 0.392` | `10.492 ± 0.958` | `13.460 ± 1.818` | `3.6 ± 1.5` | `0.540 ± 0.074` | `4.328 ± 0.231` |
| `constrained_random` | `1.000 ± 0.000` | `0.000 ± 0.000` | `10.558 ± 0.043` | `10.558 ± 0.043` | `17.340 ± 0.871` | `197.2 ± 1.5` | `0.606 ± 0.003` | `0.000 ± 0.000` |
| `unconstrained_q` | `0.002 ± 0.004` | `0.000 ± 0.000` | `18.112 ± 1.649` | `10.750 ± 0.000` | `14.500 ± 0.000` | `0.4 ± 0.8` | `0.144 ± 0.287` | `5.670 ± 1.452` |
| `penalty_q` | `0.625 ± 0.044` | `0.000 ± 0.000` | `15.097 ± 0.926` | `16.085 ± 1.101` | `17.840 ± 0.933` | `15.6 ± 4.8` | `0.462 ± 0.018` | `0.838 ± 0.163` |
| `neurosymbolic_q` | `1.000 ± 0.000` | `0.000 ± 0.000` | `16.679 ± 0.318` | `16.679 ± 0.318` | `17.980 ± 0.574` | `36.0 ± 3.2` | `0.454 ± 0.031` | `0.000 ± 0.000` |

Note on `unconstrained_q`: its `valid_score` (`10.750 ± 0.000`) and `best_valid` (`14.500 ± 0.000`) are computed over the single seed (out of 5) that produced any valid eval graph (`2/1000` valid graphs total).

**Q-Policy Greedy Rollouts (`eps = 0.0`, 1 per seed):**

- `unconstrained_q`: `greedy_valid_rate = 0.000 ± 0.000`, `greedy_score = 20.720 ± 1.949`
- `penalty_q`: `greedy_valid_rate = 1.000 ± 0.000`, `greedy_score = 16.680 ± 1.032`
- `neurosymbolic_q`: `greedy_valid_rate = 1.000 ± 0.000`, `greedy_score = 17.820 ± 0.325`

### 2. Matched Total Oracle Budget (`train + eval = 2200` calls per seed)

| Policy | Calls | Overall Validity | Top-1 Valid | Top-10 Valid Mean | Total Unique Valid |
|---|---:|---:|---:|---:|---:|
| `random` | `2200` | `0.013 ± 0.002` | `15.680 ± 0.643` | `13.168 ± 0.526` | `29.0 ± 4.5` |
| `constrained_random` | `2200` | `1.000 ± 0.000` | `18.860 ± 0.314` | `17.842 ± 0.098` | `1870.8 ± 17.4` |
| `unconstrained_q` | `2200` | `0.010 ± 0.005` | `16.320 ± 1.705` | `13.658 ± 2.233` | `20.4 ± 9.5` |
| `penalty_q` | `2200` | `0.192 ± 0.020` | `18.460 ± 0.528` | `17.322 ± 0.570` | `118.2 ± 21.5` |
| `neurosymbolic_q` | `2200` | `1.000 ± 0.000` | `18.900 ± 0.369` | `18.048 ± 0.319` | `1048.4 ± 76.5` |

### 3. Evaluation Constraint Violations by Rule (summed over 1000 eval graphs)

| Policy | `C1` | `C2` | `C3` | `C4` | `C5` | `C6` |
|---|---:|---:|---:|---:|---:|---:|
| `random` | 639 | 477 | 471 | 414 | 439 | 473 |
| `constrained_random` | 0 | 0 | 0 | 0 | 0 | 0 |
| `unconstrained_q` | 963 | 453 | 40 | 291 | 891 | 125 |
| `penalty_q` | 253 | 71 | 37 | 45 | 110 | 133 |
| `neurosymbolic_q` | 0 | 0 | 0 | 0 | 0 | 0 |

### Sample Traced Outcomes (`seed = 11`, greedy `eps = 0.0`)

- **`neurosymbolic_q`**: produced a valid 6-node cyclic graph (`N:GGGGMR|E:0-1,0-2,1-4,2=5,3-4,3=5`), passing all 6 rules with score **`18.2000`** (`nodes=6.20, edges=3.40, G-M=2.80, cycle=1.00, G-on-cycle=4.80, L-L=0.00`).
- **`unconstrained_q`**: produced an invalid 6-node graph (`N:GGGMMR|E:0-1,0-3,1=2,2=4,3=4,3=5,4-5`) with score **`18.1000`** and **4 violations** (`C1_CAPACITY` on nodes 1, 2, and 5; `C5_MAX_DOUBLE_EDGES` with 4 double braces).

---

## Development Issues Found and Fixed

1. **Initial shield dead-ends:** The first prototype only performed exact completion checking at `remaining_steps == 1`, causing `85/500` (`17%`) dead-ends under `constrained_random` (and `0.84` validity in the policy test). Fixed by adding exact completion reachability checking across remaining steps.
2. **Unmemoized DFS slowdown:** The initial unmemoized `_has_valid_completion` caused the test suite to hang past 2 minutes inside `test_matched_budget_and_behavioral_separation`. Fixed by adding exact dominance reduction (order-1 edges only, no `ADD_Z_1`, conditional `ADD_M_1`/`ADD_G_1`/`CLOSE_CYCLE_1`) and `@lru_cache(maxsize=65536)` on both `_has_valid_completion_cached` and `_allowed_actions_cached`.
3. **Weak 1-step TD propagation & capacity-key fragmentation:** Switching from 1-step TD (`alpha=0.15`) to episodic Tabular Q(λ) (`alpha=0.25`, `gamma=0.99`, `lam=0.7`) and clamping negative `remaining_capacity` in `extract_state_key()` eliminated early-`STOP` collapse in `unconstrained_q` so the reward-hacking baseline behaved honestly.

---

## Honest Limitations

- **Zero chemical validity:** All node types, constraints, and scores are synthetic. Results say nothing about real molecules, synthesis, toxicity, or PFAS degradation.
- **Tiny search space:** `MAX_NODES = 6` and `MAX_STEPS = 8` allow exact canonicalization and cached completion lookahead. Exact DFS shielding does not scale directly to large graphs without learned or approximate feasibility critics.
- **Diversity vs. exploitation trade-off:** `neurosymbolic_q` dramatically beats `constrained_random` on mean valid score (`16.679` vs `10.558`), but generates far fewer unique valid graphs (`36.0` vs `197.2` in eval; `1048.4` vs `1870.8` overall) and lower Jaccard diversity (`0.454` vs `0.606`).
- **Narrow top-1 margin:** Under the full 2200 matched budget, `neurosymbolic_q`'s `top1_valid` (`18.900 ± 0.369`) is only slightly above `constrained_random` (`18.860 ± 0.314`), because the small graph space can be sampled broadly by a 100%-valid shielded random baseline. Its clearer advantage is sample density around high-scoring valid graphs (`mean_valid_score`, `greedy_score`, and `top10_mean`).
- **Hand-crafted state abstraction & single hyperparameter setting:** Tabular Q(λ) relies on a hand-engineered `StateKey` rather than a learned GNN/neural policy, and `penalty_q` was tested at a single penalty weight (`5.0`) rather than swept across penalties.
- **Penalty tuning caveat:** `penalty_q` achieved `1.000` greedy validity but only `0.625` eval validity under `eps = 0.10` because a single off-policy random step can still break monotonic invariants when no shield is present.
