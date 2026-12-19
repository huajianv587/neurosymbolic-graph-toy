"""Reproducible multi-seed benchmark runner and report formatter."""

from __future__ import annotations

import hashlib
import random
from typing import Any

from .constraints import ALL_RULES, format_explanation
from .metrics import aggregate_policy_runs, compute_budget_metrics, compute_eval_metrics
from .policies import EpisodeRecord, RandomPolicy, TabularQPolicy

DEFAULT_SEEDS: tuple[int, ...] = (11, 22, 33, 44, 55)
DEFAULT_TRAIN_EPISODES = 2000
DEFAULT_EVAL_EPISODES = 200
DEFAULT_EVAL_EPSILON = 0.10
DEFAULT_VIOLATION_PENALTY = 5.0

POLICY_ORDER: tuple[str, ...] = (
    "random",
    "constrained_random",
    "unconstrained_q",
    "penalty_q",
    "neurosymbolic_q",
)


def derive_child_seed(seed: int, policy_name: str, phase: str) -> int:
    """Derive a process-independent deterministic RNG seed using SHA-256."""
    digest = hashlib.sha256(f"{seed}:{policy_name}:{phase}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def build_policy(
    policy_name: str,
    violation_penalty: float = DEFAULT_VIOLATION_PENALTY,
    eval_epsilon: float = DEFAULT_EVAL_EPSILON,
) -> RandomPolicy | TabularQPolicy:
    """Instantiate one of the five benchmark policies by name."""
    if policy_name == "random":
        return RandomPolicy(name="random", use_shield=False)
    if policy_name == "constrained_random":
        return RandomPolicy(name="constrained_random", use_shield=True)
    if policy_name == "unconstrained_q":
        return TabularQPolicy(
            name="unconstrained_q",
            use_shield=False,
            violation_penalty=0.0,
            eval_epsilon=eval_epsilon,
        )
    if policy_name == "penalty_q":
        return TabularQPolicy(
            name="penalty_q",
            use_shield=False,
            violation_penalty=violation_penalty,
            eval_epsilon=eval_epsilon,
        )
    if policy_name == "neurosymbolic_q":
        return TabularQPolicy(
            name="neurosymbolic_q",
            use_shield=True,
            violation_penalty=0.0,
            eval_epsilon=eval_epsilon,
        )
    raise ValueError(f"Unknown policy {policy_name!r}. Expected one of {POLICY_ORDER}.")


def run_single_trace(
    policy_name: str,
    seed: int = 11,
    train_episodes: int = DEFAULT_TRAIN_EPISODES,
    greedy: bool = True,
    violation_penalty: float = DEFAULT_VIOLATION_PENALTY,
    eval_epsilon: float = DEFAULT_EVAL_EPSILON,
) -> EpisodeRecord:
    """Train (if applicable) and generate a single traced episode."""
    policy = build_policy(
        policy_name,
        violation_penalty=violation_penalty,
        eval_epsilon=eval_epsilon,
    )
    train_rng = random.Random(derive_child_seed(seed, policy_name, "train"))
    policy.train(train_episodes, train_rng, seed=seed)

    eval_rng = random.Random(derive_child_seed(seed, policy_name, "trace"))
    eps = 0.0 if greedy else eval_epsilon
    return policy.generate_episode(eval_rng, epsilon=eps, seed=seed, record_trace=True)


def run_benchmark(
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    train_episodes: int = DEFAULT_TRAIN_EPISODES,
    eval_episodes: int = DEFAULT_EVAL_EPISODES,
    eval_epsilon: float = DEFAULT_EVAL_EPSILON,
    violation_penalty: float = DEFAULT_VIOLATION_PENALTY,
    include_sample_trace: bool = False,
) -> dict[str, Any]:
    """Run all five policies across matched seeds and matched oracle budgets."""
    policies_data: dict[str, Any] = {}
    sample_trace_text: str | None = None

    for policy_name in POLICY_ORDER:
        per_seed: list[dict[str, Any]] = []
        for seed in seeds:
            policy = build_policy(
                policy_name,
                violation_penalty=violation_penalty,
                eval_epsilon=eval_epsilon,
            )
            train_rng = random.Random(derive_child_seed(seed, policy_name, "train"))
            eval_rng = random.Random(derive_child_seed(seed, policy_name, "eval"))

            train_records = policy.train(train_episodes, train_rng, seed=seed)
            eval_records = [
                policy.generate_episode(
                    eval_rng,
                    epsilon=eval_epsilon if isinstance(policy, TabularQPolicy) else 1.0,
                    seed=seed,
                    record_trace=False,
                )
                for _ in range(eval_episodes)
            ]

            greedy_record: EpisodeRecord | None = None
            if isinstance(policy, TabularQPolicy):
                greedy_rng = random.Random(derive_child_seed(seed, policy_name, "greedy"))
                want_trace = (
                    include_sample_trace
                    and policy_name == "neurosymbolic_q"
                    and seed == seeds[0]
                )
                greedy_record = policy.generate_episode(
                    greedy_rng,
                    epsilon=0.0,
                    seed=seed,
                    record_trace=want_trace,
                )
                if want_trace and greedy_record.explanation is not None:
                    sample_trace_text = format_explanation(greedy_record.explanation)

            all_records = train_records + eval_records
            per_seed.append(
                {
                    "seed": seed,
                    "eval": compute_eval_metrics(eval_records, greedy_record=greedy_record),
                    "budget": compute_budget_metrics(all_records),
                }
            )

        policies_data[policy_name] = {
            "per_seed": per_seed,
            "aggregate": aggregate_policy_runs(per_seed),
        }

    result: dict[str, Any] = {
        "disclaimer": (
            "Fictional finite graph/grammar and synthetic scoring oracle only. "
            "No real molecules, chemistry data, or claims about PFAS degradation."
        ),
        "config": {
            "seeds": list(seeds),
            "train_episodes": train_episodes,
            "eval_episodes": eval_episodes,
            "matched_total_oracle_budget": train_episodes + eval_episodes,
            "eval_epsilon": eval_epsilon,
            "violation_penalty": violation_penalty,
            "policies": list(POLICY_ORDER),
        },
        "policies": policies_data,
    }
    if sample_trace_text is not None:
        result["sample_trace"] = sample_trace_text
    return result


def _fmt_ms(stat: dict[str, Any], precision: int = 3) -> str:
    mean = stat.get("mean")
    std = stat.get("std")
    if mean is None:
        return "N/A"
    return f"{mean:.{precision}f}±{std:.{precision}f}"


def format_benchmark_report(results: dict[str, Any]) -> str:
    """Render benchmark results as concise, honest plain-text tables."""
    cfg = results["config"]
    lines: list[str] = []
    lines.append("Neuro-Symbolic Toy Graph Discovery Benchmark (Standard Library Only)")
    lines.append(f"Disclaimer: {results['disclaimer']}")
    lines.append(
        f"Seeds: {cfg['seeds']} | train={cfg['train_episodes']} | eval={cfg['eval_episodes']} | "
        f"matched_budget={cfg['matched_total_oracle_budget']} | eval_eps={cfg['eval_epsilon']} | "
        f"penalty={cfg['violation_penalty']}"
    )
    lines.append("")

    # Evaluation Phase Table
    lines.append("1) Evaluation Phase (mean ± std across seeds)")
    header = (
        f"{'policy':<20} {'valid':>13} {'dead_end':>13} {'raw_score':>13} "
        f"{'valid_score':>13} {'best_valid':>13} {'uniq_val':>11} {'jaccard':>13} {'viol/g':>11}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for name in cfg["policies"]:
        ev = results["policies"][name]["aggregate"]["eval"]
        lines.append(
            f"{name:<20} "
            f"{_fmt_ms(ev['validity_rate']):>13} "
            f"{_fmt_ms(ev['dead_end_rate']):>13} "
            f"{_fmt_ms(ev['mean_raw_score']):>13} "
            f"{_fmt_ms(ev['mean_valid_score']):>13} "
            f"{_fmt_ms(ev['best_valid_score']):>13} "
            f"{_fmt_ms(ev['unique_valid_count'], 1):>11} "
            f"{_fmt_ms(ev['valid_diversity_jaccard']):>13} "
            f"{_fmt_ms(ev['mean_violations_per_graph']):>11}"
        )

    lines.append("")
    # Greedy diagnostic for Q-learning policies
    lines.append("   Q-Policy Greedy Rollout (eps=0.0, one per seed):")
    for name in cfg["policies"]:
        ev = results["policies"][name]["aggregate"]["eval"]
        if ev["greedy_score"]["n"] > 0:
            lines.append(
                f"   - {name:<18} greedy_valid_rate={_fmt_ms(ev['greedy_valid_rate'])} "
                f"greedy_score={_fmt_ms(ev['greedy_score'])}"
            )

    lines.append("")
    # Matched Total Budget Table
    lines.append("2) Matched Total Oracle Budget (train + eval; mean ± std across seeds)")
    bheader = (
        f"{'policy':<20} {'calls':>7} {'valid_all':>13} {'top1_valid':>13} "
        f"{'top10_mean':>13} {'uniq_valid':>13}"
    )
    lines.append(bheader)
    lines.append("-" * len(bheader))
    for name in cfg["policies"]:
        bd = results["policies"][name]["aggregate"]["budget"]
        calls = int(bd["total_oracle_calls"]["mean"])
        lines.append(
            f"{name:<20} "
            f"{calls:>7d} "
            f"{_fmt_ms(bd['overall_validity_rate']):>13} "
            f"{_fmt_ms(bd['top1_valid_score']):>13} "
            f"{_fmt_ms(bd['top10_valid_mean_score']):>13} "
            f"{_fmt_ms(bd['total_unique_valid'], 1):>13}"
        )

    lines.append("")
    # Violation counts by rule (eval phase, summed across all seeds)
    total_eval_eps = len(cfg["seeds"]) * cfg["eval_episodes"]
    lines.append(f"3) Evaluation Constraint Violations by Rule (episode counts summed over {total_eval_eps} total eval graphs)")
    short_rules = [r.split("_", 1)[0] for r in ALL_RULES]
    vheader = f"{'policy':<20} " + " ".join(f"{sr:>7}" for sr in short_rules)
    lines.append(vheader)
    lines.append("-" * len(vheader))
    for name in cfg["policies"]:
        vt = results["policies"][name]["aggregate"]["eval"]["violation_counts_by_rule_total"]
        row = " ".join(f"{vt[r]:>7d}" for r in ALL_RULES)
        lines.append(f"{name:<20} {row}")

    if "sample_trace" in results:
        lines.append("")
        lines.append(results["sample_trace"])

    return "\n".join(lines)
