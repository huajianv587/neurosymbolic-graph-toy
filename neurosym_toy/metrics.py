"""Metrics computation and cross-seed aggregation for benchmark evaluation."""

from __future__ import annotations

import math
from typing import Any

from .constraints import ALL_RULES
from .policies import EpisodeRecord


def _round6(value: float | None) -> float | None:
    if value is None:
        return None
    return round(value, 6)


def jaccard_distance(a: frozenset[str], b: frozenset[str]) -> float:
    """Jaccard distance between two motif fingerprints."""
    union = a | b
    if not union:
        return 0.0
    return 1.0 - (len(a & b) / len(union))


def mean_pairwise_jaccard(fingerprints: list[frozenset[str]]) -> float:
    """Mean pairwise Jaccard distance over unique valid motif fingerprints."""
    n = len(fingerprints)
    if n < 2:
        return 0.0
    total = 0.0
    pairs = 0
    for i in range(n):
        fi = fingerprints[i]
        for j in range(i + 1, n):
            total += jaccard_distance(fi, fingerprints[j])
            pairs += 1
    return total / pairs


def _rule_violation_counts(records: list[EpisodeRecord]) -> dict[str, int]:
    """Count how many episodes violated each rule ID."""
    counts = {rule: 0 for rule in ALL_RULES}
    for rec in records:
        for rule_id in rec.constraint_report.violated_rule_ids:
            counts[rule_id] += 1
    return counts


def compute_eval_metrics(
    records: list[EpisodeRecord],
    greedy_record: EpisodeRecord | None = None,
) -> dict[str, Any]:
    """Compute evaluation-window metrics for a single policy and seed."""
    n = len(records)
    if n == 0:
        raise ValueError("Cannot compute evaluation metrics on empty records.")

    valid_records = [r for r in records if r.constraint_report.valid]
    dead_ends = sum(1 for r in records if r.dead_end)
    raw_scores = [r.score_breakdown.total for r in records]
    valid_scores = [r.score_breakdown.total for r in valid_records]

    unique_valid_map: dict[str, frozenset[str]] = {}
    for r in valid_records:
        if r.signature not in unique_valid_map:
            unique_valid_map[r.signature] = r.fingerprint

    unique_valid_count = len(unique_valid_map)
    valid_uniqueness = (unique_valid_count / len(valid_records)) if valid_records else 0.0
    diversity = mean_pairwise_jaccard(list(unique_valid_map.values()))
    mean_violations = sum(len(r.constraint_report.violations) for r in records) / n

    result: dict[str, Any] = {
        "num_episodes": n,
        "validity_rate": _round6(len(valid_records) / n),
        "dead_end_rate": _round6(dead_ends / n),
        "mean_raw_score": _round6(sum(raw_scores) / n),
        "mean_valid_score": _round6(sum(valid_scores) / len(valid_scores)) if valid_scores else None,
        "best_valid_score": _round6(max(valid_scores)) if valid_scores else None,
        "best_raw_score": _round6(max(raw_scores)),
        "unique_valid_count": unique_valid_count,
        "valid_uniqueness": _round6(valid_uniqueness),
        "valid_diversity_jaccard": _round6(diversity),
        "mean_violations_per_graph": _round6(mean_violations),
        "violation_counts_by_rule": _rule_violation_counts(records),
    }

    if greedy_record is not None:
        result["greedy_valid"] = greedy_record.constraint_report.valid
        result["greedy_score"] = _round6(greedy_record.score_breakdown.total)
        result["greedy_signature"] = greedy_record.signature
    else:
        result["greedy_valid"] = None
        result["greedy_score"] = None
        result["greedy_signature"] = None

    return result


def compute_budget_metrics(all_records: list[EpisodeRecord]) -> dict[str, Any]:
    """Compute matched total-oracle-budget metrics across train + eval records."""
    n = len(all_records)
    if n == 0:
        raise ValueError("Cannot compute budget metrics on empty records.")

    valid_records = [r for r in all_records if r.constraint_report.valid]
    best_by_sig: dict[str, float] = {}
    for r in valid_records:
        score = r.score_breakdown.total
        prev = best_by_sig.get(r.signature)
        if prev is None or score > prev:
            best_by_sig[r.signature] = score

    sorted_scores = sorted(best_by_sig.values(), reverse=True)
    top10 = sorted_scores[:10]

    return {
        "total_oracle_calls": n,
        "overall_validity_rate": _round6(len(valid_records) / n),
        "top1_valid_score": _round6(sorted_scores[0]) if sorted_scores else None,
        "top10_valid_mean_score": _round6(sum(top10) / len(top10)) if top10 else None,
        "top10_valid_count": len(top10),
        "total_unique_valid": len(best_by_sig),
        "total_violation_counts_by_rule": _rule_violation_counts(all_records),
    }


def _mean_std(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"mean": None, "std": None, "n": 0}
    m = sum(values) / len(values)
    if len(values) < 2:
        return {"mean": _round6(m), "std": 0.0, "n": 1}
    var = sum((x - m) ** 2 for x in values) / len(values)
    return {"mean": _round6(m), "std": _round6(math.sqrt(var)), "n": len(values)}


def aggregate_policy_runs(per_seed_runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-seed evaluation and budget metrics into mean/std summaries."""
    eval_scalar_keys = (
        "validity_rate",
        "dead_end_rate",
        "mean_raw_score",
        "mean_valid_score",
        "best_valid_score",
        "best_raw_score",
        "unique_valid_count",
        "valid_uniqueness",
        "valid_diversity_jaccard",
        "mean_violations_per_graph",
        "greedy_score",
    )
    eval_summary: dict[str, Any] = {}
    for key in eval_scalar_keys:
        vals = [
            float(run["eval"][key])
            for run in per_seed_runs
            if run["eval"].get(key) is not None
        ]
        eval_summary[key] = _mean_std(vals)

    greedy_valid_vals = [
        1.0 if run["eval"]["greedy_valid"] else 0.0
        for run in per_seed_runs
        if run["eval"].get("greedy_valid") is not None
    ]
    eval_summary["greedy_valid_rate"] = _mean_std(greedy_valid_vals)

    eval_violation_totals = {rule: 0 for rule in ALL_RULES}
    for run in per_seed_runs:
        for rule in ALL_RULES:
            eval_violation_totals[rule] += run["eval"]["violation_counts_by_rule"][rule]
    eval_summary["violation_counts_by_rule_total"] = eval_violation_totals

    budget_scalar_keys = (
        "total_oracle_calls",
        "overall_validity_rate",
        "top1_valid_score",
        "top10_valid_mean_score",
        "top10_valid_count",
        "total_unique_valid",
    )
    budget_summary: dict[str, Any] = {}
    for key in budget_scalar_keys:
        vals = [
            float(run["budget"][key])
            for run in per_seed_runs
            if run["budget"].get(key) is not None
        ]
        budget_summary[key] = _mean_std(vals)

    budget_violation_totals = {rule: 0 for rule in ALL_RULES}
    for run in per_seed_runs:
        for rule in ALL_RULES:
            budget_violation_totals[rule] += run["budget"]["total_violation_counts_by_rule"][rule]
    budget_summary["total_violation_counts_by_rule_total"] = budget_violation_totals

    return {
        "eval": eval_summary,
        "budget": budget_summary,
    }
