"""Command-line interface for running benchmarks and explanation traces."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from .constraints import format_explanation
from .experiment import (
    DEFAULT_EVAL_EPISODES,
    DEFAULT_EVAL_EPSILON,
    DEFAULT_SEEDS,
    DEFAULT_TRAIN_EPISODES,
    DEFAULT_VIOLATION_PENALTY,
    POLICY_ORDER,
    format_benchmark_report,
    run_benchmark,
    run_single_trace,
)


def _parse_seeds(raw: str) -> tuple[int, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("Provide at least one integer seed.")
    try:
        return tuple(int(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid seed list {raw!r}: {exc}") from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Reproducible neuro-symbolic toy graph-discovery prototype "
            "(standard library only; fictional graphs, no real chemistry)."
        )
    )
    subparsers = parser.add_subparsers(dest="command")

    bench = subparsers.add_parser("benchmark", help="Run the multi-seed matched-budget comparison.")
    bench.add_argument(
        "--seeds",
        type=_parse_seeds,
        default=DEFAULT_SEEDS,
        help=f"Comma-separated integer seeds (default: {','.join(map(str, DEFAULT_SEEDS))}).",
    )
    bench.add_argument(
        "--train-episodes",
        type=int,
        default=DEFAULT_TRAIN_EPISODES,
        help=f"Training episodes per seed (default: {DEFAULT_TRAIN_EPISODES}).",
    )
    bench.add_argument(
        "--eval-episodes",
        type=int,
        default=DEFAULT_EVAL_EPISODES,
        help=f"Evaluation episodes per seed (default: {DEFAULT_EVAL_EPISODES}).",
    )
    bench.add_argument(
        "--eval-epsilon",
        type=float,
        default=DEFAULT_EVAL_EPSILON,
        help=f"Exploration epsilon for Q-policy eval rollouts (default: {DEFAULT_EVAL_EPSILON}).",
    )
    bench.add_argument(
        "--violation-penalty",
        type=float,
        default=DEFAULT_VIOLATION_PENALTY,
        help=f"Per-violation reward penalty for penalty_q (default: {DEFAULT_VIOLATION_PENALTY}).",
    )
    bench.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save full JSON results.",
    )
    bench.add_argument(
        "--show-trace",
        action="store_true",
        help="Include a sample greedy neurosymbolic_q explanation trace in output.",
    )

    trace = subparsers.add_parser("trace", help="Print a step-by-step explanation trace for one episode.")
    trace.add_argument(
        "--policy",
        choices=POLICY_ORDER,
        default="neurosymbolic_q",
        help="Policy to trace (default: neurosymbolic_q).",
    )
    trace.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEEDS[0],
        help=f"Integer seed (default: {DEFAULT_SEEDS[0]}).",
    )
    trace.add_argument(
        "--train-episodes",
        type=int,
        default=DEFAULT_TRAIN_EPISODES,
        help=f"Training episodes before tracing (default: {DEFAULT_TRAIN_EPISODES}).",
    )
    trace.add_argument(
        "--no-greedy",
        dest="greedy",
        action="store_false",
        help="Use eval epsilon instead of greedy (eps=0.0) when tracing Q-policies.",
    )
    trace.set_defaults(greedy=True)
    trace.add_argument(
        "--eval-epsilon",
        type=float,
        default=DEFAULT_EVAL_EPSILON,
        help=f"Epsilon used when --no-greedy is set (default: {DEFAULT_EVAL_EPSILON}).",
    )
    trace.add_argument(
        "--violation-penalty",
        type=float,
        default=DEFAULT_VIOLATION_PENALTY,
        help=f"Per-violation penalty for penalty_q (default: {DEFAULT_VIOLATION_PENALTY}).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    raw_args = list(argv) if argv is not None else None
    if raw_args is not None and len(raw_args) == 0:
        args = parser.parse_args(["benchmark"])
    else:
        args = parser.parse_args(raw_args)
        if args.command is None:
            args = parser.parse_args(["benchmark"])

    if args.command == "benchmark":
        results = run_benchmark(
            seeds=args.seeds,
            train_episodes=args.train_episodes,
            eval_episodes=args.eval_episodes,
            eval_epsilon=args.eval_epsilon,
            violation_penalty=args.violation_penalty,
            include_sample_trace=args.show_trace,
        )
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(format_benchmark_report(results))
        return 0

    if args.command == "trace":
        record = run_single_trace(
            policy_name=args.policy,
            seed=args.seed,
            train_episodes=args.train_episodes,
            greedy=args.greedy,
            violation_penalty=args.violation_penalty,
            eval_epsilon=args.eval_epsilon,
        )
        assert record.explanation is not None
        print(format_explanation(record.explanation))
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2
