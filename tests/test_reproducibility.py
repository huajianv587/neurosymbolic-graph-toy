"""Deterministic tests for cross-run reproducibility and CLI entrypoints."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from neurosym_toy.cli import main as cli_main
from neurosym_toy.experiment import run_benchmark


class TestReproducibilityAndCLI(unittest.TestCase):
    def test_identical_seeds_produce_bit_exact_json(self) -> None:
        r1 = run_benchmark(
            seeds=(7, 13),
            train_episodes=100,
            eval_episodes=30,
            include_sample_trace=True,
        )
        r2 = run_benchmark(
            seeds=(7, 13),
            train_episodes=100,
            eval_episodes=30,
            include_sample_trace=True,
        )
        self.assertEqual(
            json.dumps(r1, sort_keys=True),
            json.dumps(r2, sort_keys=True),
        )

    def test_different_seeds_produce_different_results(self) -> None:
        r1 = run_benchmark(seeds=(7,), train_episodes=120, eval_episodes=30)
        r2 = run_benchmark(seeds=(99,), train_episodes=120, eval_episodes=30)
        self.assertNotEqual(
            json.dumps(r1["policies"], sort_keys=True),
            json.dumps(r2["policies"], sort_keys=True),
        )

    def test_cli_benchmark_and_trace_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "bench.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "benchmark",
                        "--seeds",
                        "11,22",
                        "--train-episodes",
                        "80",
                        "--eval-episodes",
                        "20",
                        "--output",
                        str(out_path),
                        "--show-trace",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(out_path.exists())
            loaded = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertIn("sample_trace", loaded)
            self.assertIn("Evaluation Phase", buf.getvalue())

        trace_buf = io.StringIO()
        with redirect_stdout(trace_buf):
            rc = cli_main(
                [
                    "trace",
                    "--policy",
                    "neurosymbolic_q",
                    "--seed",
                    "11",
                    "--train-episodes",
                    "80",
                ]
            )
        self.assertEqual(rc, 0)
        output = trace_buf.getvalue()
        self.assertIn("Explanation Trace", output)
        self.assertIn("Final Outcome", output)


if __name__ == "__main__":
    unittest.main()
