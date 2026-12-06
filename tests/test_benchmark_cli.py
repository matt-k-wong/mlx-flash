"""Pure-Python unit tests for benchmarks/measure_throughput.py.

Validates CLI argument parsing, throughput metric calculation, RSS unit
conversion, run aggregation, Markdown table formatting, and JSON reporting
without requiring MLX or model downloads.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.measure_throughput import (
    BYTES_PER_MB,
    BenchmarkResult,
    _get_metal_peak_memory_mb,
    _reset_metal_peak_memory,
    aggregate_results,
    build_arg_parser,
    compute_throughput_metrics,
    format_markdown_table,
    rss_bytes_from_rusage,
    write_json_report,
)


class TestMeasureThroughputCLI(unittest.TestCase):
    def test_arg_parser_defaults_and_flags(self) -> None:
        parser = build_arg_parser()

        args_default = parser.parse_args(["--model", "mlx-community/test-model"])
        self.assertEqual(args_default.model, "mlx-community/test-model")
        self.assertEqual(args_default.prompt_tokens, 128)
        self.assertEqual(args_default.gen_tokens, 64)
        self.assertTrue(args_default.flash)
        self.assertIsNone(args_default.json_out)

        args_custom = parser.parse_args(
            [
                "--model",
                "/tmp/local-model",
                "--prompt-tokens",
                "512",
                "--gen-tokens",
                "32",
                "--no-flash",
                "--ram-budget",
                "2.5",
                "--runs",
                "3",
                "--json-out",
                "out/report.json",
            ]
        )
        self.assertEqual(args_custom.model, "/tmp/local-model")
        self.assertEqual(args_custom.prompt_tokens, 512)
        self.assertEqual(args_custom.gen_tokens, 32)
        self.assertFalse(args_custom.flash)
        self.assertAlmostEqual(args_custom.ram_budget, 2.5)
        self.assertEqual(args_custom.runs, 3)
        self.assertEqual(args_custom.json_out, Path("out/report.json"))

    def test_rss_bytes_from_rusage_platform_units(self) -> None:
        # macOS reports ru_maxrss in bytes; Linux reports KiB.
        self.assertEqual(rss_bytes_from_rusage(1024 * 1024, "darwin"), 1024 * 1024)
        self.assertEqual(rss_bytes_from_rusage(1024, "linux"), 1024 * 1024)

    def test_compute_throughput_metrics(self) -> None:
        prefill, decode = compute_throughput_metrics(
            prompt_tokens=256,
            gen_tokens=65,
            ttft_s=0.5,
            decode_time_s=2.0,
        )
        self.assertAlmostEqual(prefill, 512.0)
        self.assertAlmostEqual(decode, 32.0)

        # Single-token generation falls back to 1 / ttft_s.
        prefill_1, decode_1 = compute_throughput_metrics(
            prompt_tokens=100,
            gen_tokens=1,
            ttft_s=0.25,
            decode_time_s=0.0,
        )
        self.assertAlmostEqual(prefill_1, 400.0)
        self.assertAlmostEqual(decode_1, 4.0)

        # Zero durations must not raise ZeroDivisionError.
        prefill_z, decode_z = compute_throughput_metrics(
            prompt_tokens=100,
            gen_tokens=10,
            ttft_s=0.0,
            decode_time_s=0.0,
        )
        self.assertEqual(prefill_z, 0.0)
        self.assertEqual(decode_z, 0.0)

    def test_aggregate_results_and_markdown_table(self) -> None:
        run1 = BenchmarkResult(
            model="demo-model",
            mode="flash",
            prompt_tokens=128,
            gen_tokens=64,
            load_time_s=1.0,
            ttft_s=0.5,
            decode_time_s=2.0,
            prefill_tok_per_s=256.0,
            decode_tok_per_s=31.5,
            peak_rss_mb=1024.0,
            peak_metal_mb=512.0,
            ram_budget_gb=2.0,
        )
        run2 = BenchmarkResult(
            model="demo-model",
            mode="flash",
            prompt_tokens=128,
            gen_tokens=64,
            load_time_s=1.4,
            ttft_s=0.5,
            decode_time_s=2.0,
            prefill_tok_per_s=264.0,
            decode_tok_per_s=32.5,
            peak_rss_mb=1100.0,
            peak_metal_mb=None,
            ram_budget_gb=2.0,
        )
        baseline = BenchmarkResult(
            model="demo-model",
            mode="baseline",
            prompt_tokens=128,
            gen_tokens=64,
            load_time_s=3.5,
            ttft_s=0.4,
            decode_time_s=1.5,
            prefill_tok_per_s=320.0,
            decode_tok_per_s=42.0,
            peak_rss_mb=4096.0,
            peak_metal_mb=None,
            ram_budget_gb=None,
        )

        summary = aggregate_results([run1, run2, baseline])
        self.assertEqual(len(summary), 2)

        flash_summary = summary[0]
        self.assertEqual(flash_summary.mode, "flash")
        self.assertEqual(flash_summary.runs, 2)
        self.assertAlmostEqual(flash_summary.load_time_s, 1.2)
        self.assertAlmostEqual(flash_summary.prefill_tok_per_s, 260.0)
        self.assertAlmostEqual(flash_summary.decode_tok_per_s, 32.0)
        self.assertAlmostEqual(flash_summary.peak_rss_mb, 1100.0)
        self.assertAlmostEqual(flash_summary.peak_metal_mb, 512.0)

        baseline_summary = summary[1]
        self.assertIsNone(baseline_summary.peak_metal_mb)

        table = format_markdown_table(summary)
        lines = table.splitlines()
        self.assertEqual(len(lines), 4)
        self.assertIn("| Model | Mode | Prompt | Gen | Load (s) |", lines[0])
        self.assertIn("| demo-model | flash | 128 | 64 | 1.20 | 260.0 | 32.0 | 1100.0 | 512.0 |", lines[2])
        self.assertIn("| demo-model | baseline | 128 | 64 | 3.50 | 320.0 | 42.0 | 4096.0 | N/A |", lines[3])

    def test_write_json_report(self) -> None:
        result = BenchmarkResult(
            model="demo-model",
            mode="flash",
            prompt_tokens=64,
            gen_tokens=16,
            load_time_s=0.9,
            ttft_s=0.2,
            decode_time_s=0.5,
            prefill_tok_per_s=320.0,
            decode_tok_per_s=30.0,
            peak_rss_mb=900.0,
            peak_metal_mb=450.0,
            ram_budget_gb=2.0,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = Path(tmpdir) / "nested" / "bench.json"
            written = write_json_report(out_file, [result], metadata={"flash": True})
            self.assertEqual(written, out_file)
            payload = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema_version"], 1)
            self.assertEqual(payload["metadata"]["flash"], True)
            self.assertEqual(len(payload["summary"]), 1)
            self.assertEqual(len(payload["runs"]), 1)
            self.assertEqual(payload["runs"][0]["model"], "demo-model")

    def test_metal_peak_helpers_prefer_top_level_mx(self) -> None:
        from types import SimpleNamespace

        calls: list[str] = []
        mock_mx = SimpleNamespace(
            reset_peak_memory=lambda: calls.append("mx.reset"),
            get_peak_memory=lambda: (calls.append("mx.peak") or 10 * BYTES_PER_MB),
            metal=SimpleNamespace(
                reset_peak_memory=lambda: calls.append("metal.reset"),
                get_peak_memory=lambda: (calls.append("metal.peak") or 20 * BYTES_PER_MB),
            ),
        )
        _reset_metal_peak_memory(mock_mx)
        peak = _get_metal_peak_memory_mb(mock_mx)
        self.assertEqual(calls, ["mx.reset", "mx.peak"])
        self.assertAlmostEqual(peak, 10.0)

        # Fallback to mx.metal on older MLX without top-level functions
        calls.clear()
        legacy_mx = SimpleNamespace(
            metal=SimpleNamespace(
                reset_peak_memory=lambda: calls.append("metal.reset"),
                get_peak_memory=lambda: (calls.append("metal.peak") or 20 * BYTES_PER_MB),
            ),
        )
        _reset_metal_peak_memory(legacy_mx)
        legacy_peak = _get_metal_peak_memory_mb(legacy_mx)
        self.assertEqual(calls, ["metal.reset", "metal.peak"])
        self.assertAlmostEqual(legacy_peak, 20.0)


if __name__ == "__main__":
    unittest.main()
