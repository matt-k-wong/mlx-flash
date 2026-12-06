#!/usr/bin/env python3
"""Reproducible throughput & memory benchmark CLI for mlx-flash.

Measures cold-start load time, prefill tok/s, decode tok/s, peak process RSS
(`resource.getrusage`), and peak Metal GPU memory (`mx.metal.get_peak_memory`),
printing a ready-to-paste Markdown table and optionally writing structured JSON.

Examples:
    python benchmarks/measure_throughput.py \\
        --model mlx-community/Llama-3.2-1B-Instruct-4bit \\
        --prompt-tokens 256 --gen-tokens 64 --flash

    python benchmarks/measure_throughput.py \\
        --model mlx-community/Llama-3.2-1B-Instruct-4bit \\
        --prompt-tokens 256 --gen-tokens 64 --no-flash \\
        --json-out baseline.json
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import resource
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BYTES_PER_MB = 1024 * 1024


@dataclass(frozen=True)
class BenchmarkResult:
    """Single measured benchmark run."""

    model: str
    mode: str
    prompt_tokens: int
    gen_tokens: int
    load_time_s: float
    ttft_s: float
    decode_time_s: float
    prefill_tok_per_s: float
    decode_tok_per_s: float
    peak_rss_mb: float
    peak_metal_mb: float | None
    ram_budget_gb: float | None = None


@dataclass(frozen=True)
class AggregatedResult:
    """Mean summary aggregated across one or more runs of the same configuration."""

    model: str
    mode: str
    runs: int
    prompt_tokens: int
    gen_tokens: int
    load_time_s: float
    prefill_tok_per_s: float
    decode_tok_per_s: float
    peak_rss_mb: float
    peak_metal_mb: float | None


def rss_bytes_from_rusage(ru_maxrss: int, system_platform: str | None = None) -> int:
    """Convert `resource.getrusage(...).ru_maxrss` to bytes.

    macOS (`darwin`) reports `ru_maxrss` in bytes; Linux reports kilobytes (KiB).
    """
    plat = (system_platform or sys.platform).lower()
    if plat.startswith("darwin"):
        return int(ru_maxrss)
    return int(ru_maxrss) * 1024


def get_peak_rss_mb(system_platform: str | None = None) -> float:
    """Return peak resident set size of the current process in MiB."""
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return rss_bytes_from_rusage(ru.ru_maxrss, system_platform) / BYTES_PER_MB


def compute_throughput_metrics(
    prompt_tokens: int,
    gen_tokens: int,
    ttft_s: float,
    decode_time_s: float,
) -> tuple[float, float]:
    """Compute (prefill_tok_per_s, decode_tok_per_s) with zero-division guards.

    Prefill throughput is `prompt_tokens / ttft_s` (time to first generated token).
    Decode throughput is `(gen_tokens - 1) / decode_time_s` when more than one
    token is generated, falling back to `gen_tokens / ttft_s` for single-token runs.
    """
    prefill_tps = (prompt_tokens / ttft_s) if (prompt_tokens > 0 and ttft_s > 0.0) else 0.0

    if gen_tokens > 1 and decode_time_s > 0.0:
        decode_tps = (gen_tokens - 1) / decode_time_s
    elif gen_tokens == 1 and ttft_s > 0.0:
        decode_tps = 1.0 / ttft_s
    else:
        decode_tps = 0.0

    return prefill_tps, decode_tps


def aggregate_results(results: Sequence[BenchmarkResult]) -> list[AggregatedResult]:
    """Aggregate benchmark runs grouped by `(model, mode, prompt_tokens, gen_tokens)`."""
    grouped: dict[tuple[str, str, int, int], list[BenchmarkResult]] = {}
    for item in results:
        key = (item.model, item.mode, item.prompt_tokens, item.gen_tokens)
        grouped.setdefault(key, []).append(item)

    summaries: list[AggregatedResult] = []
    for (model, mode, prompt_tokens, gen_tokens), items in grouped.items():
        metal_values = [r.peak_metal_mb for r in items if r.peak_metal_mb is not None]
        summaries.append(
            AggregatedResult(
                model=model,
                mode=mode,
                runs=len(items),
                prompt_tokens=prompt_tokens,
                gen_tokens=gen_tokens,
                load_time_s=statistics.fmean(r.load_time_s for r in items),
                prefill_tok_per_s=statistics.fmean(r.prefill_tok_per_s for r in items),
                decode_tok_per_s=statistics.fmean(r.decode_tok_per_s for r in items),
                peak_rss_mb=max(r.peak_rss_mb for r in items),
                peak_metal_mb=max(metal_values) if metal_values else None,
            )
        )
    return summaries


def format_markdown_table(
    rows: Sequence[BenchmarkResult | AggregatedResult],
) -> str:
    """Format benchmark results as a ready-to-paste GitHub-flavored Markdown table."""
    header = (
        "| Model | Mode | Prompt | Gen | Load (s) | Prefill (tok/s) "
        "| Decode (tok/s) | Peak RSS (MB) | Peak Metal (MB) |"
    )
    separator = (
        "|-------|------|-------:|----:|---------:|----------------:"
        "|---------------:|--------------:|----------------:|"
    )
    lines = [header, separator]
    for row in rows:
        metal_str = f"{row.peak_metal_mb:.1f}" if row.peak_metal_mb is not None else "N/A"
        lines.append(
            f"| {row.model} | {row.mode} | {row.prompt_tokens} | {row.gen_tokens} "
            f"| {row.load_time_s:.2f} | {row.prefill_tok_per_s:.1f} "
            f"| {row.decode_tok_per_s:.1f} | {row.peak_rss_mb:.1f} | {metal_str} |"
        )
    return "\n".join(lines)


def write_json_report(
    out_path: str | Path,
    results: Sequence[BenchmarkResult],
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write benchmark results and aggregated summaries to a JSON file."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "metadata": metadata or {},
        "summary": [asdict(r) for r in aggregate_results(results)],
        "runs": [asdict(r) for r in results],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Measure cold-start load time, prefill tok/s, decode tok/s, peak RSS, "
            "and peak Metal memory for mlx-flash or baseline mlx-lm."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model",
        required=True,
        help="HuggingFace repo ID or local path to an MLX model directory.",
    )
    parser.add_argument(
        "--prompt-tokens",
        type=int,
        default=128,
        help="Exact number of prompt tokens to feed during prefill.",
    )
    parser.add_argument(
        "--gen-tokens",
        type=int,
        default=64,
        help="Number of tokens to generate during decode.",
    )
    parser.add_argument(
        "--flash",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable mlx-flash weight streaming (use --no-flash for baseline mlx-lm).",
    )
    parser.add_argument(
        "--ram-budget",
        type=float,
        default=4.0,
        help="Weight residence RAM budget in GB when --flash is enabled.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="Number of generation passes to run after model load.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write structured JSON benchmark results.",
    )
    return parser


def _reset_metal_peak_memory(mx: Any) -> None:
    for fn_owner in (getattr(mx, "metal", None), mx):
        reset_fn = getattr(fn_owner, "reset_peak_memory", None)
        if callable(reset_fn):
            reset_fn()
            return


def _get_metal_peak_memory_mb(mx: Any) -> float | None:
    for fn_owner in (getattr(mx, "metal", None), mx):
        peak_fn = getattr(fn_owner, "get_peak_memory", None)
        if callable(peak_fn):
            return float(peak_fn()) / BYTES_PER_MB
    return None


def _build_prompt_ids(tokenizer: Any, prompt_tokens: int) -> list[int]:
    """Construct a deterministic token-ID sequence of exact length `prompt_tokens`."""
    seed_ids = tokenizer.encode("The quick brown fox jumps over the lazy dog.")
    if not seed_ids:
        seed_ids = [1]
    bos = getattr(tokenizer, "bos_token_id", None)
    body = [tid for tid in seed_ids if tid != bos] or seed_ids
    tokens: list[int] = []
    if bos is not None and prompt_tokens > 0:
        tokens.append(int(bos))
    while len(tokens) < prompt_tokens:
        tokens.extend(int(t) for t in body)
    return tokens[:prompt_tokens]


def run_benchmark(args: argparse.Namespace) -> list[BenchmarkResult]:
    """Execute the cold-start load + generation benchmark using MLX."""
    if args.prompt_tokens <= 0:
        raise ValueError("--prompt-tokens must be > 0")
    if args.gen_tokens <= 0:
        raise ValueError("--gen-tokens must be > 0")
    if args.runs <= 0:
        raise ValueError("--runs must be > 0")

    import mlx.core as mx
    import mlx_lm
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_sampler

    _reset_metal_peak_memory(mx)
    gc.collect()

    manager = None
    t_load0 = time.perf_counter()
    if args.flash:
        from mlx_flash import FlashConfig, FlashManager

        cfg = FlashConfig(enabled=True, ram_budget_gb=args.ram_budget)
        manager = FlashManager(cfg)
        model, tokenizer = manager.load(args.model)
        mode = "flash"
        ram_budget_gb: float | None = args.ram_budget
    else:
        model, tokenizer = mlx_lm.load(args.model)[:2]
        mode = "baseline"
        ram_budget_gb = None
    load_time_s = time.perf_counter() - t_load0

    prompt_ids = _build_prompt_ids(tokenizer, args.prompt_tokens)
    prompt_arr = mx.array(prompt_ids)
    sampler = make_sampler(temp=0.0)
    model_label = Path(args.model).name if Path(args.model).exists() else args.model

    results: list[BenchmarkResult] = []
    try:
        for _ in range(args.runs):
            t_start = time.perf_counter()
            t_first: float | None = None
            generated = 0

            for tok, _ in generate_step(
                prompt_arr,
                model,
                max_tokens=args.gen_tokens,
                sampler=sampler,
            ):
                _ = tok.item() if hasattr(tok, "item") else int(tok)
                generated += 1
                if t_first is None:
                    t_first = time.perf_counter()

            t_end = time.perf_counter()
            ttft_s = (t_first - t_start) if t_first is not None else (t_end - t_start)
            decode_time_s = (t_end - t_first) if (t_first is not None and generated > 1) else 0.0
            prefill_tps, decode_tps = compute_throughput_metrics(
                prompt_tokens=args.prompt_tokens,
                gen_tokens=generated,
                ttft_s=ttft_s,
                decode_time_s=decode_time_s,
            )
            results.append(
                BenchmarkResult(
                    model=model_label,
                    mode=mode,
                    prompt_tokens=args.prompt_tokens,
                    gen_tokens=generated,
                    load_time_s=load_time_s,
                    ttft_s=ttft_s,
                    decode_time_s=decode_time_s,
                    prefill_tok_per_s=prefill_tps,
                    decode_tok_per_s=decode_tps,
                    peak_rss_mb=get_peak_rss_mb(),
                    peak_metal_mb=_get_metal_peak_memory_mb(mx),
                    ram_budget_gb=ram_budget_gb,
                )
            )
    finally:
        if manager is not None:
            manager.shutdown()

    return results


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    results = run_benchmark(args)
    summary = aggregate_results(results)
    print(format_markdown_table(summary))

    if args.json_out is not None:
        metadata = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "model_arg": args.model,
            "flash": args.flash,
        }
        write_json_report(args.json_out, results, metadata=metadata)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
