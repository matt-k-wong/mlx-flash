# Debug & Ad-Hoc Diagnostic Scripts

This directory archives one-off diagnostic, memory-profiling, and exploratory scripts created during development (e.g., Metal OOM investigations, RAM residency checks, and manual streaming probes).

- These scripts are **not** part of the public `mlx-flash` API, test suite, or CI.
- Some scripts reference local model paths from development machines and may require editing before running.
- For reproducible throughput and memory measurements, use [`benchmarks/measure_throughput.py`](../../benchmarks/measure_throughput.py).
