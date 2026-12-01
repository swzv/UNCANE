# Diagnostic archive schema v1

| File | Contents |
| --- | --- |
| manifest.json | Revision pins, build flags, environment, configuration, suite revision, artifacts, and effective backend |
| summary.md | Observed counts, limitations and high-impact errors |
| tests.jsonl | Setup and interface outcomes |
| benchmark_results.jsonl, benchmark_results.csv | Stable case IDs, model/profile, correctness, finish reason, and timings |
| failures.jsonl | Stage, error type, bounded message, source frames and redacted runtime details |
| hardware.json, profiles.json | Hardware observations and requested/effective constraints |
| telemetry.csv | Timestamped samples including workload stage and process allocation when available |
| perf.json | Per-model metrics, cohort identity, paired accuracy intervals and rankings |
| reproduction.json | Explicit inputs, failing case IDs, exact commits and replay instructions |
| logs/ | Bounded and redacted build and runtime excerpts |
| SHA256SUMS | SHA-256 for each exported member |

The package checks the manifest header and run identity before export, validates portable replay manifests before use, and keeps both the uncompressed export and final ZIP within the archive cap. Oversized archives include a summary and replay manifest. Read the summary before sharing. Predictions are disabled by default. The SQLite ledger and downloaded weights stay outside the archive.

Performance is the median of observed successful case repetitions, with warmup excluded. TTFT is measured client-side to the first content, reasoning, or tool delta. The backend provides prefill and decode rates when available. Process VRAM is sampled and is a lower bound. CPU-only, unsupported and unavailable data use null values. An under-budget sample does not establish a hardware memory cap.

Within a cohort, accuracy is a fraction with its numerator and denominator and quality is the normalized weighted mean of available predeclared capabilities. A missing weighted capability makes the overall quality unranked. Decode throughput and memory have their own ranks. Pareto comparison uses quality and throughput (higher is better), observed GPU memory and file bytes (lower is better). Paired bootstrap intervals use 2,000 draws; a smoke subset is too small to support a research conclusion. Exact byte budgets are identified in comparisons and different byte budgets are labeled.
