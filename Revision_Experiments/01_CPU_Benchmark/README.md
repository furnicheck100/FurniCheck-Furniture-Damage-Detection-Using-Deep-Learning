# Repeated CPU benchmark (Comment 4)

The original model checkpoints are unchanged. Ten fresh sessions, four threads, batch size one, 30 warm-ups and 100 timed calls per model per session. Use `results/cpu_benchmark_summary.csv` for the median and IQR. Raw timing files and per-session order are preserved. Hostname omitted in 11 environment JSON snapshots for privacy; no timing values changed. M3 and M4 have identical architecture and size; the small timing difference is session variability, not a distillation benefit.
