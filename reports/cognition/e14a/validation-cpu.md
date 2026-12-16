# 14A · Validation optimization CPU preflight

[Protocol](../../../docs/experiments/cognition-e14a-p3.md) · [Timings](validation-cpu.json) · [Scenarios](../../../scripts/e14_scenarios.py) · [Synthetic precision checks](../../../docs/experiments/e14-precision.md)

2026-12-16 UTC. Single-thread Intel Core i9-10900KF, Python 3.12.3, torch 2.15.0+cu132, transformers 5.27.0, CPU only. Across five arms, 256 answers per pass per arm, every text, exhaustion flag and row position matched for both optimized passes. S/J/J0 speedups 1.79/1.84/1.84× from sharing each source computation between decoders. M/M+ 9.91/9.53× with native KV caching and grouping prompts by length (17, 19, 34). With eight tokens this replaces 384 padded positions with 33 on average. The cache is discarded at the chunk boundary. No validation examples, directions or generations removed.

P2 at validation 512 projects 23.10 h for LM generation and 9.31 h for modular generation. If T4 gains were 5× and 1.5× respectively, train 64 plus validation would fall from 43.25 to 21.67 h for the proposed sweep and five blocks at both endpoints. **Hypothetical**, not a T4 measurement, and excludes the separate batch screen, setup, checkpointing, scoring and recovery. Reproduce the grid with `python -m scripts.e14_scenarios`. Do not apply CPU speedups directly. No confirmatory runs approved.
