# S5 historical futures backtest

This repository contains the research code for a historical USD-M futures backtest. The reproducibility workflow rebuilds minute-bar and funding inputs from the public Binance archive and checks results against an independent Windows reference.

The last eligible observation is November 14, 2025 UTC. Each requested ZIP is checked against its published SHA-256. The workflow hashes array names, dimensions, data types and values, then compares each symbol's collection of monthly hashes with the reference supplied at dispatch.

The frozen calculation uses Python 3.13.14 and NumPy 2.5.1. The public input reader expresses its exclusive upper bound as the last permitted millisecond plus one. The runner restores the original integer spelling in scratch storage and verifies the six source files against their joint SHA-256 before importing them.

The proof job runs two preselected groups, serializes the base rows in the reference format and records each digest. Other requests can select a partition or a single frame and side. Exit groups are committed individually. The results include an internal source identity, logical table digests, and a manifest of complete-file hashes. Workflow artifacts expire after one day.
