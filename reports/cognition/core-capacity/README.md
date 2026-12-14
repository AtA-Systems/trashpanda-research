# COG-EXP-013C · Core capacity evidence

[Protocol](../../../docs/experiments/cognition-core-capacity.md) · [Issue #93](https://github.com/AtA-Systems/trashpanda/issues/93) · [Findings](https://github.com/AtA-Systems/trashpanda/wiki/COG-EXP-013C)

The plan pins sources, streams, budgets and the three original endpoint sets. `complete.json` records source, digests, environment, elapsed time and process-wide Linux peak RSS. `training.json` keys are seed-width. The 16 losses are means of consecutive 50-update blocks. Elapsed times are cumulative within each uninterrupted fit with overlapping workers. `flops` in the plan counts supported forward and backward operations per update; it is not billed work, accelerator performance or a full system profile.

`predictions.json` is indexed by seed, width-updates, shared test world in `scripts.capacity_data.generate()['test']` order, then question. Each record contains eight supervised-state readouts, eight answer-slot classifier predictions and eight decoded outputs. An exhausted decode is `null`. `summary.json` contains seed-specific and aggregate fractions plus paired contrasts; state targets are scored only on supervised graph hops. All checkpoint hashes cover the entire assembled system.

Recompute the measurements without fitting or private weights from a recursive checkout with the upstream test dependencies:

```sh
PYTHONPATH=src:. python -m pytest -q tests/test_capacity_*.py
```

Full fitting requires the original private archives, matching PyTorch counter support and the recorded CPU environment. Neither weights nor credentials are included.
